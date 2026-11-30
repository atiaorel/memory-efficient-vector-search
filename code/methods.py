"""Dimensionality-reduction methods behind one unified interface.

Three methods, all reduced to `reduce(X, r, ...) -> ReductionResult`:

  jl    -- dense Gaussian random projection, scaled 1/sqrt(r). Data-oblivious, 1 pass.
  fd    -- Frequent Directions (Liberty 2013), deterministic streaming sketch, 1 pass
           to build the sketch. Data-aware under a bounded-memory constraint.
  tsvd  -- TruncatedSVD (uncentered). Batch reference upper bound, apples-to-apples
           with FD, which also approximates the *uncentered* Gram matrix X^T X.
  pca   -- sklearn PCA (centered, randomized SVD). Batch reference; this is the variant
           the pilot used, kept so Phase 1 can reproduce the pilot's numbers exactly.

Every result carries wall-clock time, a theoretical operation count, peak memory, and
the number of passes over the data, so Phase 2 can time-budget the full grid.

A note on honesty about pass counts (see report/): FD builds its sketch in a single
pass under bounded memory. Turning the sketch into an n x r *compressed representation*
needs one more streaming pass (X @ V_r), because V_r is only known once the stream ends.
That second pass needs only O(d*r) state, never the full matrix, so the bounded-memory
claim holds -- but it is two passes over the bytes, and we record it as such rather than
rounding down to the headline "1".
"""

from __future__ import annotations

import gc
import threading
import time
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

try:
    import psutil

    _PROC = psutil.Process()
except Exception:  # pragma: no cover - psutil is present in this environment
    psutil = None
    _PROC = None


# --------------------------------------------------------------------------------------
# Result container -- the unified return type
# --------------------------------------------------------------------------------------

@dataclass
class ReductionResult:
    """What every method returns, whatever it does internally."""

    Y: np.ndarray                 # n x r compressed representation
    method: str
    r: int
    wall_time_s: float

    # Theoretical cost. `op_count_kind` says which unit is the meaningful one for this
    # method: SVD calls for FD (that is what its complexity argument is about), FLOPs
    # for the matmul-bound methods. Both are always populated; the "kind" flags which
    # one to quote.
    op_count: float
    op_count_kind: str            # "flops" | "svd_calls"
    flops: float
    svd_calls: int

    # Memory. `peak_rss_delta_mb` is measured (sampled RSS, noisy but real);
    # `algo_state_mb` is the analytic persistent working state *excluding* the input
    # matrix and the output -- this is the number that shows FD's constraint biting.
    peak_rss_delta_mb: float
    algo_state_mb: float
    input_bytes_mb: float

    n_passes: object              # 1, 2, or "batch"
    passes_note: str = ""
    extra: dict = field(default_factory=dict)

    def summary(self) -> dict:
        """JSON-safe view, without the (large) Y matrix."""
        return {
            "method": self.method,
            "r": self.r,
            "wall_time_s": self.wall_time_s,
            "op_count": self.op_count,
            "op_count_kind": self.op_count_kind,
            "flops": self.flops,
            "svd_calls": self.svd_calls,
            "peak_rss_delta_mb": self.peak_rss_delta_mb,
            "algo_state_mb": self.algo_state_mb,
            "input_bytes_mb": self.input_bytes_mb,
            "n_passes": self.n_passes,
            "passes_note": self.passes_note,
            **{f"extra_{k}": v for k, v in self.extra.items()},
        }


# --------------------------------------------------------------------------------------
# Memory measurement
# --------------------------------------------------------------------------------------

class PeakRSS:
    """Sample process RSS on a background thread and report the peak delta.

    tracemalloc is not usable here: NumPy allocates its data buffers through its own
    allocator, so tracemalloc reports ~0 for exactly the arrays we care about. Sampled
    RSS is noisier but actually sees the big allocations.
    """

    def __init__(self, interval: float = 0.002):
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.baseline = 0
        self.peak = 0

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                rss = _PROC.memory_info().rss
            except Exception:
                return
            if rss > self.peak:
                self.peak = rss
            self._stop.wait(self.interval)

    def __enter__(self) -> "PeakRSS":
        gc.collect()
        if _PROC is None:
            return self
        self.baseline = _PROC.memory_info().rss
        self.peak = self.baseline
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=1.0)
        try:
            self.peak = max(self.peak, _PROC.memory_info().rss)
        except Exception:
            pass

    @property
    def delta_mb(self) -> float:
        return max(0.0, (self.peak - self.baseline) / 1024**2)


def _mb(nbytes: float) -> float:
    return float(nbytes) / 1024**2


def svd_flops(m: int, n: int) -> float:
    """Rough FLOP count for a thin SVD with singular vectors (LAPACK gesdd).

    Standard estimate 4*m*k^2 + 8*k^3 with k = min(m, n). An estimate, not a promise --
    it is here so the two streaming methods can be compared on the same axis.
    """
    k = min(m, n)
    big = max(m, n)
    return 4.0 * big * k * k + 8.0 * k**3


# --------------------------------------------------------------------------------------
# Data source: either an in-memory array or a chunk stream (mmap-backed at scale)
# --------------------------------------------------------------------------------------

def iter_chunks(X, chunk: int = 4096) -> Iterator[np.ndarray]:
    """Yield row-chunks of X. Works for ndarray and for np.load(..., mmap_mode='r').

    Streaming from a memmap is what makes the Stage B memory demonstration real: FD
    never has the full matrix resident, it only ever holds one chunk plus its sketch.
    """
    n = X.shape[0]
    for s in range(0, n, chunk):
        yield np.asarray(X[s : s + chunk], dtype=np.float64)


# --------------------------------------------------------------------------------------
# 1. JL -- dense Gaussian random projection
# --------------------------------------------------------------------------------------

def jl_projection_matrix(d: int, r: int, rng: np.random.Generator) -> np.ndarray:
    """Entries N(0,1) scaled by 1/sqrt(r), so E[||Rx||^2] = ||x||^2."""
    return rng.standard_normal((d, r)) / np.sqrt(r)


def jl_reduce(X, r: int, seed: int = 0, chunk: int = 4096, **_) -> ReductionResult:
    n, d = X.shape
    rng = np.random.default_rng(seed)

    with PeakRSS() as mem:
        t0 = time.perf_counter()
        R = jl_projection_matrix(d, r, rng)
        Y = np.empty((n, r), dtype=np.float64)
        pos = 0
        for block in iter_chunks(X, chunk):
            Y[pos : pos + len(block)] = block @ R
            pos += len(block)
        wall = time.perf_counter() - t0

    flops = 2.0 * n * d * r + d * r  # matmul + drawing R
    return ReductionResult(
        Y=Y,
        method="jl",
        r=r,
        wall_time_s=wall,
        op_count=flops,
        op_count_kind="flops",
        flops=flops,
        svd_calls=0,
        peak_rss_delta_mb=mem.delta_mb,
        algo_state_mb=_mb(d * r * 8 + chunk * d * 8),
        input_bytes_mb=_mb(n * d * 8),
        n_passes=1,
        passes_note="single streaming pass; projection matrix known before the stream",
        extra={"seed": seed},
    )


# --------------------------------------------------------------------------------------
# 2. Frequent Directions (Liberty 2013)
# --------------------------------------------------------------------------------------

class FrequentDirections:
    """Deterministic streaming sketch of a matrix.

    Buffer is 2L x d. Rows are written in via vectorised slice assignment -- never a
    Python loop over individual rows -- and the SVD fires only when the buffer fills,
    i.e. once per L rows amortised, not once per row. That matters: a per-row-SVD
    implementation would lose to JL on wall clock for reasons that are about Python,
    not about algorithmic complexity, and it would poison the Phase 2 runtime story.

    Guarantee (Liberty 2013; Ghashami et al. 2016), for any k < L:

        ||X^T X - B^T B||_2  <=  ||X - X_k||_F^2 / (L - k)   <=   ||X||_F^2 / (L - k)

    where X_k is the best rank-k approximation of X. `covariance_error_report` below
    checks the empirical error against both forms.
    """

    def __init__(self, d: int, L: int, dtype=np.float64):
        if L < 2:
            raise ValueError("sketch size L must be >= 2")
        self.d = int(d)
        self.L = int(L)
        self.B = np.zeros((2 * self.L, self.d), dtype=dtype)
        self.nrows = 0          # occupied rows of the buffer
        self.n_svd = 0
        self.n_seen = 0
        self.svd_flops = 0.0

    # -- streaming interface ----------------------------------------------------------

    def append_chunk(self, A: np.ndarray) -> None:
        """Insert a block of rows. Vectorised: batch-write into free buffer slots."""
        A = np.asarray(A, dtype=self.B.dtype)
        m, pos = len(A), 0
        while pos < m:
            take = min(2 * self.L - self.nrows, m - pos)
            self.B[self.nrows : self.nrows + take] = A[pos : pos + take]
            self.nrows += take
            pos += take
            if self.nrows == 2 * self.L:
                self._shrink()
        self.n_seen += m

    def _shrink(self) -> None:
        """SVD the full buffer, subtract the L-th squared singular value, halve."""
        _, s, Vt = np.linalg.svd(self.B, full_matrices=False)
        self.n_svd += 1
        self.svd_flops += svd_flops(2 * self.L, self.d)

        delta = float(s[self.L - 1] ** 2) if len(s) >= self.L else 0.0
        s_new = np.sqrt(np.maximum(s**2 - delta, 0.0))

        # Rows L-1 .. onwards are now exactly zero (s is sorted descending), so the
        # sketch collapses back to at most L-1 nonzero rows.
        keep = min(self.L - 1, len(s_new))
        self.B[:] = 0.0
        self.B[:keep] = s_new[:keep, None] * Vt[:keep]
        self.nrows = keep

    def fit_stream(self, X, chunk: int = 4096) -> "FrequentDirections":
        for block in iter_chunks(X, chunk):
            self.append_chunk(block)
        return self

    # -- readout ----------------------------------------------------------------------

    def sketch(self) -> np.ndarray:
        """The current sketch B (only the occupied rows)."""
        return self.B[: self.nrows]

    def directions(self, r: int) -> np.ndarray:
        """Top-r right singular vectors of the sketch, as a d x r projection basis."""
        Bs = self.sketch()
        if len(Bs) == 0:
            raise RuntimeError("nothing streamed yet")
        _, s, Vt = np.linalg.svd(Bs, full_matrices=False)
        self.n_svd += 1
        self.svd_flops += svd_flops(len(Bs), self.d)
        r_eff = min(r, Vt.shape[0])
        V = Vt[:r_eff].T
        if r_eff < r:  # pad with zero columns if the sketch is rank-deficient
            V = np.hstack([V, np.zeros((self.d, r - r_eff))])
        return V

    @property
    def state_bytes(self) -> int:
        """Persistent working state: just the buffer. Independent of n."""
        return self.B.nbytes


def fd_reduce(X, r: int, L: int | None = None, chunk: int = 4096,
              seed: int = 0, **_) -> ReductionResult:
    """Stream X through a Frequent Directions sketch, then project onto its top-r basis.

    `L` is the sketch size and is a *separate* parameter from `r`; see
    `fd_candidate_L` for the theory-guided choices.
    """
    n, d = X.shape
    if L is None:
        L = 2 * r
    if L <= r:
        raise ValueError(f"sketch size L={L} must exceed the target rank r={r} "
                         "for Liberty's bound to say anything")

    with PeakRSS() as mem:
        t0 = time.perf_counter()
        fd = FrequentDirections(d, L)
        fd.fit_stream(X, chunk=chunk)          # pass 1: build the sketch
        V = fd.directions(r)                   # d x r
        Y = np.empty((n, r), dtype=np.float64)
        pos = 0
        for block in iter_chunks(X, chunk):    # pass 2: project (O(d*r) state)
            Y[pos : pos + len(block)] = block @ V
            pos += len(block)
        wall = time.perf_counter() - t0

    proj_flops = 2.0 * n * d * r
    total_flops = fd.svd_flops + proj_flops
    return ReductionResult(
        Y=Y,
        method="fd",
        r=r,
        wall_time_s=wall,
        op_count=fd.n_svd,
        op_count_kind="svd_calls",
        flops=total_flops,
        svd_calls=fd.n_svd,
        peak_rss_delta_mb=mem.delta_mb,
        algo_state_mb=_mb(fd.state_bytes + d * r * 8 + chunk * d * 8),
        input_bytes_mb=_mb(n * d * 8),
        n_passes=2,
        passes_note=("1 streaming pass to build the sketch (bounded memory, 2L x d); "
                     "+1 streaming pass to apply the resulting basis, which needs only "
                     "O(d*r) state. Never holds the full matrix."),
        extra={"L": L, "sketch_rows": int(fd.nrows), "n_seen": int(fd.n_seen),
               "sketch_state_mb": _mb(fd.state_bytes)},
    )


def fd_candidate_L(r: int, d: int, multipliers=(2, 4, 8)) -> list[int]:
    """Theory-guided sketch sizes for a target rank r.

    Liberty's bound is  err <= ||X||_F^2 / (L - r), so the error scales as 1/(L-r):
    L = 2r, 4r, 8r give bounds of 1/r, 1/(3r), 1/(7r) times ||X||_F^2. That is the
    reason to pick these three rather than sweep L blindly -- each one is a named
    point on the error curve, and they bracket the interesting regime.

    L is capped at d: a sketch with more rows than columns cannot help, since the
    buffer already spans the whole row space.
    """
    out = sorted({min(int(m * r), int(d)) for m in multipliers})
    return [L for L in out if L > r]


def covariance_error_report(X: np.ndarray, L: int, k: int,
                            chunk: int = 4096) -> dict:
    """Check FD's covariance approximation against Liberty's bound. Used by the tests.

    Returns the empirical spectral error ||X^T X - B^T B||_2 alongside both the loose
    bound (||X||_F^2 / (L-k)) and the tight residual bound (||X - X_k||_F^2 / (L-k)).
    """
    X = np.asarray(X, dtype=np.float64)
    fd = FrequentDirections(X.shape[1], L).fit_stream(X, chunk=chunk)
    B = fd.sketch()

    err = float(np.linalg.norm(X.T @ X - B.T @ B, 2))
    fro2 = float(np.sum(X**2))

    sv = np.linalg.svd(X, compute_uv=False)
    tail2 = float(np.sum(sv[k:] ** 2))  # ||X - X_k||_F^2

    loose = fro2 / (L - k)
    tight = tail2 / (L - k)
    return {
        "L": L,
        "k": k,
        "empirical_spectral_error": err,
        "bound_loose_frob": loose,
        "bound_tight_residual": tight,
        "X_frob_sq": fro2,
        "residual_frob_sq": tail2,
        "passes_loose": bool(err <= loose),
        "passes_tight": bool(err <= tight),
        "slack_vs_loose": loose / err if err > 0 else float("inf"),
        "n_svd_calls": fd.n_svd,
    }


# --------------------------------------------------------------------------------------
# 3. PCA / TruncatedSVD -- batch reference upper bounds
# --------------------------------------------------------------------------------------

def _randomized_svd_flops(n: int, d: int, r: int, n_oversamples: int, n_iter: int) -> float:
    """FLOPs for sklearn's randomized_range_finder + projected SVD."""
    q = r + n_oversamples
    # (2*n_iter + 2) passes of an n x d by d x q matmul, plus the small final SVD.
    return (2 * n_iter + 2) * 2.0 * n * d * q + svd_flops(q, d) + 2.0 * n * d * q


def tsvd_reduce(X, r: int, seed: int = 0, **_) -> ReductionResult:
    """Uncentered truncated SVD. The apples-to-apples batch reference for FD.

    FD sketches the *uncentered* Gram matrix X^T X, so the correct "what could a batch
    method do with the same objective" comparison is TruncatedSVD, not centered PCA.
    """
    from sklearn.decomposition import TruncatedSVD

    n, d = X.shape
    X = np.asarray(X, dtype=np.float64)
    n_iter, n_oversamples = 7, 10

    with PeakRSS() as mem:
        t0 = time.perf_counter()
        model = TruncatedSVD(n_components=r, algorithm="randomized",
                             n_iter=n_iter, random_state=seed)
        Y = model.fit_transform(X)
        wall = time.perf_counter() - t0

    flops = _randomized_svd_flops(n, d, r, n_oversamples, n_iter)
    return ReductionResult(
        Y=np.asarray(Y, dtype=np.float64),
        method="tsvd",
        r=r,
        wall_time_s=wall,
        op_count=flops,
        op_count_kind="flops",
        flops=flops,
        svd_calls=1,
        peak_rss_delta_mb=mem.delta_mb,
        algo_state_mb=_mb(n * d * 8 + d * r * 8),
        input_bytes_mb=_mb(n * d * 8),
        n_passes="batch",
        passes_note="batch method; needs the full matrix resident. Reference upper "
                    "bound only -- makes no streaming claim.",
        extra={"explained_variance_ratio_sum":
               float(np.sum(model.explained_variance_ratio_))},
    )


def pca_reduce(X, r: int, seed: int = 0, **_) -> ReductionResult:
    """Centered PCA via sklearn's randomized solver. The pilot's variant.

    Kept so Stage A can reproduce the pilot's published distortion numbers exactly.
    Distances are shift-invariant, so centering does not change the geometry of the
    output -- it changes *which subspace* is chosen (covariance vs. second moment).
    """
    from sklearn.decomposition import PCA

    n, d = X.shape
    X = np.asarray(X, dtype=np.float64)
    n_oversamples = 10
    n_iter = 7 if max(n, d) <= 10 * min(n, d) else 4  # sklearn's 'auto' rule

    with PeakRSS() as mem:
        t0 = time.perf_counter()
        model = PCA(n_components=r, svd_solver="randomized", random_state=seed)
        Y = model.fit_transform(X)
        wall = time.perf_counter() - t0

    flops = _randomized_svd_flops(n, d, r, n_oversamples, n_iter)
    return ReductionResult(
        Y=np.asarray(Y, dtype=np.float64),
        method="pca",
        r=r,
        wall_time_s=wall,
        op_count=flops,
        op_count_kind="flops",
        flops=flops,
        svd_calls=1,
        peak_rss_delta_mb=mem.delta_mb,
        algo_state_mb=_mb(n * d * 8 + d * r * 8),
        input_bytes_mb=_mb(n * d * 8),
        n_passes="batch",
        passes_note="batch method; needs the full matrix resident. Reference upper "
                    "bound only -- makes no streaming claim.",
        extra={"explained_variance_ratio_sum":
               float(np.sum(model.explained_variance_ratio_))},
    )


# --------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------

METHODS = {
    "jl": jl_reduce,
    "fd": fd_reduce,
    "tsvd": tsvd_reduce,
    "pca": pca_reduce,
}

METHOD_LABELS = {
    "jl": "JL (random projection)",
    "fd": "Frequent Directions",
    "tsvd": "TruncatedSVD (uncentered, batch)",
    "pca": "PCA (centered, batch)",
}


def reduce(method: str, X, r: int, **kwargs) -> ReductionResult:
    """The unified entry point: reduce(method, X, r, ...) -> ReductionResult."""
    if method not in METHODS:
        raise KeyError(f"unknown method {method!r}; have {sorted(METHODS)}")
    return METHODS[method](X, r, **kwargs)
