"""Evaluation: ground-truth Recall@K, and geometric distance distortion.

The two are kept deliberately separate. Distortion is a statement about geometry --
does the map preserve pairwise distances. Recall@K is a statement about the task --
does the map preserve who is near whom. The pilot showed those can come apart (a random
map has data-independent distortion but the retrieval consequences are not obviously
data-independent), and this project's whole point is to not conflate them.

Everything here is chunked by construction. A naive
    ((Q[:, None, :] - C[None, :, :]) ** 2).sum(-1)
at Stage B scale (2000 queries x 50000 corpus x 384 dims) asks for 2.9 TB in one
allocation. So instead: process queries in chunks, compute the cross term with a
matmul via ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b, clamp at zero before any sqrt
(the expansion is not exact in floating point and does produce small negatives),
and use argpartition rather than a full sort.
"""

from __future__ import annotations

import numpy as np

# Cap on how much a single distance block may allocate. 64 MB of float64 is ~8.4M
# entries, which comfortably fits in cache-friendly territory and never surprises us.
_MAX_BLOCK_BYTES = 64 * 1024**2


# --------------------------------------------------------------------------------------
# Chunked exact k-NN
# --------------------------------------------------------------------------------------

def _auto_chunk(n_corpus: int, requested: int | None) -> int:
    """Pick a query-chunk size that keeps one distance block under the byte cap."""
    if requested is not None:
        return max(1, int(requested))
    return max(1, min(100, int(_MAX_BLOCK_BYTES // (8 * max(1, n_corpus)))))


def exact_knn(corpus: np.ndarray, queries: np.ndarray, K: int,
              query_ids: np.ndarray | None = None,
              chunk: int | None = None) -> np.ndarray:
    """Exact K nearest neighbours of each query within `corpus`, by Euclidean distance.

    `query_ids` gives each query's own index in the corpus, when queries are drawn from
    the corpus; those self-matches are excluded (a point is trivially its own nearest
    neighbour at distance 0, and counting it inflates every recall number by 1/K).

    Returns an (n_queries, K) int32 array of corpus indices, sorted nearest-first.
    """
    corpus = np.ascontiguousarray(corpus, dtype=np.float64)
    queries = np.ascontiguousarray(queries, dtype=np.float64)
    n_corpus = corpus.shape[0]
    n_q = queries.shape[0]

    max_k = n_corpus - (1 if query_ids is not None else 0)
    if K >= max_k:
        raise ValueError(f"K={K} too large for a corpus of {n_corpus}")

    chunk = _auto_chunk(n_corpus, chunk)
    c_sq = np.einsum("ij,ij->i", corpus, corpus)
    out = np.empty((n_q, K), dtype=np.int32)

    for s in range(0, n_q, chunk):
        Q = queries[s : s + chunk]
        m = len(Q)
        q_sq = np.einsum("ij,ij->i", Q, Q)

        # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b, cross term as one matmul.
        d2 = q_sq[:, None] + c_sq[None, :]
        d2 -= 2.0 * (Q @ corpus.T)
        np.maximum(d2, 0.0, out=d2)  # kill the tiny negatives the expansion produces

        if query_ids is not None:
            d2[np.arange(m), query_ids[s : s + chunk]] = np.inf

        part = np.argpartition(d2, K, axis=1)[:, :K]
        part_d = np.take_along_axis(d2, part, axis=1)
        out[s : s + m] = np.take_along_axis(part, np.argsort(part_d, axis=1), axis=1)

    return out


def recall_at_multiple_k(ground_truth: np.ndarray, approx: np.ndarray,
                         ks=(1, 5, 10)) -> dict[int, float]:
    """Recall@k for several k, all read off one K_max-nearest-neighbour computation.

    Both arrays must be (n_queries, K_max), sorted nearest-first, from the same K_max
    call -- then ground_truth[:, :k] / approx[:, :k] are valid top-k prefixes for every
    k <= K_max, so Recall@1/@5/@10 cost one exact_knn call each side, not three.
    """
    if ground_truth.shape != approx.shape:
        raise ValueError(f"shape mismatch {ground_truth.shape} vs {approx.shape}")
    K_max = ground_truth.shape[1]
    out: dict[int, float] = {}
    for k in ks:
        if k > K_max:
            raise ValueError(f"k={k} exceeds the computed K_max={K_max}")
        hits = sum(len(np.intersect1d(g[:k], a[:k], assume_unique=False))
                   for g, a in zip(ground_truth, approx))
        out[k] = float(hits) / (len(ground_truth) * k)
    return out


def score_recall_multi(Y: np.ndarray, query_ids: np.ndarray, ground_truth: np.ndarray,
                       ks=(1, 5, 10), chunk: int | None = None) -> dict[int, float]:
    """Recall@k for several k against a precomputed ground truth, from raw arrays.

    This is the array-only counterpart to `RecallHarness.score` -- it takes exactly the
    arrays `build_harness_cache` persists, so a worker process that has loaded a
    harness cache file (rather than rebuilt a RecallHarness object) can score a
    reduced representation without reconstructing the class.
    """
    K_max = ground_truth.shape[1]
    approx = exact_knn(Y, np.asarray(Y)[query_ids], K_max,
                       query_ids=query_ids, chunk=chunk)
    return recall_at_multiple_k(ground_truth, approx, ks=ks)


def score_distortion_arrays(Y: np.ndarray, pair_i: np.ndarray, pair_j: np.ndarray,
                            d_orig: np.ndarray) -> dict:
    """Array-only counterpart to `DistortionHarness.score`."""
    return distortion_stats(d_orig, pair_distances(Y, pair_i, pair_j))


def build_harness_cache(X: np.ndarray, K: int, n_queries: int, n_pairs: int | None,
                        seed: int, out_path) -> dict:
    """Compute ground truth once and persist it to a small .npz, for cross-process reuse.

    Written once per dataset by the orchestrating process (which can use full BLAS
    threading for the one-time exact-kNN cost); every worker cell for that dataset then
    loads this file instead of recomputing ground truth, which is the whole point --
    exact kNN over the full corpus is exactly the expensive step every method must be
    scored against identically.
    """
    rh = RecallHarness(X, K=K, n_queries=n_queries, seed=seed)
    dh = DistortionHarness(X, n_pairs=n_pairs, seed=seed)
    np.savez(out_path, query_ids=rh.query_ids, ground_truth=rh.ground_truth,
             pair_i=dh.i, pair_j=dh.j, d_orig=dh.d_orig,
             K=np.array(K), pairs_mode=np.array(dh.mode))
    return {"K": K, "n_queries": int(len(rh.query_ids)), "pairs_mode": dh.mode,
            "n_pairs_used": int(len(dh.i))}


def load_harness_cache(path) -> dict:
    """Load a harness cache written by `build_harness_cache`, as a plain dict of arrays."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def recall_at_k(ground_truth: np.ndarray, approx: np.ndarray) -> float:
    """Mean over queries of |GT_K intersect approx_K| / K.

    Ground truth always comes from the original uncompressed space -- never from
    another method's output.
    """
    if ground_truth.shape != approx.shape:
        raise ValueError(f"shape mismatch {ground_truth.shape} vs {approx.shape}")
    K = ground_truth.shape[1]
    hits = sum(len(np.intersect1d(g, a, assume_unique=False))
               for g, a in zip(ground_truth, approx))
    return float(hits) / (len(ground_truth) * K)


def sample_queries(n: int, n_queries: int, seed: int = 0) -> np.ndarray:
    """A fixed query set drawn from the corpus, as corpus indices."""
    n_queries = min(n_queries, n)
    return np.sort(np.random.default_rng(seed + 7).choice(n, n_queries, replace=False))


class RecallHarness:
    """Ground truth computed once in the original space, reused for every method.

    Holding the harness (rather than a free function) is what enforces the rule that
    every method is scored against the *same* exact baseline.
    """

    def __init__(self, X: np.ndarray, K: int = 10, n_queries: int = 1000,
                 seed: int = 0, chunk: int | None = None):
        self.K = K
        self.query_ids = sample_queries(X.shape[0], n_queries, seed=seed)
        self.chunk = chunk
        self.ground_truth = exact_knn(X, np.asarray(X)[self.query_ids], K,
                                      query_ids=self.query_ids, chunk=chunk)

    def score(self, Y: np.ndarray) -> float:
        """Recall@K of the compressed representation Y against the exact baseline."""
        approx = exact_knn(Y, np.asarray(Y)[self.query_ids], self.K,
                           query_ids=self.query_ids, chunk=self.chunk)
        return recall_at_k(self.ground_truth, approx)

    def score_multi_k(self, Y: np.ndarray, ks=(1, 5, 10)) -> dict[int, float]:
        """Recall@k for several k <= self.K, from one exact_knn pass at K=self.K."""
        return score_recall_multi(Y, self.query_ids, self.ground_truth, ks=ks,
                                  chunk=self.chunk)


# --------------------------------------------------------------------------------------
# Geometric distance distortion (the pilot's measurement)
# --------------------------------------------------------------------------------------

def all_pairs(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Every i<j pair. Only sane for small n -- n=400 gives 79,800 pairs."""
    i, j = np.triu_indices(n, k=1)
    return i.astype(np.int64), j.astype(np.int64)


def sample_pairs(n: int, n_pairs: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """n_pairs random index pairs with i != j."""
    rng = np.random.default_rng(seed + 99)
    i = rng.integers(0, n, size=n_pairs)
    j = rng.integers(0, n, size=n_pairs)
    clash = i == j
    while clash.any():
        j[clash] = rng.integers(0, n, size=int(clash.sum()))
        clash = i == j
    return i, j


def make_pairs(n: int, n_pairs: int | None, seed: int = 0,
              max_all_pairs: int = 2_000_000) -> tuple[np.ndarray, np.ndarray, str]:
    """All pairs when that is affordable and asked for, otherwise a sample.

    `n_pairs=None` means "all pairs" -- which is what the pilot's PCA comparison did at
    n=400. Above `max_all_pairs` we refuse and sample instead rather than quietly
    allocating tens of gigabytes, and the returned mode string says which happened.
    """
    if n_pairs is None:
        total = n * (n - 1) // 2
        if total <= max_all_pairs:
            i, j = all_pairs(n)
            return i, j, f"all_pairs({total})"
        n_pairs = max_all_pairs
        i, j = sample_pairs(n, n_pairs, seed=seed)
        return i, j, f"sampled({n_pairs}) [all_pairs would be {total}]"
    i, j = sample_pairs(n, n_pairs, seed=seed)
    return i, j, f"sampled({n_pairs})"


def pair_distances(X: np.ndarray, i: np.ndarray, j: np.ndarray,
                   chunk: int = 500_000) -> np.ndarray:
    """||X_i - X_j|| for the given pairs, chunked over pairs.

    Chunking matters at Stage B: 2M pairs x 384 dims as one difference array is 6 GB.
    """
    X = np.asarray(X, dtype=np.float64)
    out = np.empty(len(i), dtype=np.float64)
    for s in range(0, len(i), chunk):
        block = X[i[s : s + chunk]] - X[j[s : s + chunk]]
        np.sqrt(np.einsum("ij,ij->i", block, block), out=out[s : s + chunk])
    return out


def distortion_stats(d_orig: np.ndarray, d_proj: np.ndarray,
                     tol: float = 1e-12) -> dict:
    """|d_proj - d_orig| / d_orig, summarised. Degenerate (zero-distance) pairs dropped.

    p95 is the headline statistic, matching the pilot.
    """
    keep = d_orig > tol
    rel = np.abs(d_proj[keep] - d_orig[keep]) / d_orig[keep]
    return {
        "p95": float(np.percentile(rel, 95)),
        "mean": float(rel.mean()),
        "median": float(np.median(rel)),
        "max": float(rel.max()),
        "n_pairs_used": int(keep.sum()),
        "n_pairs_dropped": int((~keep).sum()),
    }


class DistortionHarness:
    """Original-space pair distances computed once, reused for every method."""

    def __init__(self, X: np.ndarray, n_pairs: int | None = None, seed: int = 0):
        self.i, self.j, self.mode = make_pairs(X.shape[0], n_pairs, seed=seed)
        self.d_orig = pair_distances(X, self.i, self.j)

    def score(self, Y: np.ndarray) -> dict:
        return distortion_stats(self.d_orig, pair_distances(Y, self.i, self.j))
