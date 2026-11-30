"""Phase 3 Task 3 -- why is FD nearly identical to PCA?

Phase 2 established *that* FD matches PCA's Recall@10 to within seed noise. This asks
*why*, by looking at the subspaces the methods actually learn rather than at the
retrieval scores they produce. Two outcomes were possible going in and both would have
been interesting: FD and PCA could be finding near-identical subspaces, or genuinely
different subspaces that happen to serve retrieval equally well. This measures which.

No new retrieval cells are run -- the recall numbers are Phase 2's, joined in for the
"alongside the recall gap" comparison. `methods.py` / `evaluation.py` / `data.py` are
imported read-only; the FD sketch, the JL projection matrix, and the PCA/TruncatedSVD
fits are all produced by calling their existing public APIs.

Metrics
-------
**Subspace overlap** (the specified normalized form):

    overlap(A, B) = || V_A^T V_B ||_F^2 / r

with V_A, V_B the d x r orthonormal bases. This is the sum of squared cosines of the
principal angles between the subspaces, divided by r: 0 for orthogonal subspaces, 1 for
identical ones, and comparable across different r. For a random r-dim subspace against
a fixed one the expectation is r/d, which is the natural null baseline and is reported
alongside (JL provides the empirical version of it).

**Rogue dimensions.** Reference directions u_1..u_k are the top-k eigenvectors of the
*original* data's centred covariance -- PCA's "important directions", defined on the
data rather than on any method's output. For a method whose retained subspace has
orthonormal basis Q, the reconstruction is X_c Q Q^T, whose covariance is
Q Q^T Sigma Q Q^T, so the variance it preserves along u_j is

    preserved_j = (u_j^T Q Q^T Sigma Q Q^T u_j) / lambda_j
                = (a_j^T (Q^T Sigma Q) a_j) / lambda_j,     a_j = Q^T u_j

which is 1 when the subspace contains u_j and 0 when it is orthogonal to it. This is
the direct test of whether FD "sees" the same structure PCA does: if FD preserves
substantially more reference variance than JL, it is finding those directions rather
than averaging over them.

`alignment_j = ||Q^T u_j||^2` is reported too as the simpler geometric companion (how
much of u_j lies in the retained subspace, independent of how much variance it carries).

A note on centring: FD and TruncatedSVD approximate the *uncentred* second moment
X^T X, while PCA centres first. Both references are therefore computed and reported,
so an FD-vs-PCA overlap below 1 can be attributed to the centring difference rather
than to sketching error when that is what is going on.

Run:  python code/phase3_subspace.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase3_config as p3cfg     # noqa: E402
import phase2_config as p2cfg     # noqa: E402
import data as data_mod           # noqa: E402  (read-only)
import experiment_runner as run   # noqa: E402
import methods as m               # noqa: E402  (read-only)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def hr(t: str) -> None:
    print("\n" + "=" * 80)
    print(t)
    print("=" * 80)


# --------------------------------------------------------------------------------------
# Subspace primitives
# --------------------------------------------------------------------------------------

def subspace_overlap(V_a: np.ndarray, V_b: np.ndarray) -> float:
    """|| V_a^T V_b ||_F^2 / r  -- 0 = orthogonal, 1 = identical, comparable across r."""
    if V_a.shape != V_b.shape:
        raise ValueError(f"basis shape mismatch {V_a.shape} vs {V_b.shape}")
    r = V_a.shape[1]
    return float(np.linalg.norm(V_a.T @ V_b, "fro") ** 2 / r)


def orthonormalize(M: np.ndarray) -> np.ndarray:
    """Orthonormal basis for the column space (JL's projection matrix is not orthonormal).

    JL retains exactly the information in X @ R, from which the projection of X onto
    span(R) is recoverable, so span(R) is the subspace JL keeps and QR gives its basis.
    """
    Q, _ = np.linalg.qr(M)
    return Q


def dataset_moments(path: Path, chunk: int = 8192) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centred covariance, uncentred second moment, and mean -- streamed in row chunks."""
    X = np.load(path, mmap_mode="r")
    n, d = X.shape
    s = np.zeros(d, dtype=np.float64)
    M = np.zeros((d, d), dtype=np.float64)
    for i in range(0, n, chunk):
        B = np.asarray(X[i : i + chunk], dtype=np.float64)
        s += B.sum(axis=0)
        M += B.T @ B
    mean = s / n
    Sigma = (M - n * np.outer(mean, mean)) / (n - 1)
    second_moment = M / n
    return Sigma, second_moment, mean


def preserved_variance(Q: np.ndarray, Sigma: np.ndarray, U_ref: np.ndarray,
                       lam_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(preserved_j, alignment_j) for each reference direction."""
    A = Q.T @ U_ref                      # r x k, columns a_j
    S = Q.T @ Sigma @ Q                  # r x r
    preserved = np.einsum("ij,ik,kj->j", A, S, A) / lam_ref
    alignment = np.einsum("ij,ij->j", A, A)
    return preserved, alignment


def captured_variance_fraction(Q: np.ndarray, Sigma: np.ndarray) -> float:
    """trace(Q^T Sigma Q) / trace(Sigma): share of total variance the subspace retains."""
    return float(np.trace(Q.T @ Sigma @ Q) / np.trace(Sigma))


# --------------------------------------------------------------------------------------
# Phase 2 recall join
# --------------------------------------------------------------------------------------

def phase2_recall_gaps() -> dict:
    """(dataset, r) -> {fd, pca, tsvd, jl} mean Recall@10 from Phase 2's locked run."""
    path = RESULTS_DIR / "checkpoint_phase2.jsonl"
    acc: dict[tuple, dict[str, list]] = {}
    if not path.exists():
        return {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("status") != "ok" or "base" not in (rec.get("cell_group") or ""):
            continue
        if rec["method"] == "fd" and rec["L"] != p2cfg.fd_primary_L(rec["r"], rec["d"]):
            continue
        acc.setdefault((rec["dataset"], rec["r"]), {}).setdefault(
            rec["method"], []).append(rec["recall_at_10"])
    return {f"{ds}|{r}": {meth: float(np.mean(v)) for meth, v in d.items()}
            for (ds, r), d in acc.items()}


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def analyse_dataset(name: str, path: Path, verbose: bool = True) -> dict:
    from sklearn.decomposition import PCA, TruncatedSVD

    d = p3cfg.D
    k_ref = p3cfg.T3_TOP_K_REFERENCE

    if verbose:
        print(f"\n  [{name}] moments ...")
    t0 = time.perf_counter()
    Sigma, M2, mean = dataset_moments(path)
    if verbose:
        print(f"    moments in {time.perf_counter() - t0:.1f}s  "
              f"(||mean||={np.linalg.norm(mean):.4f}, trace(Sigma)={np.trace(Sigma):.4f})")

    # Reference directions: exact top-k eigenvectors of the centred covariance.
    evals, evecs = np.linalg.eigh(Sigma)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    U_ref = evecs[:, :k_ref]
    lam_ref = evals[:k_ref]
    eff_dim = float(evals.sum() ** 2 / (evals ** 2).sum())

    # Exact uncentred eigenbasis too: that -- not PCA's centred basis -- is the object
    # FD and TruncatedSVD are actually trying to approximate.
    evals_u, evecs_u = np.linalg.eigh(M2)
    order_u = np.argsort(evals_u)[::-1]
    evecs_u = evecs_u[:, order_u]

    # Every method here (including PCA and TruncatedSVD, which methods.py runs with
    # svd_solver="randomized") is an APPROXIMATION to one of these exact bases. Scoring
    # each against its own exact target separates "FD sketches imperfectly" from
    # "the randomized solver is itself imperfect on this spectrum" -- which matters,
    # because on a flat spectrum the randomized solver is far from exact.
    spectral_decay = float(evals[0] / evals[min(len(evals) - 1, d - 1)]) \
        if evals[min(len(evals) - 1, d - 1)] > 1e-12 else float("inf")

    X64 = np.asarray(np.load(path, mmap_mode="r"), dtype=np.float64)

    # FD is deterministic (fd_reduce takes a seed but never uses it), so each distinct
    # sketch size is built exactly once and reused for every r that maps to it.
    fd_sketches: dict[int, m.FrequentDirections] = {}
    for r in p3cfg.T3_R_GRID:
        L = p3cfg.fd_primary_L(r, d)
        if L <= r or L in fd_sketches:
            continue
        if verbose:
            print(f"    FD sketch L={L} ...", end="", flush=True)
        t0 = time.perf_counter()
        fd_sketches[L] = m.FrequentDirections(d, L).fit_stream(
            np.load(path, mmap_mode="r"), chunk=4096)
        if verbose:
            print(f" {time.perf_counter() - t0:.1f}s")

    rows: list[dict] = []
    curves: dict[str, dict] = {}

    for r in p3cfg.T3_R_GRID:
        L = p3cfg.fd_primary_L(r, d)
        if L <= r:
            continue

        V_fd = fd_sketches[L].directions(r)
        bases_pca, bases_tsvd, bases_jl = [], [], []
        for seed in p3cfg.SEEDS:
            bases_pca.append(PCA(n_components=r, svd_solver="randomized",
                                 random_state=seed).fit(X64).components_.T)
            bases_tsvd.append(TruncatedSVD(n_components=r, algorithm="randomized",
                                           n_iter=7, random_state=seed
                                           ).fit(X64).components_.T)
            bases_jl.append(orthonormalize(
                m.jl_projection_matrix(d, r, np.random.default_rng(seed))))

        def agg(vals):
            v = np.asarray(vals, dtype=float)
            return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else 0.0)

        ov_fd_pca = agg([subspace_overlap(V, V_fd) for V in bases_pca])
        ov_fd_tsvd = agg([subspace_overlap(V, V_fd) for V in bases_tsvd])
        ov_jl_pca = agg([subspace_overlap(Vp, Qj)
                        for Vp, Qj in zip(bases_pca, bases_jl)])
        ov_tsvd_pca = agg([subspace_overlap(Vp, Vt)
                          for Vp, Vt in zip(bases_pca, bases_tsvd)])

        # Each method against its OWN exact target (see note above).
        U_exact_c = evecs[:, :r]
        U_exact_u = evecs_u[:, :r]
        ov_fd_exact_u = subspace_overlap(U_exact_u, V_fd)
        ov_fd_exact_c = subspace_overlap(U_exact_c, V_fd)
        ov_pca_exact = agg([subspace_overlap(U_exact_c, V) for V in bases_pca])
        ov_tsvd_exact = agg([subspace_overlap(U_exact_u, V) for V in bases_tsvd])

        cap_fd = captured_variance_fraction(V_fd, Sigma)
        cap_pca = agg([captured_variance_fraction(V, Sigma) for V in bases_pca])
        cap_jl = agg([captured_variance_fraction(Q, Sigma) for Q in bases_jl])

        pres_fd, algn_fd = preserved_variance(V_fd, Sigma, U_ref, lam_ref)
        pres_pca_all = [preserved_variance(V, Sigma, U_ref, lam_ref) for V in bases_pca]
        pres_jl_all = [preserved_variance(Q, Sigma, U_ref, lam_ref) for Q in bases_jl]

        def ref_frac(pres):
            return float((pres * lam_ref).sum() / lam_ref.sum())

        rf_fd = ref_frac(pres_fd)
        rf_pca = agg([ref_frac(p) for p, _ in pres_pca_all])
        rf_jl = agg([ref_frac(p) for p, _ in pres_jl_all])

        rows.append({
            "dataset": name, "r": r, "L": L, "d": d, "k_ref": k_ref,
            "overlap_fd_pca_mean": ov_fd_pca[0], "overlap_fd_pca_std": ov_fd_pca[1],
            "overlap_fd_tsvd_mean": ov_fd_tsvd[0], "overlap_fd_tsvd_std": ov_fd_tsvd[1],
            "overlap_jl_pca_mean": ov_jl_pca[0], "overlap_jl_pca_std": ov_jl_pca[1],
            "overlap_tsvd_pca_mean": ov_tsvd_pca[0], "overlap_tsvd_pca_std": ov_tsvd_pca[1],
            "overlap_random_null": r / d,
            "overlap_fd_vs_exact_uncentred": ov_fd_exact_u,
            "overlap_fd_vs_exact_centred": ov_fd_exact_c,
            "overlap_pca_vs_exact_mean": ov_pca_exact[0],
            "overlap_pca_vs_exact_std": ov_pca_exact[1],
            "overlap_tsvd_vs_exact_mean": ov_tsvd_exact[0],
            "overlap_tsvd_vs_exact_std": ov_tsvd_exact[1],
            "captured_var_fd": cap_fd,
            "captured_var_pca_mean": cap_pca[0], "captured_var_pca_std": cap_pca[1],
            "captured_var_jl_mean": cap_jl[0], "captured_var_jl_std": cap_jl[1],
            "ref_var_preserved_fd": rf_fd,
            "ref_var_preserved_pca_mean": rf_pca[0], "ref_var_preserved_pca_std": rf_pca[1],
            "ref_var_preserved_jl_mean": rf_jl[0], "ref_var_preserved_jl_std": rf_jl[1],
        })

        if r == p3cfg.T3_REPRESENTATIVE_R:
            curves[name] = {
                "r": r, "L": L,
                "eigenvalues": lam_ref.tolist(),
                "preserved_fd": pres_fd.tolist(),
                "preserved_pca": np.mean([p for p, _ in pres_pca_all], axis=0).tolist(),
                "preserved_jl": np.mean([p for p, _ in pres_jl_all], axis=0).tolist(),
                "alignment_fd": algn_fd.tolist(),
                "alignment_pca": np.mean([a for _, a in pres_pca_all], axis=0).tolist(),
                "alignment_jl": np.mean([a for _, a in pres_jl_all], axis=0).tolist(),
            }

        if verbose:
            print(f"    r={r:<4} L={L:<4} | FD-PCA={ov_fd_pca[0]:.4f} "
                  f"FD-TSVD={ov_fd_tsvd[0]:.4f} JL-PCA={ov_jl_pca[0]:.4f} "
                  f"(null={r/d:.4f}) || vs EXACT: FD={ov_fd_exact_u:.4f} "
                  f"PCA={ov_pca_exact[0]:.4f} TSVD={ov_tsvd_exact[0]:.4f} "
                  f"|| ref-var FD={rf_fd:.4f} JL={rf_jl[0]:.4f} PCA={rf_pca[0]:.4f}")

    del X64
    return {"rows": rows, "curves": curves,
            "effective_dimension": eff_dim,
            "mean_norm": float(np.linalg.norm(mean)),
            "total_variance": float(np.trace(Sigma)),
            "spectral_decay_lam0_over_lamlast": spectral_decay,
            "spectrum_top": evals[:k_ref].tolist()}


def main() -> int:
    hr("PHASE 3 -- Task 3: subspace mechanism  [EXPLORATORY]")

    paths = {
        "real": data_mod._cache_paths(p3cfg.CORPUS, data_mod.EMBED_MODEL,
                                      p3cfg.N_HEADLINE, 0)[0],
        "gaussian": DATA_DIR / f"phase2_gaussian_n{p3cfg.N_HEADLINE}_d{p3cfg.D}.npy",
    }

    out: dict = {"config": p3cfg.config_snapshot(), "datasets": {},
                "phase2_recall": phase2_recall_gaps()}
    t_start = time.perf_counter()

    for name in p3cfg.T3_DATASETS:
        path = paths[name]
        if not path.exists():
            raise FileNotFoundError(f"missing dataset file for {name}: {path}")
        out["datasets"][name] = analyse_dataset(name, path)

    out["elapsed_s"] = time.perf_counter() - t_start
    dest = RESULTS_DIR / "phase3_subspace.json"
    run.atomic_write_json(dest, out)

    hr("Task 3 complete")
    for name, res in out["datasets"].items():
        print(f"  {name}: effective_dimension={res['effective_dimension']:.1f}, "
              f"||mean||={res['mean_norm']:.4f}")
    print(f"  elapsed: {out['elapsed_s']:.1f}s")
    print(f"  -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
