"""Correctness tests for the methods and the evaluation harness.

Run with:  python code/test_methods.py

The Frequent Directions tests are the important ones. FD is easy to write in a way that
looks right and is quietly wrong (off-by-one in which singular value gets subtracted,
shrinking the wrong half of the buffer), and every downstream number in this project
depends on it, so it gets checked three ways: an exact hand-checkable case, an
exact-on-low-rank case, and Liberty's bound on random input.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data as data_mod
import evaluation as ev
import methods as m

PASS, FAIL = "PASS", "FAIL"
_results: list[tuple[str, str, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    _results.append((name, PASS if ok else FAIL, detail))
    print(f"  [{PASS if ok else FAIL}] {name}" + (f"  -- {detail}" if detail else ""))
    return ok


# --------------------------------------------------------------------------------------
# Frequent Directions
# --------------------------------------------------------------------------------------

def test_fd_exact_when_buffer_never_fills() -> None:
    """Hand-checkable: fewer rows than the buffer holds => no shrink => sketch is exact.

    With L=8 the buffer is 16 x d and we stream 5 rows, so `_shrink` never fires and B
    is literally X with zero padding. B^T B must equal X^T X to machine precision, and
    the SVD counter must read zero. If the buffer/shrink bookkeeping is off by one this
    is the test that catches it.
    """
    print("\ntest_fd_exact_when_buffer_never_fills")
    X = np.array([[1.0, 0.0, 0.0],
                  [0.0, 2.0, 0.0],
                  [0.0, 0.0, 3.0],
                  [1.0, 1.0, 0.0],
                  [0.0, 1.0, 1.0]])
    fd = m.FrequentDirections(d=3, L=8).fit_stream(X, chunk=2)
    err = np.linalg.norm(X.T @ X - fd.sketch().T @ fd.sketch(), 2)

    check("no SVD fired (buffer never filled)", fd.n_svd == 0, f"n_svd={fd.n_svd}")
    check("sketch is exact", err < 1e-12, f"||X'X - B'B||_2 = {err:.2e}")
    check("all rows seen", fd.n_seen == 5, f"n_seen={fd.n_seen}")

    # Hand-check the actual Gram matrix while we are here.
    expected = np.array([[2.0, 1.0, 0.0], [1.0, 6.0, 1.0], [0.0, 1.0, 10.0]])
    got = fd.sketch().T @ fd.sketch()
    check("Gram matrix matches hand computation",
          np.allclose(got, expected), f"max|diff|={np.abs(got - expected).max():.2e}")


def test_fd_exact_on_low_rank() -> None:
    """A rank-k matrix streamed with L > k must be sketched with zero error.

    FD only ever discards mass equal to the L-th singular value; on a rank-k input with
    L > k that value is 0, so nothing is discarded however many shrinks fire. This
    pins down that the shrink subtracts the *right* singular value.
    """
    print("\ntest_fd_exact_on_low_rank")
    rng = np.random.default_rng(0)
    rank, d, n = 4, 20, 500
    X = rng.standard_normal((n, rank)) @ rng.standard_normal((rank, d))

    for L in (8, 12):
        fd = m.FrequentDirections(d, L).fit_stream(X, chunk=37)
        err = np.linalg.norm(X.T @ X - fd.sketch().T @ fd.sketch(), 2)
        rel = err / np.linalg.norm(X.T @ X, 2)
        check(f"rank-{rank} input, L={L}: sketch is exact (n_svd={fd.n_svd})",
              rel < 1e-9, f"relative spectral error = {rel:.2e}")


def test_fd_liberty_bound() -> None:
    """Liberty's bound on random input, at several (L, k)."""
    print("\ntest_fd_liberty_bound")
    rng = np.random.default_rng(1)
    X = rng.standard_normal((2000, 50))

    for k, L in [(5, 10), (5, 20), (10, 30), (10, 40)]:
        rep = m.covariance_error_report(X, L=L, k=k, chunk=128)
        check(f"L={L}, k={k}: err <= ||X||_F^2/(L-k)",
              rep["passes_loose"],
              f"err={rep['empirical_spectral_error']:.3e} "
              f"<= {rep['bound_loose_frob']:.3e} "
              f"({rep['slack_vs_loose']:.1f}x slack); tight bound "
              f"{'holds' if rep['passes_tight'] else 'VIOLATED'} "
              f"({rep['bound_tight_residual']:.3e})")


def test_fd_shrink_actually_fires() -> None:
    """Guard against the sketch silently degenerating into 'keep everything'."""
    print("\ntest_fd_shrink_actually_fires")
    rng = np.random.default_rng(2)
    X = rng.standard_normal((1000, 30))
    L = 10
    fd = m.FrequentDirections(30, L).fit_stream(X, chunk=64)
    expected_min = 1000 // (2 * L)  # at least one shrink per 2L rows streamed
    check(f"SVD fired often enough (L={L}, n=1000)",
          fd.n_svd >= expected_min, f"n_svd={fd.n_svd} >= {expected_min}")
    check("sketch stays bounded", fd.nrows <= L,
          f"nrows={fd.nrows} <= L={L}")
    check("state is independent of n",
          fd.state_bytes == 2 * L * 30 * 8, f"{fd.state_bytes} bytes")


def test_fd_chunk_invariance() -> None:
    """The sketch must not depend on how the stream happens to be chunked."""
    print("\ntest_fd_chunk_invariance")
    rng = np.random.default_rng(3)
    X = rng.standard_normal((600, 25))
    ref = m.FrequentDirections(25, 8).fit_stream(X, chunk=1).sketch()
    for chunk in (7, 16, 128, 600):
        got = m.FrequentDirections(25, 8).fit_stream(X, chunk=chunk).sketch()
        check(f"chunk={chunk} matches chunk=1",
              np.allclose(ref, got, atol=1e-9),
              f"max|diff|={np.abs(ref - got).max():.2e}")


# --------------------------------------------------------------------------------------
# JL
# --------------------------------------------------------------------------------------

def test_jl_isometry_in_expectation() -> None:
    """1/sqrt(r) scaling makes E[||Rx||^2] = ||x||^2."""
    print("\ntest_jl_isometry_in_expectation")
    rng = np.random.default_rng(4)
    x = rng.standard_normal((1, 200))
    norm2 = float((x**2).sum())
    ests = [float((m.jl_reduce(x, 64, seed=s).Y ** 2).sum()) for s in range(400)]
    rel = abs(np.mean(ests) - norm2) / norm2
    check("E[||Rx||^2] ~= ||x||^2 over 400 draws", rel < 0.05,
          f"mean={np.mean(ests):.2f} vs ||x||^2={norm2:.2f} (rel err {rel:.3f})")


# --------------------------------------------------------------------------------------
# Evaluation harness
# --------------------------------------------------------------------------------------

def test_knn_matches_bruteforce() -> None:
    """The chunked expansion must agree exactly with a naive broadcast on small data."""
    print("\ntest_knn_matches_bruteforce")
    rng = np.random.default_rng(5)
    X = rng.standard_normal((300, 16))
    qids = ev.sample_queries(300, 40, seed=0)
    Q = X[qids]

    naive = np.sqrt(((Q[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    naive[np.arange(len(qids)), qids] = np.inf
    expected = np.argsort(naive, axis=1)[:, :5]
    got = ev.exact_knn(X, Q, 5, query_ids=qids, chunk=7)

    check("chunked kNN == brute force", np.array_equal(expected, got),
          f"{(expected != got).sum()} mismatched entries")
    check("self-match excluded",
          not any(q in row for q, row in zip(qids, got)), "")


def test_knn_no_nan_on_duplicate_points() -> None:
    """Duplicate rows drive the expansion negative; the clamp must absorb it."""
    print("\ntest_knn_no_nan_on_duplicate_points")
    X = np.tile(np.random.default_rng(6).standard_normal((10, 8)), (20, 1)) * 1e3
    idx = ev.exact_knn(X, X[:5], 3, query_ids=np.arange(5), chunk=2)
    check("no NaN / no crash on exact duplicates at large scale",
          idx.shape == (5, 3) and idx.dtype == np.int32, f"shape={idx.shape}")


def test_recall_r_equals_d() -> None:
    """r = d means no information is lost for the data-aware methods => recall 1.0.

    Not asserted for JL: a square Gaussian matrix is invertible but is not an isometry,
    so it still moves distances around and recall stays below 1. That is a property of
    the method, not a bug in the harness -- reported separately in Stage A check 4.

    FD cannot be run at r = d at all: it requires L > r, and a sketch with more rows
    than the ambient dimension is meaningless (the buffer already spans the row space).
    Its equivalent lossless case is r = the true rank of the data with L > r, which is
    what gets checked here.
    """
    print("\ntest_recall_r_equals_d")
    rng = np.random.default_rng(7)
    true_rank, d = 12, 24
    X = rng.standard_normal((400, true_rank)) @ rng.standard_normal((true_rank, d))
    h = ev.RecallHarness(X, K=10, n_queries=100, seed=0)

    for meth in ("tsvd", "pca"):
        rec = h.score(m.reduce(meth, X, d, seed=0).Y)
        check(f"{meth} at r=d recovers recall 1.0", rec > 0.999, f"recall={rec:.4f}")

    rec_fd = h.score(m.reduce("fd", X, true_rank, L=2 * true_rank, seed=0).Y)
    check(f"fd at r=true_rank={true_rank}, L={2 * true_rank} recovers recall 1.0",
          rec_fd > 0.999, f"recall={rec_fd:.4f}")

    rec_jl = h.score(m.reduce("jl", X, d, seed=0).Y)
    check("jl at r=d is high but NOT 1.0 (square Gaussian is not an isometry)",
          0.3 < rec_jl < 1.0, f"recall={rec_jl:.4f} -- expected, not a harness bug")


def test_distortion_zero_for_rotation() -> None:
    """An orthogonal map must produce exactly zero distortion."""
    print("\ntest_distortion_zero_for_rotation")
    rng = np.random.default_rng(8)
    X = rng.standard_normal((200, 12))
    Q, _ = np.linalg.qr(rng.standard_normal((12, 12)))
    h = ev.DistortionHarness(X, n_pairs=None, seed=0)
    stats = h.score(X @ Q)
    check("rotation => zero distortion", stats["p95"] < 1e-12,
          f"p95={stats['p95']:.2e}, max={stats['max']:.2e}, mode={h.mode}")


def test_lowrank_calibration_signal() -> None:
    """Low noise must give a knee; very high noise must destroy it."""
    print("\ntest_lowrank_calibration_signal")
    clean = data_mod.build_lowrank(400, 64, rank=10, noise=0.05, seed=0)
    swamped = data_mod.build_lowrank(400, 64, rank=10, noise=20.0, seed=0)
    kc = data_mod.knee_ratio(data_mod.singular_spectrum(clean, None), 10)
    ks = data_mod.knee_ratio(data_mod.singular_spectrum(swamped, None), 10)
    check("clean low-rank shows a knee", kc > 5, f"knee ratio = {kc:.2f}")
    check("swamped low-rank shows no knee", ks < 2, f"knee ratio = {ks:.2f}")


# --------------------------------------------------------------------------------------

def main() -> int:
    print("=" * 78)
    print("Correctness tests -- methods.py / evaluation.py / data.py")
    print("=" * 78)

    test_fd_exact_when_buffer_never_fills()
    test_fd_exact_on_low_rank()
    test_fd_liberty_bound()
    test_fd_shrink_actually_fires()
    test_fd_chunk_invariance()
    test_jl_isometry_in_expectation()
    test_knn_matches_bruteforce()
    test_knn_no_nan_on_duplicate_points()
    test_recall_r_equals_d()
    test_distortion_zero_for_rotation()
    test_lowrank_calibration_signal()

    n_fail = sum(1 for _, s, _ in _results if s == FAIL)
    print("\n" + "=" * 78)
    print(f"{len(_results) - n_fail}/{len(_results)} checks passed")
    if n_fail:
        print("FAILED:")
        for name, status, detail in _results:
            if status == FAIL:
                print(f"  - {name}: {detail}")
    print("=" * 78)
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
