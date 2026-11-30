"""
JL pilot: is the Johnson-Lindenstrauss bound overly conservative for real text embeddings?

Question
--------
The classic JL bound k >= (4 / eps^2) * ln(n) is *data-oblivious*: it depends only on
the number of points n, never on what the points look like. Hypothesis: real sentence
embeddings have low intrinsic dimension, so the same empirical distortion eps can be
reached at a much smaller k than the bound demands -- while i.i.d. Gaussian vectors
(the worst case the theorem was built for) should sit close to the bound.

Design
------
Four data types, same n, projected with the same random Gaussian JL maps:
  1. real       -- sentence embeddings (all-MiniLM-L6-v2, 384d), or TF-IDF+SVD fallback
  2. gaussian   -- i.i.d. N(0,1) vectors, same n and same d as `real` (control)
  3. tfidf      -- sparse TF-IDF vectors over the same sentences (bonus breadth)
  4. lowrank_50 -- Gaussian confined to a rank-50 subspace (diagnostic, added after the
                   first run; see below)

For each (data type, k) we sample pairs, measure relative distance distortion, and
summarise with the 95th percentile (headline) and the max (stricter, reported too).
Each cell is repeated over several projection seeds and averaged.

Result, and why it comes out that way
-------------------------------------
The four curves land on top of each other, to within seed noise. The hypothesis, as
operationalised through pairwise-distance distortion under a random projection, is not
supported -- and there is a clean reason.

For a *single* fixed pair, ||R(x-y)||^2 / ||x-y||^2 follows a chi-squared_k / k
distribution that does not depend on the data at all. Only the *direction* of each
difference vector interacts with R, and every direction is equivalent under a rotation-
invariant Gaussian map. So a percentile taken over sampled pairs converges to a
data-independent quantity no matter what the point cloud looks like.

That leaves dependence across pairs as the only possible source of a gap: if the points
lay in a subspace so small that the ~n^2/2 difference vectors could not point in many
distinct directions, the tail over pairs would tighten. But a rank-50 subspace has ample
room for 80k near-distinct directions -- which is why data type 4 above, with an
intrinsic dimension of literally 50, still matches full-rank noise exactly. The
n-dependence in the JL bound enters as ln(n), essentially the log of the number of
pairs, and that count is fixed by n alone. Intrinsic dimension would have to fall to
roughly log(n) before it could move this statistic.

Step 5 then checks the complementary question -- whether the low intrinsic dimension
Step 4 finds in real embeddings is real but simply invisible to a data-oblivious map.
It is: under PCA the real embeddings separate from Gaussian noise decisively.

Runtime: about a minute on plain CPU, no GPU.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_20newsgroups
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------

SEED = 20260821          # fixed for reproducibility
N_SENTENCES = 400        # target number of sentences
EMBED_MODEL = "all-MiniLM-L6-v2"
FALLBACK_SVD_DIM = 384   # keep the fallback "embedding" the same width as MiniLM

# The k grid requested by the brief, plus intermediate values. A denser grid costs
# almost nothing and sharpens the k_empirical estimate (which is only ever resolved
# to the granularity of this grid).
K_GRID = [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]

N_PAIRS = 2000           # random point pairs per measurement
N_PROJ_SEEDS = 3         # repeats per (data type, k), averaged
TARGET_EPS = [0.1, 0.2, 0.3]
HEADLINE_EPS = 0.2       # the eps drawn as the dashed line on the main plot

OUT_DIR = "."


# --------------------------------------------------------------------------------------
# Step 1 -- data
# --------------------------------------------------------------------------------------

def load_sentences(n: int = N_SENTENCES, seed: int = SEED) -> list[str]:
    """Pull ~n reasonably clean English sentences out of 20 Newsgroups.

    Headers/footers/quotes are stripped so we embed prose rather than mail plumbing.
    We split documents into sentences and keep ones of moderate length, which gives a
    more homogeneous corpus than whole documents.
    """
    news = fetch_20newsgroups(
        subset="train",
        remove=("headers", "footers", "quotes"),
        random_state=seed,
    )
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(news.data))

    sentences: list[str] = []
    for idx in order:
        doc = news.data[idx].replace("\n", " ")
        for raw in doc.split(". "):
            s = " ".join(raw.split()).strip(" .")
            # moderate length, mostly alphabetic -> skips code, signatures, ascii art
            if not (40 <= len(s) <= 300):
                continue
            if sum(c.isalpha() or c.isspace() for c in s) / len(s) < 0.9:
                continue
            if len(s.split()) < 8:
                continue
            sentences.append(s + ".")
            break  # at most one sentence per document -> more topical diversity
        if len(sentences) >= n:
            break

    if len(sentences) < n:
        raise RuntimeError(f"only found {len(sentences)} usable sentences, wanted {n}")
    return sentences[:n]


def build_real_embeddings(sentences: list[str]) -> tuple[np.ndarray, str, bool]:
    """Real sentence embeddings, with a TF-IDF+SVD fallback if the model is unavailable.

    Returns (X, human_readable_label, used_fallback).
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("  sentence-transformers not importable -> using TF-IDF+SVD fallback")
        return _fallback_embeddings(sentences)

    try:
        model = SentenceTransformer(EMBED_MODEL, device="cpu")
        X = model.encode(
            sentences,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        ).astype(np.float64)
        return X, f"real embeddings ({EMBED_MODEL}, {X.shape[1]}d)", False
    except Exception as exc:  # model download blocked, offline, etc.
        print(f"  sentence-transformers failed ({type(exc).__name__}: {exc})")
        print("  -> using TF-IDF+SVD fallback")
        return _fallback_embeddings(sentences)


def _fallback_embeddings(sentences: list[str]) -> tuple[np.ndarray, str, bool]:
    """Substitute 'embedding': TF-IDF reduced by truncated SVD (i.e. LSA)."""
    tfidf = TfidfVectorizer(stop_words="english", min_df=2).fit_transform(sentences)
    dim = min(FALLBACK_SVD_DIM, min(tfidf.shape) - 1)
    X = TruncatedSVD(n_components=dim, random_state=SEED).fit_transform(tfidf)
    return X.astype(np.float64), f"TF-IDF+SVD fallback ({dim}d)", True


def build_gaussian_control(n: int, d: int, seed: int = SEED) -> np.ndarray:
    """Control group: independent N(0,1) vectors, matched to the real data's n and d."""
    return np.random.default_rng(seed + 1).standard_normal((n, d))


def build_lowrank_control(n: int, d: int, rank: int = 50, seed: int = SEED) -> np.ndarray:
    """Diagnostic control: Gaussian data forced to live in a `rank`-dimensional subspace.

    This is the cleanest possible test of the hypothesis. If low intrinsic dimension is
    what lets a dataset tolerate small k, then data with an intrinsic dimension of
    *exactly* 50 inside a 384-d ambient space should be dramatically easier to project
    than full-rank Gaussian noise. It is a much stronger version of whatever structure
    real embeddings have, so it upper-bounds the effect we are looking for.
    """
    rng = np.random.default_rng(seed + 2)
    return rng.standard_normal((n, rank)) @ rng.standard_normal((rank, d))


def build_tfidf(sentences: list[str]) -> np.ndarray:
    """Bonus data type: sparse TF-IDF vectors (L2-normalised by sklearn's default).

    Densified deliberately -- at n=400 the matrix is small, and it keeps the projection
    and distance code identical across all three data types.
    """
    return (
        TfidfVectorizer(stop_words="english", min_df=2)
        .fit_transform(sentences)
        .toarray()
        .astype(np.float64)
    )


# --------------------------------------------------------------------------------------
# Step 2 -- JL projection and empirical distortion
# --------------------------------------------------------------------------------------

def jl_projection_matrix(d: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Standard dense Gaussian JL map: entries N(0,1), scaled by 1/sqrt(k).

    This scaling makes E[||Rx||^2] = ||x||^2, so distances are preserved in expectation.
    """
    return rng.standard_normal((d, k)) / np.sqrt(k)


def sample_pairs(n: int, n_pairs: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sample n_pairs distinct random index pairs (i != j)."""
    i = rng.integers(0, n, size=n_pairs)
    j = rng.integers(0, n, size=n_pairs)
    clash = i == j
    while clash.any():
        j[clash] = rng.integers(0, n, size=int(clash.sum()))
        clash = i == j
    return i, j


def drop_degenerate_pairs(
    X: np.ndarray, i: np.ndarray, j: np.ndarray, tol: float = 1e-12
) -> tuple[np.ndarray, np.ndarray]:
    """Remove pairs whose original distance is ~0, which would make relative distortion
    undefined.

    This matters for TF-IDF: with min_df/stop-word filtering, some short sentences keep
    no surviving terms and become identical all-zero rows.
    """
    keep = pair_distances(X, i, j) > tol
    return i[keep], j[keep]


def pair_distances(X: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    return np.linalg.norm(X[i] - X[j], axis=1)


def relative_distortions(
    X: np.ndarray, k: int, i: np.ndarray, j: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Project X to k dims and return |d_proj - d_orig| / d_orig for the given pairs."""
    R = jl_projection_matrix(X.shape[1], k, rng)
    d_orig = pair_distances(X, i, j)
    d_proj = pair_distances(X @ R, i, j)
    return np.abs(d_proj - d_orig) / d_orig


@dataclass
class SweepCell:
    """Averaged distortion statistics for one (data type, k) combination."""
    p95: float
    max: float
    mean: float
    p95_per_seed: list[float] = field(default_factory=list)


def sweep_data_type(
    X: np.ndarray,
    k_grid: list[int],
    n_pairs: int = N_PAIRS,
    n_seeds: int = N_PROJ_SEEDS,
    seed: int = SEED,
) -> dict[int, SweepCell]:
    """For one data type: measure distortion across the whole k grid, averaged over seeds.

    The *same* pair sample is reused across k and across seeds so that differences
    between cells come from the projection, not from re-sampling pairs.
    """
    pair_rng = np.random.default_rng(seed + 99)
    i, j = sample_pairs(X.shape[0], n_pairs, pair_rng)
    i, j = drop_degenerate_pairs(X, i, j)

    out: dict[int, SweepCell] = {}
    for k in k_grid:
        if k >= X.shape[1]:
            continue  # projecting up isn't a compression question
        p95s, maxs, means = [], [], []
        for s in range(n_seeds):
            rng = np.random.default_rng(seed + 1000 * s + k)
            dist = relative_distortions(X, k, i, j, rng)
            p95s.append(float(np.percentile(dist, 95)))
            maxs.append(float(dist.max()))
            means.append(float(dist.mean()))
        out[k] = SweepCell(
            p95=float(np.mean(p95s)),
            max=float(np.mean(maxs)),
            mean=float(np.mean(means)),
            p95_per_seed=p95s,
        )
    return out


# --------------------------------------------------------------------------------------
# Step 3 -- comparison against the theoretical bound
# --------------------------------------------------------------------------------------

def k_theory(n: int, eps: float) -> float:
    """The data-oblivious JL bound, in the form given in the brief: (4 / eps^2) * ln(n)."""
    return (4.0 / eps**2) * np.log(n)


def min_k_for_eps(cells: dict[int, SweepCell], eps: float, stat: str = "p95") -> int | None:
    """Smallest k on the grid whose distortion statistic is at or below eps.

    Returns None if no tested k achieves it. Distortion is monotone in k only in
    expectation, so we take the smallest qualifying k rather than assuming a crossing.
    """
    for k in sorted(cells):
        if getattr(cells[k], stat) <= eps:
            return k
    return None


# --------------------------------------------------------------------------------------
# Step 4 (bonus) -- intrinsic dimension via participation ratio
# --------------------------------------------------------------------------------------

def effective_dimension(X: np.ndarray) -> float:
    """Participation ratio of the PCA spectrum: (sum lam)^2 / sum(lam^2).

    Equals d when the variance is spread evenly over d directions, and ~1 when a single
    direction dominates -- a soft count of "how many directions actually matter".
    """
    Xc = X - X.mean(axis=0, keepdims=True)
    # Eigenvalues of the covariance = squared singular values / (n-1).
    sv = np.linalg.svd(Xc, compute_uv=False)
    lam = sv**2 / (Xc.shape[0] - 1)
    return float(lam.sum() ** 2 / (lam**2).sum())


# --------------------------------------------------------------------------------------
# Step 5 -- follow-up diagnostic: is the structure exploitable at all?
# --------------------------------------------------------------------------------------

def compare_random_vs_pca(
    data: dict[str, np.ndarray], k_grid: list[int], seed: int = SEED
) -> dict[str, dict[int, dict[str, float]]]:
    """Contrast a data-*oblivious* random JL map with a data-*aware* PCA projection.

    Motivation: if steps 2-3 find no gap between real embeddings and Gaussian noise
    under random projection, the natural follow-up question is whether the low intrinsic
    dimension found in step 4 is real-but-unexploitable-by-random-maps, or simply not
    there. PCA answers that: it is the projection that *does* adapt to the data, so any
    genuine structural advantage must show up here.

    Note PCA truncation is one-sided -- it can only shrink distances, never stretch them
    -- so at small k it can look worse than a random map even on well-structured data.
    The informative quantity is the real-vs-Gaussian *gap* at a given k, not the
    PCA-vs-random comparison within one data type.
    """
    from scipy.spatial.distance import pdist

    out: dict[str, dict[int, dict[str, float]]] = {}
    for name, X in data.items():
        d_orig = pdist(X)
        nz = d_orig > 1e-12
        per_k: dict[int, dict[str, float]] = {}
        for k in k_grid:
            if k >= X.shape[1]:
                continue
            rng = np.random.default_rng(seed + 5)
            R = jl_projection_matrix(X.shape[1], k, rng)
            d_rand = pdist(X @ R)
            d_pca = pdist(PCA(n_components=k, random_state=seed).fit_transform(X))
            per_k[k] = {
                "random_p95": float(np.percentile(
                    np.abs(d_rand[nz] - d_orig[nz]) / d_orig[nz], 95)),
                "pca_p95": float(np.percentile(
                    np.abs(d_pca[nz] - d_orig[nz]) / d_orig[nz], 95)),
            }
        out[name] = per_k
    return out


# --------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------

COLORS = {"real": "#2c6fbb", "gaussian": "#d1495b", "tfidf": "#2a9d8f",
          "lowrank_50": "#8d5cc4"}
MARKERS = {"real": "o", "gaussian": "s", "tfidf": "^", "lowrank_50": "D"}


def plot_distortion_curves(results: dict[str, dict[int, SweepCell]], labels: dict[str, str],
                           path: str) -> None:
    """Main plot: empirical distortion (p95) vs k, one line per data type."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), sharex=True)

    for ax, stat, title in (
        (axes[0], "p95", "95th percentile distortion"),
        (axes[1], "max", "Max distortion (stricter)"),
    ):
        for name, cells in results.items():
            ks = sorted(cells)
            ys = [getattr(cells[k], stat) for k in ks]
            ax.plot(ks, ys, marker=MARKERS[name], color=COLORS[name],
                    label=labels[name], linewidth=2, markersize=6)
        ax.axhline(HEADLINE_EPS, ls="--", color="0.35", linewidth=1.4)
        ax.text(K_GRID[0], HEADLINE_EPS * 1.06, f"target $\\epsilon$ = {HEADLINE_EPS}",
                color="0.35", fontsize=9)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(K_GRID)
        ax.set_xticklabels(K_GRID)
        ax.set_xlabel("projected dimension $k$")
        ax.set_title(title)
        ax.grid(alpha=0.3, which="both")

    axes[0].set_ylabel("relative distance distortion")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("JL distortion vs. projected dimension, by data type", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  wrote {path}")


def plot_theory_vs_empirical(table: list[dict], labels: dict[str, str], path: str) -> None:
    """Bar chart: k_theory vs the k each data type actually needed, per target eps."""
    epss = sorted({row["eps"] for row in table})
    names = list(labels)
    width = 0.2
    x = np.arange(len(epss))

    fig, ax = plt.subplots(figsize=(9, 5))
    theory = [next(r["k_theory"] for r in table if r["eps"] == e) for e in epss]
    ax.bar(x - 1.5 * width, theory, width, label="JL bound $(4/\\epsilon^2)\\ln n$",
           color="0.55", edgecolor="0.3")

    for idx, name in enumerate(names):
        vals, annot = [], []
        for e in epss:
            row = next(r for r in table if r["eps"] == e)
            k = row["k_empirical"][name]
            vals.append(k if k is not None else 0)
            annot.append(str(k) if k is not None else f">{max(K_GRID)}")
        bars = ax.bar(x + (idx - 0.5) * width, vals, width,
                      label=labels[name], color=COLORS[name], edgecolor="0.3")
        for b, txt in zip(bars, annot):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 3, txt,
                    ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"$\\epsilon$ = {e}" for e in epss])
    ax.set_ylabel("required dimension $k$")
    ax.set_title("Theoretical JL bound vs. empirically sufficient $k$ (95th-pct criterion)")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  wrote {path}")


def plot_random_vs_pca(pca_cmp: dict[str, dict[int, dict[str, float]]], path: str) -> None:
    """Where the intrinsic-dimension signal actually lives: random vs PCA projection."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in ("real", "gaussian"):
        ks = sorted(pca_cmp[name])
        ax.plot(ks, [pca_cmp[name][k]["random_p95"] for k in ks],
                marker=MARKERS[name], color=COLORS[name], ls="--", alpha=0.55,
                label=f"{name} - random projection")
        ax.plot(ks, [pca_cmp[name][k]["pca_p95"] for k in ks],
                marker=MARKERS[name], color=COLORS[name], ls="-", linewidth=2.2,
                label=f"{name} - PCA projection")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(K_GRID)
    ax.set_xticklabels(K_GRID)
    ax.set_xlabel("projected dimension $k$")
    ax.set_ylabel("relative distance distortion (95th pct)")
    ax.set_title("Random projection separates nothing; PCA separates real from noise")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  wrote {path}")


# --------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------

def print_distortion_table(results: dict[str, dict[int, SweepCell]],
                           labels: dict[str, str]) -> None:
    print("\n=== Empirical distortion (95th percentile over 2000 pairs, avg of "
          f"{N_PROJ_SEEDS} projection seeds) ===")
    names = list(results)
    header = f"{'k':>5} | " + " | ".join(f"{n:>10}" for n in names)
    print(header)
    print("-" * len(header))
    for k in K_GRID:
        cells = [results[n].get(k) for n in names]
        if all(c is None for c in cells):
            continue
        row = f"{k:>5} | " + " | ".join(
            f"{c.p95:>10.4f}" if c else f"{'-':>10}" for c in cells
        )
        print(row)


def print_summary_table(table: list[dict], labels: dict[str, str], n: int) -> None:
    print("\n=== k_theory vs k_empirical ===")
    names = list(labels)
    header = (f"{'eps':>5} | {'k_theory':>9} | "
              + " | ".join(f"{n_:>10}" for n_ in names)
              + " | " + " | ".join(f"{'x'+n_[:6]:>9}" for n_ in names))
    print(header)
    print("-" * len(header))
    for row in table:
        ks = [row["k_empirical"][n_] for n_ in names]
        cells = " | ".join(f"{k:>10}" if k else f"{'>'+str(max(K_GRID)):>10}" for k in ks)
        ratios = " | ".join(
            f"{row['k_theory']/k:>8.1f}x" if k else f"{'-':>9}" for k in ks
        )
        print(f"{row['eps']:>5.1f} | {row['k_theory']:>9.1f} | {cells} | {ratios}")
    print(f"\n(n = {n} points; 'x...' columns = k_theory / k_empirical, i.e. how many "
          "times\n smaller the empirically sufficient k is than the bound.)")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    print("=" * 78)
    print("JL pilot: data-oblivious bound vs. empirical compressibility of text embeddings")
    print("=" * 78)

    # -- Step 1 -----------------------------------------------------------------------
    print("\n[1/5] Building data ...")
    sentences = load_sentences()
    print(f"  {len(sentences)} sentences from 20 Newsgroups")
    print(f"  example: {sentences[0][:100]!r}")

    X_real, real_label, used_fallback = build_real_embeddings(sentences)
    n, d = X_real.shape
    print(f"  real:     {X_real.shape}  ({real_label})")

    X_gauss = build_gaussian_control(n, d)
    print(f"  gaussian: {X_gauss.shape}  (i.i.d. N(0,1) control)")

    X_tfidf = build_tfidf(sentences)
    print(f"  tfidf:    {X_tfidf.shape}  (sparse TF-IDF, "
          f"{100 * (X_tfidf != 0).mean():.2f}% nonzero)")

    X_low = build_lowrank_control(n, d, rank=50)
    print(f"  lowrank:  {X_low.shape}  (Gaussian confined to a rank-50 subspace)")

    data = {"real": X_real, "gaussian": X_gauss, "tfidf": X_tfidf, "lowrank_50": X_low}
    labels = {
        "real": real_label,
        "gaussian": f"Gaussian control ({d}d)",
        "tfidf": f"TF-IDF sparse ({X_tfidf.shape[1]}d)",
        "lowrank_50": "Gaussian, rank-50 subspace",
    }

    # -- Step 2 -----------------------------------------------------------------------
    print(f"\n[2/5] Sweeping k = {K_GRID} x {N_PROJ_SEEDS} seeds x {N_PAIRS} pairs ...")
    results = {name: sweep_data_type(X, K_GRID) for name, X in data.items()}
    print_distortion_table(results, labels)

    # -- Step 3 -----------------------------------------------------------------------
    print("\n[3/5] Comparing against the theoretical bound ...")
    table = []
    for eps in TARGET_EPS:
        table.append({
            "eps": eps,
            "k_theory": k_theory(n, eps),
            "k_empirical": {name: min_k_for_eps(cells, eps, "p95")
                            for name, cells in results.items()},
            "k_empirical_max": {name: min_k_for_eps(cells, eps, "max")
                                for name, cells in results.items()},
        })
    print_summary_table(table, labels, n)

    # -- Step 4 -----------------------------------------------------------------------
    print("\n[4/5] Intrinsic dimension (participation ratio of the PCA spectrum) ...")
    eff = {name: effective_dimension(X) for name, X in data.items()}
    for name, X in data.items():
        print(f"  {name:>9}: eff_dim = {eff[name]:7.1f}  of nominal d = {X.shape[1]:>5}"
              f"   ({100 * eff[name] / X.shape[1]:5.1f}% of nominal)")

    # -- Step 5 -----------------------------------------------------------------------
    print("\n[5/5] Random (data-oblivious) vs. PCA (data-aware) projection ...")
    pca_cmp = compare_random_vs_pca({"real": X_real, "gaussian": X_gauss}, K_GRID)
    print(f"{'k':>5} | {'RANDOM proj p95':>25} | {'PCA proj p95':>25}")
    print(f"{'':>5} | {'real':>12} {'gaussian':>12} | {'real':>12} {'gaussian':>12}")
    print("-" * 63)
    for k in K_GRID:
        if k not in pca_cmp["real"]:
            continue
        r, g = pca_cmp["real"][k], pca_cmp["gaussian"][k]
        print(f"{k:>5} | {r['random_p95']:>12.4f} {g['random_p95']:>12.4f} | "
              f"{r['pca_p95']:>12.4f} {g['pca_p95']:>12.4f}")

    # -- plots ------------------------------------------------------------------------
    print("\nPlots:")
    plot_distortion_curves(results, labels, f"{OUT_DIR}/jl_distortion_vs_k.png")
    plot_theory_vs_empirical(table, labels, f"{OUT_DIR}/jl_theory_vs_empirical.png")
    plot_random_vs_pca(pca_cmp, f"{OUT_DIR}/jl_random_vs_pca.png")

    # -- machine-readable dump --------------------------------------------------------
    dump = {
        "seed": SEED,
        "n": n,
        "used_fallback_embeddings": used_fallback,
        "labels": labels,
        "effective_dimension": eff,
        "distortion": {
            name: {str(k): {"p95": c.p95, "max": c.max, "mean": c.mean,
                            "p95_per_seed": c.p95_per_seed}
                   for k, c in cells.items()}
            for name, cells in results.items()
        },
        "summary": table,
        "random_vs_pca": pca_cmp,
    }
    with open(f"{OUT_DIR}/jl_pilot_results.json", "w") as fh:
        json.dump(dump, fh, indent=2)
    print(f"  wrote {OUT_DIR}/jl_pilot_results.json")

    print(f"\nDone in {time.time() - t0:.1f}s")
    if used_fallback:
        print("NOTE: real sentence embeddings were unavailable; the 'real' row is the "
              "TF-IDF+SVD substitute.", file=sys.stderr)


if __name__ == "__main__":
    main()
