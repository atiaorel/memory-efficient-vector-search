"""Figures for Phase 1.

Palette and chrome follow the project's data-viz reference instance (validated with
`validate_palette.js`: categorical slots 1-4 clear the lightness band, chroma floor,
CVD separation and normal-vision floor on the light surface). Two slots sit below 3:1
contrast against the surface, which obligates the relief rule -- so every figure here
is accompanied by the full numeric table in report/, and every series additionally
carries a distinct marker so identity never rests on hue alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

# Categorical slots, in fixed order. Never cycled, never reassigned by rank.
SERIES = {
    "jl":   "#2a78d6",   # slot 1 blue
    "fd":   "#eb6834",   # slot 2 orange
    "tsvd": "#1baf7a",   # slot 3 aqua
    "pca":  "#eda100",   # slot 4 yellow
}
MARKERS = {"jl": "o", "fd": "s", "tsvd": "^", "pca": "D"}

DATASET_COLORS = {"real": "#2a78d6", "gaussian": "#eb6834", "lowrank": "#1baf7a"}
DATASET_MARKERS = {"real": "o", "gaussian": "s", "lowrank": "^"}

# Ordinal blue ramp: on the light surface, start no lighter than step 250.
ORDINAL_BLUE = ["#86b6ef", "#6da7ec", "#5598e7", "#2a78d6",
                "#1c5cab", "#184f95", "#104281", "#0d366b"]

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "lines.linewidth": 1.5,
    "lines.markersize": 5.5,
    "figure.dpi": 150,
})


def _style(ax, xlabel: str, ylabel: str, title: str = "") -> None:
    ax.grid(True, which="major", axis="both", alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", pad=8)


def _save(fig, name: str) -> Path:
    path = FIG_DIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  [figure] {path}")
    return path


# --------------------------------------------------------------------------------------

def plot_lowrank_spectrum(calib: dict, name: str = "stageA_datasetC_spectrum.png") -> Path:
    """Dataset C calibration: singular spectra across noise scales, knee at `rank`.

    Noise is an ordered magnitude, so the lines take an ordinal single-hue ramp rather
    than categorical hues -- the ordering is the message.
    """
    rank = calib["rank"]
    rows = calib["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))

    ax = axes[0]
    for i, row in enumerate(rows):
        sv = row["top_singular_values"]
        color = ORDINAL_BLUE[min(i, len(ORDINAL_BLUE) - 1)]
        chosen = row["noise"] == calib["chosen_noise"]
        ax.plot(range(1, len(sv) + 1), sv, color=color,
                linewidth=2.2 if chosen else 1.2,
                marker="o" if chosen else None, markersize=3,
                label=f"sigma={row['noise']:g}" + ("  (chosen)" if chosen else ""))
    ax.axvline(rank, color=MUTED, linestyle="--", linewidth=1.0)
    ax.annotate(f"configured rank = {rank}", xy=(rank, ax.get_ylim()[1] * 0.92),
                xytext=(4, 0), textcoords="offset points",
                color=INK_2, fontsize=8.5, va="top")
    ax.set_yscale("log")
    _style(ax, "singular value index", "singular value (log)",
           "Dataset C spectrum vs. noise scale")
    ax.legend(ncol=2, loc="lower left")

    ax = axes[1]
    noises = [r["noise"] for r in rows]
    knees = [min(r["knee_ratio"], 1e4) for r in rows]
    colors = ["#2a78d6" if r["noise"] == calib["chosen_noise"] else "#b7d3f6"
              for r in rows]
    bars = ax.bar([str(v) for v in noises], knees, color=colors, width=0.62,
                  edgecolor=SURFACE, linewidth=1.0)
    ax.axhline(calib["min_knee_ratio"], color=MUTED, linestyle="--", linewidth=1.0)
    ax.annotate(f"acceptance threshold = {calib['min_knee_ratio']:g}",
                xy=(0, calib["min_knee_ratio"]), xytext=(2, 4),
                textcoords="offset points", color=INK_2, fontsize=8.5)
    for bar, v in zip(bars, knees):
        ax.annotate(f"{v:.1f}", xy=(bar.get_x() + bar.get_width() / 2, v),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", color=INK_2, fontsize=8)
    ax.set_yscale("log")
    _style(ax, "noise scale sigma", f"knee ratio  s[{rank}] / s[{rank + 1}]",
           "Sharpness of the knee")

    fig.suptitle("Dataset C calibration -- the knee has to be real before the "
                 "dataset is usable", fontsize=11, color=INK, x=0.005, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, name)


def plot_metric_vs_r(records: list[dict], metric: str, ylabel: str, title: str,
                     name: str, datasets=("real", "gaussian", "lowrank"),
                     methods=("jl", "fd", "tsvd", "pca"),
                     logy: bool = False, max_r: int | None = None) -> Path:
    """One panel per dataset, one line per method, metric vs r.

    For FD (which has an extra L parameter) the best L at each r is plotted, and the
    legend says so -- picking silently would hide the parameter.
    """
    import numpy as np

    # At r = d the data-aware methods reconstruct exactly (distortion ~1e-15), which on
    # a log axis buries every value that matters. `max_r` keeps the plot on the actual
    # compression regime; the r = d values are reported in the text instead.
    keep = [rec for rec in records if max_r is None or rec["r"] <= max_r]

    fig, axes = plt.subplots(1, len(datasets), figsize=(4.0 * len(datasets), 3.7),
                             sharey=True)
    axes = np.atleast_1d(axes)
    better_is_low = metric.startswith("distortion")

    for ax, ds in zip(axes, datasets):
        for meth in methods:
            rs, vals = [], []
            for r in sorted({rec["r"] for rec in keep
                             if rec["dataset"] == ds and rec["method"] == meth}):
                cell = [rec[metric] for rec in keep
                        if rec["dataset"] == ds and rec["method"] == meth
                        and rec["r"] == r]
                if not cell:
                    continue
                rs.append(r)
                vals.append(min(cell) if better_is_low else max(cell))
            if rs:
                ax.plot(rs, vals, color=SERIES[meth], marker=MARKERS[meth],
                        label=meth, markeredgecolor=SURFACE, markeredgewidth=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted({rec["r"] for rec in keep}))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        if logy:
            ax.set_yscale("log")
        _style(ax, "output dimension r", ylabel if ax is axes[0] else "",
               {"real": "Dataset A -- real embeddings",
                "gaussian": "Dataset B -- Gaussian control",
                "lowrank": "Dataset C -- low-rank"}[ds])

    axes[0].legend(loc="best", title="method", title_fontsize=8.5)
    fig.suptitle(title, fontsize=11, color=INK, x=0.005, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, name)


def plot_fd_vs_L(records: list[dict], r: int, dataset: str = "real",
                 name: str = "stageA_fd_vs_L.png") -> Path:
    """FD's distortion and recall as the sketch size L grows, against JL / PCA lines."""
    import numpy as np

    fd = sorted([rec for rec in records
                 if rec["method"] == "fd" and rec["dataset"] == dataset
                 and rec["r"] == r], key=lambda rec: rec["L"])
    if not fd:
        raise ValueError(f"no FD records for dataset={dataset} r={r}")

    Ls = sorted({rec["L"] for rec in fd})
    ref = {meth: [rec for rec in records if rec["method"] == meth
                  and rec["dataset"] == dataset and rec["r"] == r]
           for meth in ("jl", "tsvd", "pca")}

    n = fd[0]["n"]
    # A configuration only tests FD if the 2L buffer actually filled and shrank.
    degenerate = {L: all(rec["extra_sketch_rows"] >= n for rec in fd if rec["L"] == L)
                  for L in Ls}
    svd = {L: max(rec["svd_calls"] for rec in fd if rec["L"] == L) for L in Ls}

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    for ax, metric, ylab, best in (
            (axes[0], "distortion_p95", "distance distortion (p95)", min),
            (axes[1], "recall_at_k", f"Recall@{fd[0]['K']}", max)):
        vals = [best([rec[metric] for rec in fd if rec["L"] == L]) for L in Ls]
        ax.plot(Ls, vals, color=SERIES["fd"], linewidth=1.5, label="fd", zorder=3)
        for L, v in zip(Ls, vals):
            # Hollow marker = degenerate (sketch never shrank, FD == TruncatedSVD).
            ax.plot([L], [v], marker=MARKERS["fd"], markersize=6.5,
                    color=SURFACE if degenerate[L] else SERIES["fd"],
                    markeredgecolor=SERIES["fd"], markeredgewidth=1.6, zorder=4)
        for meth, style in (("jl", "--"), ("tsvd", ":"), ("pca", "-.")):
            if ref[meth]:
                v = best([rec[metric] for rec in ref[meth]])
                ax.axhline(v, color=SERIES[meth], linestyle=style, linewidth=1.4,
                           label=f"{meth} (r={r})", zorder=2)
        lo, hi = ax.get_ylim()
        for L, v in zip(Ls, vals):
            tag = f"L={L}\n{svd[L]} SVDs" + ("\n(degenerate)" if degenerate[L] else "")
            ax.annotate(tag, xy=(L, v), xytext=(0, -13), textcoords="offset points",
                        ha="center", va="top", color=INK_2, fontsize=7.8)
        ax.set_ylim(lo - 0.28 * (hi - lo), hi)
        _style(ax, "sketch size L", ylab)
        ax.legend(loc="best")

    fig.suptitle(f"Frequent Directions vs. sketch size L  ({dataset}, r={r}, n={n}) "
                 f"-- hollow marker = sketch never shrank, so FD reduces to TSVD",
                 fontsize=10.5, color=INK, x=0.005, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _save(fig, name)



# ========================================================================================
# Phase 2 figures
#
# Every function below takes ALREADY-AGGREGATED rows (mean/std/ci95 per group, with
# degenerate FD cells excluded per the locked definition) from
# `phase2_analysis.aggregate` -- these functions only draw, they do not decide what
# counts as a headline number. Error bars are std by default (matching the
# "0.661 +/- 0.012" convention); ci95 is available on every row for anyone who wants it.
# ========================================================================================

METHOD_ORDER = ("jl", "fd", "tsvd", "pca")
METHOD_LABEL = {"jl": "JL", "fd": "FD (primary L)", "tsvd": "TruncatedSVD", "pca": "PCA"}
DATASET_TITLE = {"real": "Dataset A -- real embeddings",
                 "gaussian": "Dataset B -- Gaussian control",
                 "lowrank": "Dataset C -- low-rank (rank 50)"}


def _find(rows: list[dict], **filters):
    """First row matching every filter key, or None."""
    for row in rows:
        if all(row.get(k) == v for k, v in filters.items()):
            return row
    return None


def _select(rows: list[dict], **filters) -> list[dict]:
    return [row for row in rows if all(row.get(k) == v for k, v in filters.items())]


def plot_recall_vs_r_primary(base_rows: list[dict], r_grid: list[int],
                             datasets=("real", "gaussian", "lowrank"), K: int = 10,
                             name: str = "phase2_recall_vs_r.png") -> Path:
    """PRIMARY figure. Recall@K vs r, one line per method (FD at its locked primary L),
    one panel per dataset, mean +/- std over seeds.
    """
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.3 * len(datasets), 3.9),
                             sharey=True)
    axes = [axes] if len(datasets) == 1 else list(axes)

    for ax, ds in zip(axes, datasets):
        for meth in METHOD_ORDER:
            rs, means, stds = [], [], []
            for r in r_grid:
                row = _find(base_rows, method=meth, dataset=ds, r=r)
                if row is None or f"recall_at_{K}_mean" not in row:
                    continue
                rs.append(r)
                means.append(row[f"recall_at_{K}_mean"])
                stds.append(row.get(f"recall_at_{K}_std", 0.0))
            if not rs:
                continue
            means, stds = np.array(means), np.array(stds)
            ax.plot(rs, means, color=SERIES[meth], marker=MARKERS[meth],
                    label=METHOD_LABEL[meth], markeredgecolor=SURFACE,
                    markeredgewidth=0.8, zorder=3)
            ax.fill_between(rs, means - stds, means + stds, color=SERIES[meth],
                            alpha=0.15, linewidth=0, zorder=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(r_grid)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_ylim(-0.02, 1.02)
        _style(ax, "output dimension r", f"Recall@{K}" if ax is axes[0] else "",
              DATASET_TITLE.get(ds, ds))

    axes[0].legend(loc="lower right", title="method", title_fontsize=8.5)
    fig.suptitle(f"Recall@{K} vs. output dimension -- primary result "
                f"(n=50,000; shaded band = +/-1 std over seeds)",
                fontsize=11, color=INK, x=0.005, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _save(fig, name)


def plot_distortion_recall_divergence(base_rows: list[dict], r_grid: list[int],
                                      dataset: str = "real", K: int = 10,
                                      name: str = "phase2_distortion_recall_divergence.png"
                                      ) -> Path:
    """The central Phase 1 finding, given its own figure: distortion and Recall@K can
    move in OPPOSITE directions as r grows. x = distortion (lower = better, so the axis
    is reversed to make "better" point right on both axes), y = Recall@K.
    """
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    # PCA / TSVD / FD are numerically near-identical at every r (that clustering is
    # itself informative -- three very different algorithms landing on the same
    # curve), so labelling every r on every one of them just stacks illegible text.
    # Only JL and PCA carry the divergence story this figure exists to tell; those
    # two get r-labels, the rest get the line (for visual context) without labels.
    annotate = {"jl", "pca"}
    for meth in METHOD_ORDER:
        xs, ys, rs = [], [], []
        for r in r_grid:
            row = _find(base_rows, method=meth, dataset=dataset, r=r)
            if row is None or "distortion_p95_mean" not in row:
                continue
            xs.append(row["distortion_p95_mean"])
            ys.append(row[f"recall_at_{K}_mean"])
            rs.append(r)
        if not xs:
            continue
        order = np.argsort(rs)
        xs = np.array(xs)[order]
        ys = np.array(ys)[order]
        rs = np.array(rs)[order]
        ax.plot(xs, ys, color=SERIES[meth], marker=MARKERS[meth],
               label=METHOD_LABEL[meth], markeredgecolor=SURFACE,
               markeredgewidth=0.8, zorder=3)
        if meth in annotate:
            side = 1 if meth == "jl" else -1  # push the two label sets apart
            for x, y, r in zip(xs, ys, rs):
                ax.annotate(f"r={r}", xy=(x, y), xytext=(side * 6, 4 * side if side < 0 else 4),
                           textcoords="offset points", ha="left" if side > 0 else "right",
                           color=INK_2, fontsize=7.4)

    ax.invert_xaxis()  # lower distortion = better, so "better" points right on both axes
    _style(ax, "distance distortion p95  (lower is better, axis reversed)",
          f"Recall@{K}  (higher is better)")
    # "upper left" in axes coordinates lands in the high-distortion/high-recall
    # corner, which is empty in this data (no method is ever both bad-distortion and
    # good-recall at once) -- unlike "lower left", which sits right on top of the
    # r=16 cluster every method starts from.
    ax.legend(loc="upper left", title="method", title_fontsize=8.5)
    fig.suptitle(f"Distortion vs. Recall@{K} -- the two metrics diverge "
                f"({DATASET_TITLE.get(dataset, dataset)}, n=50,000)",
                fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.005,
             "If distortion were a valid proxy for retrieval quality, every method's "
             "points would fall on roughly one curve running bottom-left to top-right.\n"
             "They don't: JL sits at low distortion / low recall while PCA sits at "
             "higher distortion / high recall -- opposite corners, not one curve.",
             fontsize=7.6, color=INK_2)
    fig.tight_layout(rect=(0, 0.06, 1, 0.90))
    return _save(fig, name)


def plot_quality_cost_tradeoff(base_rows: list[dict], r_grid: list[int],
                               dataset: str = "real", K: int = 10,
                               name: str = "phase2_quality_cost_tradeoff.png") -> Path:
    """Quality-Cost Trade-off (deliberately not called an "efficiency frontier" --
    that name is earned by the data, not assumed): Recall@K against wall-clock time,
    and separately against peak memory, one line per method across r.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    panels = [(axes[0], "wall_time_s_mean", "wall-clock time, seconds (log)",
              "Recall@K vs. time"),
             (axes[1], "peak_total_rss_mb_mean", "peak total worker RSS, MB (log)",
              "Recall@K vs. memory")]
    for ax, metric, xlab, title in panels:
        for meth in METHOD_ORDER:
            xs, ys = [], []
            for r in r_grid:
                row = _find(base_rows, method=meth, dataset=dataset, r=r)
                if row is None or metric not in row:
                    continue
                xs.append(max(row[metric], 1e-3))
                ys.append(row[f"recall_at_{K}_mean"])
            if xs:
                ax.plot(xs, ys, color=SERIES[meth], marker=MARKERS[meth],
                       label=METHOD_LABEL[meth], markeredgecolor=SURFACE,
                       markeredgewidth=0.8)
        ax.set_xscale("log")
        _style(ax, xlab, f"Recall@{K}", title)
    axes[0].legend(loc="lower right", title="method", title_fontsize=8.5)
    fig.suptitle(f"Quality-Cost Trade-off ({DATASET_TITLE.get(dataset, dataset)}, "
                f"n=50,000, across r={r_grid})",
                fontsize=11, color=INK, x=0.005, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return _save(fig, name)


def plot_fd_sensitivity(sens_rows: list[dict], base_rows: list[dict], r_grid: list[int],
                        fd_primary_L, d: int, K: int = 10,
                        name: str = "phase2_fd_sensitivity.png") -> Path:
    """FD Recall@K vs sketch size L, one panel per r, at n=50,000 (dataset A only).
    Hollow marker = degenerate (2L >= n); filled star = the locked primary L.
    """
    n_panels = len(r_grid)
    ncols = min(3, n_panels)
    nrows = -(-n_panels // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.3 * nrows),
                             squeeze=False)
    axes_flat = axes.flatten()

    for i, r in enumerate(r_grid):
        ax = axes_flat[i]
        rows = sorted(_select(sens_rows, r=r), key=lambda row: row["L"])
        Ls = [row["L"] for row in rows]
        means = [row[f"recall_at_{K}_mean"] for row in rows]
        stds = [row.get(f"recall_at_{K}_std", 0.0) for row in rows]
        primary_L = fd_primary_L(r, d)

        if Ls:
            ax.errorbar(Ls, means, yerr=stds, color=SERIES["fd"], linewidth=1.4,
                       ecolor=SERIES["fd"], elinewidth=1.0, capsize=2, zorder=3)
            for L, mean, row in zip(Ls, means, rows):
                is_primary = (L == primary_L)
                degen = bool(row.get("n_degenerate_in_group", 0))
                ax.plot([L], [mean],
                       marker="*" if is_primary else "o",
                       markersize=11 if is_primary else 6.5,
                       color=SURFACE if degen else SERIES["fd"],
                       markeredgecolor=SERIES["fd"], markeredgewidth=1.5, zorder=4)

        for meth, style in (("jl", "--"), ("tsvd", ":"), ("pca", "-.")):
            row = _find(base_rows, method=meth, dataset="real", r=r)
            if row is not None:
                ax.axhline(row[f"recall_at_{K}_mean"], color=SERIES[meth],
                          linestyle=style, linewidth=1.2, label=meth, zorder=2)

        ax.set_ylim(-0.02, 1.02)
        _style(ax, "sketch size L", f"Recall@{K}" if i % ncols == 0 else "", f"r = {r}")

    for j in range(len(r_grid), len(axes_flat)):
        axes_flat[j].axis("off")

    handles = [plt.Line2D([0], [0], color=SERIES["fd"], marker="*", markersize=11,
                          linestyle="", label="FD, primary L"),
              plt.Line2D([0], [0], color=SERIES["fd"], marker="o", markersize=6.5,
                        linestyle="", label="FD, other L"),
              plt.Line2D([0], [0], color=SERIES["jl"], linestyle="--", label="JL"),
              plt.Line2D([0], [0], color=SERIES["tsvd"], linestyle=":", label="TSVD"),
              plt.Line2D([0], [0], color=SERIES["pca"], linestyle="-.", label="PCA")]
    fig.legend(handles=handles, loc="upper right", ncol=1,
              bbox_to_anchor=(0.995, 0.985), fontsize=8)
    fig.suptitle("FD sensitivity to sketch size L (Dataset A, n=50,000) -- "
                "star = locked primary L; error bars = +/-1 std over seeds",
                fontsize=10.5, color=INK, x=0.005, ha="left")
    fig.tight_layout(rect=(0, 0, 0.87, 0.93))
    return _save(fig, name)


def plot_lowrank_intrinsic_dim(sweep_rows: list[dict], ranks: list[int], r: int,
                               K: int = 10,
                               name: str = "phase2_lowrank_intrinsic_dim.png") -> Path:
    """Does the JL-vs-data-aware Recall@K gap widen as intrinsic dimension (rank)
    shrinks? Left panel: raw Recall@K per method vs rank. Right panel: the gap itself
    (mean of the three data-aware methods minus JL) vs rank.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1))

    ax = axes[0]
    gap_per_rank = []
    for rank in ranks:
        aware_vals = []
        jl_val = None
        for meth in METHOD_ORDER:
            row = _find(sweep_rows, method=meth, rank=rank, r=r)
            if row is None:
                continue
            v = row[f"recall_at_{K}_mean"]
            if meth == "jl":
                jl_val = v
            else:
                aware_vals.append(v)
        if jl_val is not None and aware_vals:
            gap_per_rank.append((rank, float(np.mean(aware_vals)) - jl_val))

    any_series = False
    for meth in METHOD_ORDER:
        xs, ys, es = [], [], []
        for rank in ranks:
            row = _find(sweep_rows, method=meth, rank=rank, r=r)
            if row is None:
                continue
            xs.append(rank)
            ys.append(row[f"recall_at_{K}_mean"])
            es.append(row.get(f"recall_at_{K}_std", 0.0))
        if xs:
            any_series = True
            ax.errorbar(xs, ys, yerr=es, color=SERIES[meth], marker=MARKERS[meth],
                       label=METHOD_LABEL[meth], capsize=2, markeredgecolor=SURFACE,
                       markeredgewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks(ranks)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.invert_xaxis()  # lower rank = stronger / more compressible structure, put it right
    ax.set_ylim(-0.02, 1.02)
    _style(ax, "intrinsic rank (log, reversed -- structure strengthens to the right)",
          f"Recall@{K}", "Recall@K by method")
    if any_series:
        ax.legend(loc="lower left", fontsize=8)

    ax = axes[1]
    if gap_per_rank:
        ranks_g, gaps = zip(*sorted(gap_per_rank, reverse=True))
        ax.plot(ranks_g, gaps, color="#4a3aa7", marker="D", markeredgecolor=SURFACE,
               markeredgewidth=0.8)
        ax.axhline(0, color=MUTED, linewidth=1.0)
    ax.set_xscale("log")
    ax.set_xticks(ranks)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.invert_xaxis()
    _style(ax, "intrinsic rank (log, reversed)",
          "mean(FD, TSVD, PCA) recall - JL recall",
          "Data-aware advantage over JL")

    fig.suptitle(f"Dataset C: does the JL-vs-data-aware gap widen as intrinsic "
                f"dimension shrinks?  (r={r}, n=50,000)",
                fontsize=10.5, color=INK, x=0.005, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return _save(fig, name)


def plot_memory_scaling(fd_sketch_mb: float, d: int, measured_points: list[dict],
                        name: str = "phase2_memory_scaling.png") -> Path:
    """FD's sketch is O(d*L), independent of n; the full corpus PCA/TSVD must hold is
    O(n*d), linear in n. This is the qualitative shape of that trade-off: an analytic
    line for each, with the actually-measured (n, MB) points from Phase 1 (n=400) and
    Phase 2 (n=50,000) marked on top -- illustrative of the relationship, not a new
    scaling study across many n.
    """
    ns = np.logspace(2, 7, 200)
    full_mb = ns * d * 8 / 1024**2

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.plot(ns, full_mb, color=SERIES["pca"], linewidth=2.0,
           label="full corpus resident (n x d x 8B) -- PCA / TruncatedSVD")
    ax.axhline(fd_sketch_mb, color=SERIES["fd"], linewidth=2.0,
              label=f"FD sketch (2L x d) -- constant, independent of n")

    # Stagger labels for points that share nearly the same (n, mb) -- e.g. Phase 1
    # Stage B and Phase 2 both sit at n=50,000 with a similar sketch size, and their
    # default offsets would otherwise print on top of each other.
    seen_x: list[float] = []
    for p in measured_points:
        ax.plot([p["n"]], [p["mb"]], marker=p.get("marker", "o"), markersize=9,
               color=p.get("color", INK), markeredgecolor=SURFACE, markeredgewidth=1.2,
               zorder=5)
        stack = sum(1 for x in seen_x if abs(np.log10(x) - np.log10(p["n"])) < 0.15)
        seen_x.append(p["n"])
        ax.annotate(p["label"], xy=(p["n"], p["mb"]),
                   xytext=(8, 8 + stack * 13), textcoords="offset points",
                   color=INK_2, fontsize=8)

    ax.set_xscale("log")
    ax.set_yscale("log")
    _style(ax, "corpus size n (log)", "resident memory, MB (log)",
          "Streaming working memory vs. corpus size")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Why the streaming constraint only bites at scale",
                fontsize=11, color=INK, x=0.005, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, name)


def plot_stage_b(summary: list[dict], name: str = "stageB_time_memory.png") -> Path:
    """Stage B confirmation: wall clock and working-set memory, per method.

    Two measures on different scales, so two panels -- never two y-axes on one plot.
    """
    methods = [row["method"] for row in summary]
    colors = [SERIES[meth] for meth in methods]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))

    ax = axes[0]
    times = [row["wall_time_s"] for row in summary]
    bars = ax.bar(methods, times, color=colors, width=0.6,
                  edgecolor=SURFACE, linewidth=1.5)
    for bar, v in zip(bars, times):
        ax.annotate(f"{v:.1f}s", xy=(bar.get_x() + bar.get_width() / 2, v),
                    xytext=(0, 3), textcoords="offset points", ha="center",
                    color=INK_2, fontsize=8.5)
    _style(ax, "", "wall-clock seconds", "Time to reduce")

    ax = axes[1]
    state = [row["algo_state_mb"] for row in summary]
    bars = ax.bar(methods, state, color=colors, width=0.6,
                  edgecolor=SURFACE, linewidth=1.5)
    full = summary[0]["input_bytes_mb"]
    fd_row = next((row for row in summary if row["method"] == "fd"), None)
    # Log scale first -- setting limits before the scale silently discards them.
    ax.set_yscale("log")
    ax.set_ylim(0.6, full * 12)

    ax.axhline(full, color=MUTED, linestyle="--", linewidth=1.2, zorder=2)
    ax.annotate(f"full dataset resident = {full:.0f} MB",
                xy=(-0.45, full * 1.25), ha="left", va="bottom",
                color=INK_2, fontsize=8.5)
    for bar, v in zip(bars, state):
        ax.annotate(f"{v:.1f} MB", xy=(bar.get_x() + bar.get_width() / 2, v),
                    xytext=(0, 4), textcoords="offset points", ha="center",
                    color=INK_2, fontsize=8.5)
    if fd_row is not None:
        # The bar is total working state, most of which is the streaming I/O chunk
        # buffer. The sketch itself -- the only part independent of n -- is far
        # smaller, and it is the actual bounded-memory claim.
        sketch = fd_row["extra_sketch_state_mb"]
        idx = methods.index("fd")
        ax.plot([idx - 0.31, idx + 0.31], [sketch, sketch], color=INK,
                linewidth=2.0, zorder=5, solid_capstyle="butt")
        ax.annotate(f"sketch alone {sketch:.2f} MB\n(2L x d, independent of n)",
                    xy=(idx, sketch), xytext=(0, -6), textcoords="offset points",
                    ha="center", va="top", color=INK, fontsize=7.8, zorder=6)
    _style(ax, "", "working state (MB, log)", "Memory the algorithm must hold")

    fig.suptitle("Stage B confirmation run -- streaming methods vs. batch, at n=50,000",
                 fontsize=11, color=INK, x=0.005, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, name)
