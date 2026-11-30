"""Phase 3 figures -- four, not a gallery.

Styling (palette, chrome, axis treatment) is reused from `plots.py` by import rather
than redefined, so Phase 3 figures sit in the same visual system as Phase 1/2. Nothing
in `plots.py` is modified; per this phase's anti-refactoring shield all new drawing
logic lives here.

The palette is the validated categorical instance: slots 1-4 clear the lightness band,
chroma floor, CVD separation and normal-vision floor on the light surface. Every series
carries a distinct marker as well as a hue, and each figure is accompanied by the
numeric table in report/PHASE3.md, which is what the sub-3:1-contrast slots oblige.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import plots  # noqa: E402  (read-only: palette + _style/_save helpers)

FIG_DIR = plots.FIG_DIR
SERIES, MARKERS = plots.SERIES, plots.MARKERS
SURFACE, INK, INK_2, MUTED = plots.SURFACE, plots.INK, plots.INK_2, plots.MUTED
ORDINAL_BLUE = plots.ORDINAL_BLUE
_style, _save = plots._style, plots._save

METHOD_LABEL = {"jl": "JL", "fd": "FD", "tsvd": "TruncatedSVD", "pca": "PCA"}
GAP_COLOR = "#4a3aa7"     # violet, categorical slot 7 -- reserved for derived "gap" series


# --------------------------------------------------------------------------------------
# Figure 1 -- Task 1: Dataset C corrected
# --------------------------------------------------------------------------------------

def plot_datasetC_corrected(fixed_rows: list[dict], scaled_rows: list[dict],
                            fixed_r: int,
                            name: str = "phase3_datasetC_corrected.png") -> Path:
    """Left: gap vs intrinsic rank, confounded fixed-r beside the constant-ratio runs.
    Right: the same points against the provisioning ratio r/rank -- which is what the
    fixed-r sweep was actually varying.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))

    ratios = sorted({row["ratio"] for row in scaled_rows})
    ratio_colors = {ratios[i]: ORDINAL_BLUE[3 + i * 2] for i in range(len(ratios))}

    ax = axes[0]
    fx = sorted(fixed_rows, key=lambda row: row["rank"])
    ax.plot([row["rank"] for row in fx], [row["gap"] for row in fx],
            color=SERIES["fd"], marker="s", linestyle="--", linewidth=1.6,
            markeredgecolor=SURFACE, markeredgewidth=0.8,
            label=f"Phase 2: fixed r={fixed_r} (confounded)", zorder=3)
    for ratio in ratios:
        rr = sorted([row for row in scaled_rows if row["ratio"] == ratio],
                    key=lambda row: row["rank"])
        ax.plot([row["rank"] for row in rr], [row["gap"] for row in rr],
                color=ratio_colors[ratio], marker="o", linewidth=1.8,
                markeredgecolor=SURFACE, markeredgewidth=0.8,
                label=f"Phase 3: r = {ratio:g}x rank (corrected)", zorder=4)
    ax.set_xscale("log")
    ax.set_xticks([row["rank"] for row in fx])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.invert_xaxis()
    ax.set_ylim(0, 1.0)
    _style(ax, "intrinsic rank (log, reversed -- structure strengthens right)",
           "Recall@10 gap: mean(FD,TSVD,PCA) - JL",
           "Gap vs. intrinsic rank")
    ax.legend(loc="lower left", fontsize=8)

    ax = axes[1]
    for row in fixed_rows:
        ax.plot([row["ratio_used"]], [row["gap"]], marker="s", markersize=8,
                color=SERIES["fd"], markeredgecolor=SURFACE, markeredgewidth=1.0,
                linestyle="", zorder=4)
        ax.annotate(f"rank {row['rank']}", xy=(row["ratio_used"], row["gap"]),
                    xytext=(6, -10), textcoords="offset points",
                    color=INK_2, fontsize=7.6)
    for ratio in ratios:
        rr = [row for row in scaled_rows if row["ratio"] == ratio]
        ax.plot([row["ratio_used"] for row in rr], [row["gap"] for row in rr],
                marker="o", markersize=7, color=ratio_colors[ratio],
                markeredgecolor=SURFACE, markeredgewidth=1.0, linestyle="", zorder=5)
    ax.plot([], [], marker="s", color=SERIES["fd"], linestyle="",
            label=f"Phase 2 fixed r={fixed_r}")
    ax.plot([], [], marker="o", color=ORDINAL_BLUE[3], linestyle="",
            label="Phase 3 constant ratio")
    ax.set_xscale("log")
    ax.set_ylim(0, 1.0)
    # Headroom on the right so the outermost point's label is not clipped.
    all_ratios = [row["ratio_used"] for row in fixed_rows + scaled_rows]
    ax.set_xlim(min(all_ratios) * 0.6, max(all_ratios) * 2.6)
    _style(ax, "provisioning ratio  r / rank  (log)",
           "Recall@10 gap", "The same points vs. what was really varying")
    ax.legend(loc="lower left", fontsize=8)

    fig.suptitle("Dataset C corrected: holding r/rank constant removes the apparent "
                 "rank trend  (n=50,000, EXPLORATORY)",
                 fontsize=10.5, color=INK, x=0.005, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return _save(fig, name)


# --------------------------------------------------------------------------------------
# Figure 2 -- Task 2: narrow-L sensitivity
# --------------------------------------------------------------------------------------

def plot_narrow_L(rows: list[dict], r_values: list[int], n_values: list[int],
                  phase2_min_mult: float = 2.0,
                  name: str = "phase3_narrowL.png") -> Path:
    """Recall@10 as a fraction of PCA's, vs L/r, one line per n, one panel per r.

    Normalising by PCA makes the curves comparable across n (absolute recall falls with
    n simply because retrieval among more points is harder). The shaded region marks
    the range Phase 2 never sampled, which is where the sensitivity turned out to live.
    """
    fig, axes = plt.subplots(1, len(r_values), figsize=(5.4 * len(r_values), 4.2),
                             sharey=True)
    axes = [axes] if len(r_values) == 1 else list(axes)
    n_colors = {n: ORDINAL_BLUE[2 + i * 2] for i, n in enumerate(sorted(n_values))}

    for ax, r in zip(axes, r_values):
        lo = min(row["mult"] for row in rows if row["r"] == r)
        ax.axvspan(lo, phase2_min_mult, color=MUTED, alpha=0.10, linewidth=0, zorder=0)
        # Parked in the empty mid-band between the FD curves (>=0.87) and the JL
        # reference (~0.5-0.62), so it never sits on top of a data line.
        ax.annotate("not sampled\nin Phase 2",
                    xy=((lo + phase2_min_mult) / 2, 0.74), ha="center",
                    color=INK_2, fontsize=7.8, zorder=2)
        for n in sorted(n_values):
            sel = sorted([row for row in rows if row["r"] == r and row["n"] == n],
                         key=lambda row: row["mult"])
            if not sel:
                continue
            ax.errorbar([row["mult"] for row in sel],
                        [row["frac_of_pca"] for row in sel],
                        yerr=[row["frac_std"] for row in sel],
                        color=n_colors[n], marker="o", linewidth=1.7, capsize=2,
                        markeredgecolor=SURFACE, markeredgewidth=0.8,
                        label=f"n = {n:,}", zorder=4)
        ax.axhline(1.0, color=SERIES["pca"], linestyle="-.", linewidth=1.3,
                   label="PCA (batch reference)", zorder=3)
        jl = [row["jl_frac_of_pca"] for row in rows if row["r"] == r]
        if jl:
            ax.axhline(float(np.mean(jl)), color=SERIES["jl"], linestyle="--",
                       linewidth=1.3, label="JL (mean across n)", zorder=3)
        ax.set_xscale("log")
        ax.set_xticks(sorted({row["mult"] for row in rows if row["r"] == r}))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        _style(ax, "sketch size ratio  L / r  (log)",
               "Recall@10 as a fraction of PCA's" if ax is axes[0] else "",
               f"r = {r}")

    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("FD sketch-size threshold sits just above L = r -- and sharpens as n "
                 "grows  (Dataset A, EXPLORATORY)",
                 fontsize=10.5, color=INK, x=0.005, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return _save(fig, name)


# --------------------------------------------------------------------------------------
# Figure 3 -- Task 3: subspace overlap
# --------------------------------------------------------------------------------------

def plot_subspace_overlap(rows_by_ds: dict, recall_gap: dict,
                          name: str = "phase3_subspace_overlap.png") -> Path:
    """Panels (a),(b): overlap vs r per dataset. Panel (c): the Phase 2 recall gap.

    Each method is scored both against PCA's basis and against the EXACT eigenbasis it
    is trying to approximate -- because sklearn's randomized solver is itself only an
    approximation, and on a flat spectrum a poor one, so "FD vs PCA < 1" alone cannot
    distinguish FD sketching error from solver error.
    """
    datasets = list(rows_by_ds.keys())
    fig, axes = plt.subplots(1, len(datasets) + 1,
                             figsize=(4.6 * (len(datasets) + 1), 4.2))

    series = [
        ("overlap_fd_vs_exact_uncentred", "FD vs exact eigenbasis", SERIES["fd"], "s", "-"),
        ("overlap_pca_vs_exact_mean", "randomized PCA vs exact", SERIES["pca"], "D", "-"),
        ("overlap_fd_pca_mean", "FD vs randomized PCA", SERIES["tsvd"], "^", "--"),
        ("overlap_jl_pca_mean", "JL vs randomized PCA", SERIES["jl"], "o", "-"),
    ]

    for ax, ds in zip(axes[:len(datasets)], datasets):
        rows = sorted(rows_by_ds[ds], key=lambda row: row["r"])
        rs = [row["r"] for row in rows]
        for key, label, color, marker, ls in series:
            ax.plot(rs, [row[key] for row in rows], color=color, marker=marker,
                    linestyle=ls, markeredgecolor=SURFACE, markeredgewidth=0.8,
                    label=label, zorder=3)
        ax.plot(rs, [row["overlap_random_null"] for row in rows], color=MUTED,
                linestyle=":", linewidth=1.4, label="random-subspace null (r/d)", zorder=2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(rs)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_ylim(-0.03, 1.05)
        _style(ax, "output dimension r",
               "subspace overlap  ||V_a^T V_b||_F^2 / r" if ax is axes[0] else "",
               {"real": "(a) Dataset A -- real embeddings",
                "gaussian": "(b) Dataset B -- Gaussian control"}.get(ds, ds))
    # Mid-left is the empty band in panel (a): the data-aware curves sit at ~1.0 and
    # JL climbs from ~0.04, so nothing occupies the middle at small r.
    axes[0].legend(loc="center left", fontsize=7.8)

    ax = axes[-1]
    for ds, color, marker in (("real", SERIES["fd"], "s"),
                              ("gaussian", SERIES["jl"], "o")):
        rows = sorted(rows_by_ds.get(ds, []), key=lambda row: row["r"])
        xs, ys = [], []
        for row in rows:
            g = recall_gap.get(f"{ds}|{row['r']}")
            if g is None or "fd" not in g or "pca" not in g:
                continue
            xs.append(row["r"])
            ys.append(g["fd"] - g["pca"])
        if xs:
            ax.plot(xs, ys, color=color, marker=marker, markeredgecolor=SURFACE,
                    markeredgewidth=0.8, label={"real": "Dataset A",
                                                "gaussian": "Dataset B"}[ds])
    ax.axhline(0, color=MUTED, linewidth=1.1)
    ax.set_xscale("log", base=2)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    _style(ax, "output dimension r", "Recall@10:  FD - PCA",
           "(c) the recall gap this explains")
    ax.legend(loc="best", fontsize=8)

    fig.suptitle("Why FD matches PCA: on real data it recovers the exact principal "
                 "subspace; on noise there is none to recover  (n=50,000)",
                 fontsize=10.5, color=INK, x=0.005, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return _save(fig, name)


# --------------------------------------------------------------------------------------
# Figure 4 -- Task 3: rogue dimensions
# --------------------------------------------------------------------------------------

def plot_rogue_dimensions(curves: dict, rows_by_ds: dict,
                          name: str = "phase3_rogue_dimensions.png") -> Path:
    """(a) Per-reference-direction variance preserved at the representative r,
    Dataset A. (b) Aggregate reference variance preserved vs r, both datasets.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))

    ax = axes[0]
    cur = curves.get("real")
    if cur:
        j = np.arange(1, len(cur["preserved_pca"]) + 1)
        for key, meth in (("preserved_pca", "pca"), ("preserved_fd", "fd"),
                          ("preserved_jl", "jl")):
            ax.plot(j, cur[key], color=SERIES[meth], marker=MARKERS[meth],
                    markersize=3.4, linewidth=1.5, markeredgecolor="none",
                    label=METHOD_LABEL[meth], zorder=3)
        ax.axvline(cur["r"], color=MUTED, linestyle="--", linewidth=1.1)
        ax.annotate(f"r = {cur['r']}", xy=(cur["r"], 0.22), xytext=(-5, 0),
                    textcoords="offset points", ha="right",
                    color=INK_2, fontsize=8)
        ax.set_ylim(-0.03, 1.05)
        _style(ax, "reference direction j  (PCA eigenvector rank on the original data)",
               "variance preserved along direction j",
               f"(a) Dataset A, r = {cur['r']}: does the method keep PCA's directions?")
        # Mid-left band is empty (data-aware ~1.0, JL ~0.05), so the legend goes there
        # rather than on top of the curves it describes.
        ax.legend(loc="center left", fontsize=8)

    ax = axes[1]
    # Method is carried by colour, dataset by linestyle. Legending all six
    # combinations needs a box big enough to sit on the data, so only the three
    # methods are legended and the linestyle convention goes in a one-line note.
    for ds, ls in (("real", "-"), ("gaussian", "--")):
        rows = sorted(rows_by_ds.get(ds, []), key=lambda row: row["r"])
        if not rows:
            continue
        rs = [row["r"] for row in rows]
        for key, meth in (("ref_var_preserved_pca_mean", "pca"),
                          ("ref_var_preserved_fd", "fd"),
                          ("ref_var_preserved_jl_mean", "jl")):
            ax.plot(rs, [row[key] for row in rows], color=SERIES[meth],
                    marker=MARKERS[meth], linestyle=ls, markeredgecolor=SURFACE,
                    markeredgewidth=0.7, zorder=3,
                    label=METHOD_LABEL[meth] if ds == "real" else None)
    ax.set_xscale("log", base=2)
    rs_all = sorted({row["r"] for rows in rows_by_ds.values() for row in rows})
    ax.set_xticks(rs_all)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(-0.03, 1.12)
    _style(ax, "output dimension r",
           "share of top-k reference variance preserved",
           "(b) aggregate over the top-64 reference directions")
    ax.legend(loc="upper left", fontsize=8)
    ax.annotate("solid = Dataset A (real)   |   dashed = Dataset B (Gaussian)",
                xy=(0.5, 0.005), xycoords="axes fraction", ha="center",
                color=INK_2, fontsize=7.8)

    fig.suptitle("Rogue dimensions: FD preserves the directions carrying PCA's "
                 "advantage; JL averages over them  (n=50,000)",
                 fontsize=10.5, color=INK, x=0.005, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return _save(fig, name)
