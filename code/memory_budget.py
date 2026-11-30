"""Memory-budget feasibility analysis (follow-up to Phases 1-3).

Addresses the reviewer's "fair comparison under the same memory budget /
dimensionality" point. The dimensionality half was already covered: every
comparison in Phases 2 and 3 held r fixed across methods. This file covers the
memory half.

READS ONLY. No experiments are run here. Every number is either read out of
results/results_phase2.json and results/stageB_confirmation.json, or is exact
arithmetic on the analytic memory formulas already implemented in methods.py
(which is treated as read-only, as in Phase 3).

The framing is a *feasibility boundary*, not a trade-off curve. See
report/MEMORY_BUDGET.md for why a curve would misrepresent the data.
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import numpy as np

import plots
from plots import AXIS, GRID, INK, INK_2, MARKERS, MUTED, SERIES, SURFACE

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
REPORT = ROOT / "report"

MIB = 1024.0 ** 2
BYTES = 8            # float64, the dtype every method works in (see iter_chunks)
CHUNK_AS_RUN = 4096  # methods.py default streaming chunk

REP_R = 128          # representative r, matching Phase 1 Stage B and Phase 2
DATASET = "real"     # Dataset A -- real embeddings


# ----------------------------------------------------------------------------------
# 1. Read the existing results
# ----------------------------------------------------------------------------------

def load_phase2():
    recs = json.loads((RESULTS / "results_phase2.json").read_text())["records"]
    return [r for r in recs if r["dataset"] == DATASET and r["status"] == "ok"]


def agg_by(recs, method, r, L=None):
    """Mean over seeds of the cells matching (method, r, L)."""
    g = [x for x in recs if x["method"] == method and x["r"] == r
         and (L is None or x["L"] == L)]
    if not g:
        return None
    return {
        "method": method, "r": r, "L": g[0]["L"], "n": g[0]["n"], "d": g[0]["d"],
        "seeds": len(g),
        "recall_at_10": st.mean(x["recall_at_10"] for x in g),
        "algo_state_mb": st.mean(x["algo_state_mb"] for x in g),
        "sketch_mb": g[0].get("extra_sketch_state_mb"),
        "input_bytes_mb": g[0]["input_bytes_mb"],
        "wall_time_s": st.mean(x["wall_time_s"] for x in g),
        "peak_total_rss_mb": st.mean(x["peak_total_rss_mb"] for x in g),
    }


def primary_fd(recs, r):
    """Phase 2's locked primary FD sketch size: L = min(4r, d)."""
    d = recs[0]["d"]
    return agg_by(recs, "fd", r, L=min(4 * r, d))


# ----------------------------------------------------------------------------------
# 2. Analytic memory decomposition (formulas as implemented in methods.py)
# ----------------------------------------------------------------------------------

def streaming_memory_mb(method, n, d, r, L=None, chunk=CHUNK_AS_RUN):
    """Streaming working memory: what the algorithm must hold while it processes the
    stream. Excludes the n x r output array, which every method produces identically,
    and excludes the corpus at rest.

    Returns (as_run_mb, floor_mb). The floor drops the streaming chunk buffer, which
    Phase 1 flagged as a tunable of the loop rather than of the algorithm.

    jl   : d*r  projection matrix      + chunk buffer
    fd   : 2L*d sketch + d*r basis     + chunk buffer
    pca  : n*d  full matrix resident   + d*r basis   (batch; no chunk parameter)
    tsvd : same as pca
    """
    basis = d * r * BYTES
    buf = chunk * d * BYTES
    if method == "jl":
        return (basis + buf) / MIB, basis / MIB
    if method == "fd":
        sketch = 2 * L * d * BYTES
        return (sketch + basis + buf) / MIB, (sketch + basis) / MIB
    if method in ("pca", "tsvd"):
        resident = n * d * BYTES
        return (resident + basis) / MIB, (resident + basis) / MIB
    raise ValueError(method)


def output_array_mb(n, r):
    return n * r * BYTES / MIB


# ----------------------------------------------------------------------------------
# 3. The figure
# ----------------------------------------------------------------------------------

def plot_feasibility(rows, n, d, r, name="memory_budget_feasibility.png"):
    """Memory budget on the x axis; feasibility regions and the Recall@10 actually
    attainable in each. A step/region plot, not a smooth curve -- the object being
    shown is a boundary, not a gradient.
    """
    order = ["jl", "fd", "pca"]
    label = {"jl": "JL (random projection)",
             "fd": "FD (sketch L={})".format(rows["fd"]["L"]),
             "pca": "batch PCA / TruncatedSVD"}
    thr = {m: rows[m]["floor_mb"] for m in order}

    xlo, xhi = 0.02, 4000.0
    fig, (axA, axB) = plt.subplots(
        2, 1, figsize=(8.4, 7.2), sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.25], "hspace": 0.18})

    edges = sorted(thr.values())
    for ax in (axA, axB):
        ax.set_xscale("log")
        ax.set_xlim(xlo, xhi)
        for e in edges:
            ax.axvline(e, color=AXIS, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)

    # ---- Panel A: who can run at all ----------------------------------------------
    for i, m in enumerate(order):
        y = len(order) - 1 - i
        axA.hlines(y, xlo, thr[m], color=GRID, linewidth=7, zorder=2)
        axA.hlines(y, thr[m], xhi, color=SERIES[m], linewidth=7, zorder=3,
                   capstyle="butt")
        axA.plot([thr[m]], [y], marker=MARKERS[m], markersize=8, color=SERIES[m],
                 markeredgecolor=SURFACE, markeredgewidth=1.3, zorder=5)
        axA.annotate("{:,.4g} MiB".format(thr[m]), xy=(thr[m], y), xytext=(0, 13),
                     textcoords="offset points", ha="center", fontsize=8.5,
                     color=INK, fontweight="bold")
        axA.annotate(label[m], xy=(xhi, y), xytext=(-6, 9), textcoords="offset points",
                     ha="right", fontsize=8.5, color=INK_2)

    # PCA's boundary is the only one that moves with n -- show where it goes.
    pca_500k = (500_000 * d * BYTES + d * r * BYTES) / MIB
    y_pca = len(order) - 1 - order.index("pca")
    axA.annotate("", xy=(pca_500k, y_pca - 0.34), xytext=(thr["pca"], y_pca - 0.34),
                 arrowprops=dict(arrowstyle="->", color=SERIES["pca"], linewidth=1.2,
                                 linestyle=(0, (3, 2))))
    axA.plot([pca_500k], [y_pca - 0.34], marker=MARKERS["pca"], markersize=6,
             color=SURFACE, markeredgecolor=SERIES["pca"], markeredgewidth=1.4, zorder=5)
    axA.annotate("at n=500,000: {:,.0f} MiB\n(analytic, n x d x 8B)".format(pca_500k),
                 xy=(pca_500k, y_pca - 0.34), xytext=(7, -13),
                 textcoords="offset points", fontsize=7.6, color=SERIES["pca"])
    axA.annotate("the JL and FD floors do not move with n; PCA's is n x d x 8B",
                 xy=(xhi, 1.46), xytext=(-6, 0), textcoords="offset points",
                 ha="right", va="center", fontsize=7.6, color=MUTED, style="italic")

    axA.set_ylim(-0.85, len(order) - 0.35)
    axA.set_yticks([])
    axA.grid(False)
    for side in ("top", "right", "left"):
        axA.spines[side].set_visible(False)
    axA.spines["bottom"].set_color(AXIS)
    axA.set_title("Which methods can run at all, at n = 50,000, d = 384, r = 128",
                  loc="left", pad=24)

    labels = ["nothing\nfeasible", "JL only", "JL + FD  (PCA cannot run at any r)",
              "all three"]
    bounds = [xlo] + edges + [xhi]
    for k, txt in enumerate(labels):
        mid = np.sqrt(bounds[k] * bounds[k + 1])
        axA.annotate(txt, xy=(mid, 1.005), xycoords=("data", "axes fraction"),
                     ha="center", va="bottom", fontsize=8, color=INK_2)

    # ---- Panel B: best attainable Recall@10 ---------------------------------------
    xs, ys = [xlo], [0.0]
    running_v = 0.0
    for e in edges:
        m = [k for k in order if thr[k] == e][0]
        xs.append(e)
        ys.append(running_v)
        running_v = max(running_v, rows[m]["recall_at_10"])
        xs.append(e)
        ys.append(running_v)
    xs.append(xhi)
    ys.append(running_v)

    axB.plot(xs, ys, color=INK, linewidth=2.0, zorder=4,
             label="best Recall@10 attainable within the budget")
    axB.fill_between(xs, 0, ys, color=INK, alpha=0.045, zorder=1)

    for m in order:
        axB.plot([thr[m]], [rows[m]["recall_at_10"]], marker=MARKERS[m], markersize=8,
                 color=SERIES[m], markeredgecolor=SURFACE, markeredgewidth=1.3, zorder=6)

    axB.annotate("JL  {:.4f}".format(rows["jl"]["recall_at_10"]),
                 xy=(thr["jl"], rows["jl"]["recall_at_10"]), xytext=(8, -15),
                 textcoords="offset points", fontsize=8.5, color=SERIES["jl"],
                 fontweight="bold")
    axB.annotate("FD  {:.4f}".format(rows["fd"]["recall_at_10"]),
                 xy=(thr["fd"], rows["fd"]["recall_at_10"]), xytext=(9, 7),
                 textcoords="offset points", fontsize=8.5, color=SERIES["fd"],
                 fontweight="bold")
    axB.annotate(
        "PCA  {:.4f}\n({:+.4f} vs FD, for {:.0f}x the memory)".format(
            rows["pca"]["recall_at_10"],
            rows["pca"]["recall_at_10"] - rows["fd"]["recall_at_10"],
            thr["pca"] / thr["fd"]),
        xy=(thr["pca"], rows["pca"]["recall_at_10"]), xytext=(-10, -36),
        textcoords="offset points", ha="right", fontsize=8.5,
        color=SERIES["pca"], fontweight="bold")

    axB.annotate("", xy=(thr["pca"], 0.285), xytext=(thr["fd"], 0.285),
                 arrowprops=dict(arrowstyle="<->", color=MUTED, linewidth=1.1))
    axB.annotate(
        "{:.0f}x-wide band of budgets where FD delivers\nPCA-level recall and PCA "
        "is unavailable".format(thr["pca"] / thr["fd"]),
        xy=(np.sqrt(thr["fd"] * thr["pca"]), 0.285), xytext=(0, 8),
        textcoords="offset points", ha="center", fontsize=8, color=INK_2)

    axB.set_ylim(0, 0.80)
    plots._style(axB, "streaming working-memory budget, MiB (log scale)",
                 "Recall@10 (Dataset A, r = 128)")
    axB.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _: "{:g}".format(v) if v < 1000 else "{:,.0f}".format(v)))
    axB.legend(loc="lower right", fontsize=8.5)

    # The title block is three stacked lines (suptitle / subtitle / axes title) plus the
    # two-line region labels that sit just above panel A. They need an explicit vertical
    # budget: at the previous spacing the subtitle collided with both neighbours.
    fig.suptitle("A feasibility boundary, not a trade-off curve",
                 fontsize=11.5, color=INK, x=0.005, y=0.986, ha="left", va="top")
    fig.text(0.005, 0.948,
             "PCA's footprint is dataset residency, not r: below its floor it is "
             "unavailable at every r, not available at a smaller one.",
             fontsize=8.5, color=INK_2, ha="left", va="top")
    # tight_layout reports these axes as incompatible and silently falls back to the
    # default margins, so the reserved top band never took effect and the subtitle
    # collided with both the suptitle above and panel A's title below. Set the margins
    # explicitly instead: `top` leaves room for suptitle + subtitle + the axes title
    # (which itself carries pad=24 to clear the two-line region labels).
    fig.subplots_adjust(left=0.125, right=0.90, bottom=0.10, top=0.845, hspace=0.18)
    return plots._save(fig, name)


# ----------------------------------------------------------------------------------

def main() -> int:
    recs = load_phase2()
    n, d = recs[0]["n"], recs[0]["d"]
    r_grid = sorted({x["r"] for x in recs})

    corpus_disk_mb = n * d * 4 / MIB       # cached embeddings are float32 on disk

    rows = {}
    for m in ("jl", "fd", "pca", "tsvd"):
        row = primary_fd(recs, REP_R) if m == "fd" else agg_by(recs, m, REP_R)
        as_run, floor = streaming_memory_mb(m, n, d, REP_R, L=row["L"])
        row["asrun_mb"] = as_run
        row["floor_mb"] = floor
        rows[m] = row

    print("\nn={:,}  d={}  r={}  dtype=float64  (1 MiB = 2^20 B)".format(n, d, REP_R))
    print("corpus at rest on disk (float32 .npy): {:.2f} MiB".format(corpus_disk_mb))
    print("corpus materialised as float64 (what PCA must hold): {:.2f} MiB".format(
        n * d * BYTES / MIB))
    print("n x r output array (identical for every method): {:.2f} MiB\n".format(
        output_array_mb(n, REP_R)))

    hdr = "{:6} {:>5} {:>10} {:>11} {:>9} {:>10} {:>8}".format(
        "method", "L", "floor MiB", "as-run MiB", "recorded", "recall@10", "wall s")
    print(hdr)
    print("-" * len(hdr))
    for m in ("jl", "fd", "tsvd", "pca"):
        x = rows[m]
        print("{:6} {:>5} {:10.3f} {:11.3f} {:9.3f} {:10.4f} {:8.2f}".format(
            m, str(x["L"]), x["floor_mb"], x["asrun_mb"], x["algo_state_mb"],
            x["recall_at_10"], x["wall_time_s"]))

    # cross-check the analytic figures against what the runs actually recorded
    worst = max(abs(rows[m]["asrun_mb"] - rows[m]["algo_state_mb"])
                for m in ("jl", "fd", "tsvd", "pca"))
    print("\nanalytic vs recorded algo_state_mb, worst abs. disagreement: "
          "{:.6f} MiB".format(worst))
    assert worst < 1e-6, "analytic memory model disagrees with the recorded results"

    # ---- how each method's floor moves with r ------------------------------------
    print("\nfloor (MiB) across the r grid -- does a memory/r trade-off exist?")
    print("{:>5} {:>9} {:>9} {:>6} {:>10}".format("r", "JL", "FD", "FD L", "PCA/TSVD"))
    span = {"jl": [], "fd": [], "pca": []}
    for rr in r_grid:
        fdrow = primary_fd(recs, rr)
        jl_f = streaming_memory_mb("jl", n, d, rr)[1]
        pca_f = streaming_memory_mb("pca", n, d, rr)[1]
        fd_f = streaming_memory_mb("fd", n, d, rr, L=fdrow["L"])[1] if fdrow else None
        span["jl"].append(jl_f)
        span["pca"].append(pca_f)
        if fd_f is not None:
            span["fd"].append(fd_f)
        print("{:>5} {:9.3f} {:>9} {:>6} {:10.3f}".format(
            rr, jl_f, "-" if fd_f is None else "{:.3f}".format(fd_f),
            str(fdrow["L"]) if fdrow else "-", pca_f))
    for m in ("jl", "fd", "pca"):
        lo, hi = min(span[m]), max(span[m])
        print("  {:4} floor varies {:.3f} -> {:.3f} MiB ({:.2f}x over the r grid, "
              "{:.1f}% change)".format(m, lo, hi, hi / lo, 100 * (hi - lo) / lo))

    # ---- FD's own floor, across the sketch sizes actually tested ------------------
    print("\nFD at r={}, every L that was run:".format(REP_R))
    seen = sorted({x["L"] for x in recs if x["method"] == "fd" and x["r"] == REP_R})
    for L in seen:
        row = agg_by(recs, "fd", REP_R, L=L)
        f = streaming_memory_mb("fd", n, d, REP_R, L=L)[1]
        print("  L={:>4}  floor {:6.3f} MiB  sketch {:5.3f} MiB  recall@10 "
              "{:.4f}".format(L, f, row["sketch_mb"], row["recall_at_10"]))

    fig = plot_feasibility(rows, n, d, REP_R)
    print("\nfigure -> {}".format(fig))
    assert fig.exists(), fig
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
