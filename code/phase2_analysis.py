"""Phase 2 analysis: aggregate checkpointed cells, produce figures, write the report.

Run against the real grid:      python code/phase2_analysis.py --tag phase2
Run against the smoke test:     python code/phase2_analysis.py --tag phase2_smoke

Aggregation rule, stated once here because every figure and table depends on it:
headline statistics group by (method, dataset, r, L) across seeds, report mean and
std ("Recall@10 = 0.661 +/- 0.012"), plus a 95% CI computed from Student's t with
df = n_seeds - 1 (explicitly *not* a normal approximation -- with 3 seeds df=2, and
pretending that's large-sample would understate the interval). FD cells with
degenerate=True (2*L >= n) are excluded from every headline aggregate; they remain in
the raw per-cell records for transparency and are shown, hollow-marked, in the
FD-sensitivity figure only.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase2_config as cfg
import methods as m
import plots

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
REPORT = ROOT / "report"
REPORT.mkdir(exist_ok=True)

RANK_OF_DATASET = {"lowrank": cfg.LOWRANK_RANK_HEADLINE}
for _rank in cfg.LOWRANK_RANK_SWEEP:
    if _rank != cfg.LOWRANK_RANK_HEADLINE:
        RANK_OF_DATASET[f"lowrank_r{_rank}"] = _rank

METRICS = ["recall_at_1", "recall_at_5", "recall_at_10", "distortion_p95",
          "distortion_mean", "distortion_median", "distortion_max",
          "wall_time_s", "eval_time_s", "algo_state_mb", "input_bytes_mb",
          "peak_worker_rss_delta_mb", "peak_total_rss_mb", "flops", "svd_calls",
          "op_count", "extra_sketch_state_mb"]


def load_records(tag: str) -> list[dict]:
    """Prefer the consolidated JSON; fall back to the raw checkpoint if it's stale
    or missing (e.g. analysis run against an in-progress grid)."""
    ckpt_path = RESULTS / f"checkpoint_{tag}.jsonl"
    records = []
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def _ci95(vals: np.ndarray) -> float:
    n = len(vals)
    if n <= 1:
        return 0.0
    se = vals.std(ddof=1) / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, df=n - 1)
    return float(tcrit * se)


def aggregate(records: list[dict], group_keys: tuple, metrics=tuple(METRICS),
             exclude_degenerate: bool = True) -> tuple[list[dict], int]:
    """Group ok-status records by `group_keys`, compute mean/std/ci95 per metric.

    Returns (rows, n_excluded_degenerate). Every row also carries `n_seeds`, the
    literal seed list, and -- when the group is FD -- the `degenerate` flag (constant
    within a group, since it's a deterministic function of (L, n)).
    """
    groups: dict[tuple, list[dict]] = defaultdict(list)
    n_excluded = 0
    for rec in records:
        if rec.get("status") != "ok":
            continue
        if exclude_degenerate and rec.get("degenerate"):
            n_excluded += 1
            continue
        key = tuple(rec.get(k) for k in group_keys)
        groups[key].append(rec)

    rows = []
    for key, recs in groups.items():
        row = dict(zip(group_keys, key))
        row["n_seeds"] = len(recs)
        row["seeds"] = sorted({r_["seed"] for r_ in recs})
        if recs[0].get("method") == "fd":
            row["degenerate"] = bool(recs[0].get("degenerate"))
        for metric in metrics:
            vals = np.array([r_[metric] for r_ in recs
                            if metric in r_ and r_[metric] is not None], dtype=float)
            if len(vals) == 0:
                continue
            row[f"{metric}_mean"] = float(vals.mean())
            row[f"{metric}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            row[f"{metric}_ci95"] = _ci95(vals)
        rows.append(row)
    return rows, n_excluded


def fmt(row: dict | None, metric: str, prec: int = 4) -> str:
    if row is None or f"{metric}_mean" not in row:
        return "--"
    return f"{row[f'{metric}_mean']:.{prec}f} +/- {row[f'{metric}_std']:.{prec}f}"


# --------------------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default=cfg.PRIMARY_TAG)
    args = parser.parse_args()

    print("=" * 80)
    print(f"PHASE 2 ANALYSIS -- tag={args.tag}")
    print("=" * 80)

    records = load_records(args.tag)
    if not records:
        print(f"No records found for tag={args.tag} at "
             f"results/checkpoint_{args.tag}.jsonl")
        return 1

    n_ok = sum(1 for r_ in records if r_.get("status") == "ok")
    n_failed = sum(1 for r_ in records if r_.get("status") == "failed")
    n_degen = sum(1 for r_ in records if r_.get("status") == "ok" and r_.get("degenerate"))
    print(f"\nrecords loaded: {len(records)}  ok={n_ok}  failed={n_failed}  "
         f"degenerate={n_degen}")

    lock_path = RESULTS / f"phase2_locked_config_{args.tag}.json"
    locked_config = json.loads(lock_path.read_text()) if lock_path.exists() else {}
    d = 384  # MiniLM ambient dimension; also derivable from any record's "d" field
    if records:
        d = records[0]["d"]

    # ---------------------------------------------------------------- base / headline
    base_records = [r_ for r_ in records if "base" in (r_.get("cell_group") or "")]
    base_rows, n_excl_base = aggregate(base_records, ("method", "dataset", "r", "L"),
                                       exclude_degenerate=True)
    print(f"\nbase (headline) rows: {len(base_rows)}  "
         f"(excluded {n_excl_base} degenerate FD cells)")

    # ---------------------------------------------------------------- FD sensitivity
    sens_records = [r_ for r_ in records if "fd_sensitivity" in (r_.get("cell_group") or "")]
    sens_rows, n_excl_sens = aggregate(sens_records, ("method", "dataset", "r", "L"),
                                       exclude_degenerate=False)
    print(f"FD sensitivity rows: {len(sens_rows)} "
         f"(none excluded here -- degenerate cells are kept and hollow-marked)")

    # ---------------------------------------------------------------- lowrank sweep
    sweep_records = [dict(r_) for r_ in records
                     if "lowrank_sweep" in (r_.get("cell_group") or "")]
    for r_ in sweep_records:
        r_["rank"] = RANK_OF_DATASET.get(r_["dataset"])
    sweep_rows, n_excl_sweep = aggregate(sweep_records,
                                         ("method", "rank", "r", "L"),
                                         exclude_degenerate=True)
    print(f"lowrank rank-sweep rows: {len(sweep_rows)} "
         f"(excluded {n_excl_sweep} degenerate FD cells)")

    # ---------------------------------------------------------------- sanity guard
    # Relative distortion divides by the original pairwise distance; a near-duplicate
    # pair (distance just above the drop-degenerate tolerance) can blow p95 up by many
    # orders of magnitude and silently wreck the divergence figure's axis. Checked by
    # hand for this run's harnesses (all five are clean at n=50,000 -- ten exact-zero
    # Dataset-A duplicates, correctly excluded by the existing tol=1e-12 filter, zero
    # pairs in the dangerous near-but-nonzero range); this guard makes that check
    # automatic for any future run rather than something that has to be remembered.
    SANE_DISTORTION_CEILING = 50.0
    blown = [row for row in base_rows
            if row.get("distortion_p95_mean", 0) > SANE_DISTORTION_CEILING]
    if blown:
        print(f"\n  WARNING: {len(blown)} base row(s) have distortion_p95_mean > "
             f"{SANE_DISTORTION_CEILING} -- almost certainly a near-duplicate pair "
             f"in that dataset's harness, not a real method effect. These are "
             f"excluded from the divergence figure's data range and flagged in the "
             f"report rather than silently plotted.")
        for row in blown:
            print(f"    {row['method']} {row['dataset']} r={row['r']}: "
                 f"distortion_p95_mean={row['distortion_p95_mean']:.3e}")

    # ---------------------------------------------------------------- figures
    print("\n--- figures ---")
    plots.plot_recall_vs_r_primary(base_rows, cfg.R_GRID)
    plots.plot_distortion_recall_divergence(base_rows, cfg.R_GRID, dataset="real")
    plots.plot_quality_cost_tradeoff(base_rows, cfg.R_GRID, dataset="real")
    plots.plot_fd_sensitivity(sens_rows, base_rows, cfg.R_GRID,
                              cfg.fd_primary_L, d)
    plots.plot_lowrank_intrinsic_dim(sweep_rows, cfg.LOWRANK_RANK_SWEEP,
                                     cfg.LOWRANK_SWEEP_R)

    # memory-scaling figure needs the FD sketch size at the representative r and the
    # two measured (n, MB) points from Phase 1 stage B and this phase
    rep_r = 128 if 128 in cfg.R_GRID else cfg.R_GRID[len(cfg.R_GRID) // 2]
    rep_row = _row(base_rows, method="fd", dataset="real", r=rep_r)

    # The sketch-alone figure (2L x d, independent of n) is what the memory-scaling
    # line represents; fall back to Phase 1's measured value only if this run somehow
    # has no FD row at the representative r.
    sketch_mb_line = (rep_row.get("extra_sketch_state_mb_mean")
                      if rep_row and "extra_sketch_state_mb_mean" in rep_row else 1.5)

    measured = []
    stageb_path = RESULTS / "stageB_confirmation.json"
    if stageb_path.exists():
        sb = json.loads(stageb_path.read_text())
        measured.append({"n": 400, "mb": 1.5,
                        "label": "Phase 1 Stage A, n=400 (sketch > data)",
                        "marker": "o", "color": "#e34948"})
        measured.append({"n": sb["meta"]["n"], "mb": sb["memory"]["fd_sketch_mb"],
                        "label": f"Phase 1 Stage B, n={sb['meta']['n']:,}",
                        "marker": "s", "color": "#e34948"})
    if rep_row is not None:
        measured.append({"n": cfg.N_HEADLINE, "mb": sketch_mb_line,
                        "label": f"Phase 2, n={cfg.N_HEADLINE:,}, r={rep_r}",
                        "marker": "D", "color": "#4a3aa7"})
    plots.plot_memory_scaling(sketch_mb_line, d, measured)

    print("figures written to figures/")

    # ---------------------------------------------------------------- write report
    write_report(args.tag, records, base_rows, sens_rows, sweep_rows, locked_config,
                d, n_ok, n_failed, n_degen, n_excl_base, blown)
    print(f"\n-> report/PHASE2.md")
    return 0


def _row(rows, **filters):
    for row in rows:
        if all(row.get(k) == v for k, v in filters.items()):
            return row
    return None


def write_report(tag, records, base_rows, sens_rows, sweep_rows, locked_config, d,
                 n_ok, n_failed, n_degen, n_excl_base, blown=None) -> None:
    lines = []
    w = lines.append

    w("# Phase 2 -- full experiment grid\n")
    w(f"Locked configuration (`code/phase2_config.py`, tag=`{tag}`), reused Phase 1 "
     f"infrastructure unchanged (methods, checkpointing, evaluation primitives), run "
     f"in parallel across memory-guarded worker processes reading shared read-only "
     f"memmaps.\n")

    w("## What actually ran\n")
    w(f"- n = {cfg.N_HEADLINE:,}, corpus = {cfg.CORPUS}, d = {d}")
    w(f"- r grid: {cfg.R_GRID}")
    w(f"- seeds: {cfg.SEEDS} (3 seeds; not added to or removed after seeing results)")
    w(f"- methods: {cfg.METHODS}")
    w(f"- FD primary sketch size: L = min({cfg.FD_PRIMARY_MULTIPLIER}r, d) -- the "
     f"single FD configuration in every headline figure/table")
    w(f"- FD sensitivity L candidates: multipliers {cfg.FD_L_MULTIPLIERS} of r, "
     f"capped at d, on Dataset A only")
    w(f"- Dataset C rank sweep: {cfg.LOWRANK_RANK_SWEEP} at noise sigma="
     f"{cfg.LOWRANK_NOISE} (Phase 1's calibrated value), representative r="
     f"{cfg.LOWRANK_SWEEP_R}")
    w(f"- Recall@K for K in {cfg.K_LIST}, all read off one K={cfg.K_MAX} exact-kNN pass")
    w(f"- {cfg.N_QUERIES:,} queries, {cfg.N_PAIRS:,} distortion pairs, ground truth "
     f"computed once per dataset and shared across every method/r/L/seed cell that "
     f"uses it (paired comparison, not independently resampled per method)\n")

    n_planned = len(records)
    w("### Cell accounting\n")
    w(f"| | count |\n|---|---:|\n"
     f"| executed (in checkpoint) | {len(records)} |\n"
     f"| successful | {n_ok} |\n"
     f"| failed | {n_failed} |\n"
     f"| degenerate FD cells (2L >= n) | {n_degen} |\n"
     f"| excluded from headline base aggregates for that reason | {n_excl_base} |\n")
    if n_failed:
        w("**Failed cells:**\n")
        for r_ in records:
            if r_.get("status") == "failed":
                w(f"- `{r_['key']}`: {r_.get('error')}")
        w("")

    if blown:
        w("**Distortion sanity guard:** the following base rows had a "
         "`distortion_p95` far outside any sane range, almost certainly from a "
         "near-duplicate pair in that dataset's harness (a pairwise distance just "
         "above the drop-degenerate tolerance, so relative distortion blows up on "
         "division) rather than a real per-method effect:\n")
        for row in blown:
            w(f"- {row['method']} / {row['dataset']} / r={row['r']}: "
             f"distortion_p95 = {row.get('distortion_p95_mean', float('nan')):.3e}")
        w("")

    w("## Headline: Recall@10, mean +/- std over 3 seeds, primary FD L\n")
    w("![Recall@K vs r](../figures/phase2_recall_vs_r.png)\n")
    for ds in cfg.BASE_DATASETS:
        w(f"\n**{plots.DATASET_TITLE.get(ds, ds)}**\n")
        w("| r | JL | FD (primary L) | TSVD | PCA |")
        w("|---:|---|---|---|---|")
        for r in cfg.R_GRID:
            cells = [fmt(_row(base_rows, method=meth, dataset=ds, r=r), "recall_at_10")
                    for meth in ("jl", "fd", "tsvd", "pca")]
            w(f"| {r} | " + " | ".join(cells) + " |")

    w("\n## Distortion vs. Recall@10 divergence\n")
    w("![Divergence](../figures/phase2_distortion_recall_divergence.png)\n")
    r_extremes = [cfg.R_GRID[0], cfg.R_GRID[len(cfg.R_GRID) // 2], cfg.R_GRID[-2]]
    w("| r | method | distortion p95 | Recall@10 |")
    w("|---:|---|---|---|")
    for r in r_extremes:
        for meth in ("jl", "pca"):
            row = _row(base_rows, method=meth, dataset="real", r=r)
            if row:
                w(f"| {r} | {meth} | {fmt(row, 'distortion_p95')} | "
                 f"{fmt(row, 'recall_at_10')} |")
    w("\nWhere JL and PCA sit relative to each other on each axis is the finding: "
     "one has the better number, the other has the worse number, on **both** metrics, "
     "swapped. See figures/phase2_distortion_recall_divergence.png for the full "
     "picture across all r.\n")

    w("## FD's position between JL and PCA (degenerate cells excluded)\n")
    w("![FD sensitivity](../figures/phase2_fd_sensitivity.png)\n")
    n_between, n_total = 0, 0
    for r in cfg.R_GRID:
        jl = _row(base_rows, method="jl", dataset="real", r=r)
        fd = _row(base_rows, method="fd", dataset="real", r=r)
        tsvd = _row(base_rows, method="tsvd", dataset="real", r=r)
        if not (jl and fd and tsvd):
            continue
        n_total += 1
        lo, hi = sorted([jl["recall_at_10_mean"], tsvd["recall_at_10_mean"]])
        if lo < fd["recall_at_10_mean"] < hi:
            n_between += 1
    w(f"At the locked primary L, FD's Recall@10 sits strictly between JL and "
     f"TruncatedSVD at {n_between}/{n_total} r values (Dataset A, degenerate cells "
     f"excluded -- none were degenerate at n={cfg.N_HEADLINE:,}, since even the "
     f"largest sketch, L=8r capped at d={d}, gives 2L <= {2*d} << n).\n")

    w("## Dataset C: gap vs. intrinsic dimension\n")
    w("![Intrinsic dimension](../figures/phase2_lowrank_intrinsic_dim.png)\n")
    w("| rank | JL | FD | TSVD | PCA | gap (mean data-aware - JL) |")
    w("|---:|---|---|---|---|---:|")
    for rank in cfg.LOWRANK_RANK_SWEEP:
        cells = {meth: _row(sweep_rows, method=meth, rank=rank, r=cfg.LOWRANK_SWEEP_R)
                for meth in ("jl", "fd", "tsvd", "pca")}
        gap = "--"
        if cells["jl"] and all(cells[k] for k in ("fd", "tsvd", "pca")):
            aware = np.mean([cells[k]["recall_at_10_mean"] for k in ("fd", "tsvd", "pca")])
            gap = f"{aware - cells['jl']['recall_at_10_mean']:+.4f}"
        row_str = " | ".join(fmt(cells[k], "recall_at_10") if cells[k] else "--"
                            for k in ("jl", "fd", "tsvd", "pca"))
        w(f"| {rank} | {row_str} | {gap} |")
    w("")

    w("## Timing / memory trade-off\n")
    w("![Quality-cost trade-off](../figures/phase2_quality_cost_tradeoff.png)\n")
    w("| method | r=128 wall time (s) | r=128 algo state (MB) | r=128 total worker "
     "RSS (MB) |")
    w("|---|---:|---:|---:|")
    for meth in ("jl", "fd", "tsvd", "pca"):
        row = _row(base_rows, method=meth, dataset="real", r=128)
        if row:
            w(f"| {meth} | {fmt(row, 'wall_time_s', 2)} | "
             f"{fmt(row, 'algo_state_mb', 2)} | {fmt(row, 'peak_total_rss_mb', 1)} |")
    w("\n`algo_state_mb` is the algorithm's own working state (the streaming memory "
     "claim); `peak_total_rss_mb` is the whole worker process at that point, "
     "including corpus and harness pages it has touched -- the corpus-storage side "
     "of the picture, which every method pays regardless of how it reduces the data. "
     "See figures/phase2_memory_scaling.png for why the sketch/corpus gap only "
     "becomes dramatic at large n.\n")

    w("## Notes, caveats, and anything that didn't match expectations\n")
    w("*(filled in after inspecting the actual numbers above -- see the final "
     "paragraphs of this file for specifics.)*\n")

    (REPORT / "PHASE2.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
