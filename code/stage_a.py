"""Stage A -- small-scale validation at n=400.

Five checks, each reported pass/fail with numbers:

  1. JL vs PCA distortion reproduces the pilot's numbers.
  2. Dataset C calibration -- a clear spectral knee at the configured rank.
  3. Frequent Directions is correct (Liberty's bound) and lands between JL and PCA.
  4. The Recall@K harness behaves sanely (=1.0 at r=d, decreasing as r shrinks).
  5. Checkpointing survives a hard kill and resumes without recomputing.

Nothing here tunes a parameter to make a check pass. Where a number misses the pilot's,
it is reported as a miss.

Run:  python code/stage_a.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data as data_mod          # noqa: E402
import experiment_runner as run  # noqa: E402
import methods as m              # noqa: E402
import plots                     # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
REPORT = ROOT / "report"
RESULTS.mkdir(exist_ok=True)
REPORT.mkdir(exist_ok=True)

N = 400
CORPUS = "20ng"
R_GRID = [16, 32, 64, 128, 256, 384]
SEEDS = [0, 1, 2]
K = 10
TAG = "stageA"

# What the pilot reported, for check 1. Hard-coded targets, not fitted to.
PILOT = {
    "pca_real_r128": 0.095,
    "pca_gaussian_r128": 0.180,
    "jl_real_r128": 0.125,
    "jl_gaussian_r128": 0.121,
    "eff_dim_real": 96.7,
    "eff_dim_gaussian": 195.9,
}
TOL = 0.03  # absolute tolerance on a p95 distortion, ~25% relative at these magnitudes

checks: list[dict] = []


def record(num: int, name: str, passed: bool, detail: str, numbers: dict) -> None:
    checks.append({"check": num, "name": name, "passed": bool(passed),
                   "detail": detail, "numbers": numbers})
    print(f"\n  >>> CHECK {num} [{'PASS' if passed else 'FAIL'}] {name}")
    print(f"      {detail}")


def hr(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


# --------------------------------------------------------------------------------------

def main() -> int:
    t_start = time.perf_counter()
    hr(f"STAGE A -- validation run (n={N}, corpus={CORPUS})")

    # ---------------------------------------------------------------- data + eff dim
    print("\n[1/6] Dataset A (real embeddings) ...")
    A, meta_A = data_mod.build_real_embeddings(CORPUS, N, seed=0)
    d = A.shape[1]
    print(f"  shape={A.shape}  fallback={meta_A['used_fallback']}  ({meta_A['label']})")

    B = data_mod.build_gaussian(N, d, seed=0)
    eff_real = data_mod.effective_dimension(A)
    eff_gauss = data_mod.effective_dimension(B)
    print(f"  effective dimension (participation ratio):")
    print(f"    real     = {eff_real:6.1f}   (pilot: {PILOT['eff_dim_real']})")
    print(f"    gaussian = {eff_gauss:6.1f}   (pilot: {PILOT['eff_dim_gaussian']})")

    # ---------------------------------------------------------------- CHECK 2 first:
    # Dataset C is not allowed to be used until it calibrates, so this runs before
    # the grid that consumes it.
    hr("[2/6] CHECK 2 -- Dataset C calibration")
    calib = data_mod.calibrate_lowrank(N, d, rank=data_mod.DEFAULT_LOWRANK_RANK,
                                       min_knee_ratio=5.0, seed=0)
    print(f"  rank={calib['rank']}  d={calib['d']}  "
          f"gaussian eff-dim reference = {calib['gaussian_effective_dimension']:.1f}\n")
    print(f"  {'sigma':>7} | {'knee ratio':>11} | {'s[rank]':>10} | "
          f"{'s[rank+1]':>10} | {'eff dim':>8}")
    print("  " + "-" * 60)
    for row in calib["rows"]:
        mark = " <- chosen" if row["noise"] == calib["chosen_noise"] else ""
        print(f"  {row['noise']:>7g} | {row['knee_ratio']:>11.2f} | "
              f"{row['s_at_rank']:>10.1f} | {row['s_after_rank']:>10.1f} | "
              f"{row['effective_dimension']:>8.1f}{mark}")

    (RESULTS / "stageA_calibration.json").write_text(json.dumps(calib, indent=2))
    plots.plot_lowrank_spectrum(calib)

    record(2, "Dataset C shows a clear spectral knee at the configured rank",
           calib["passed"] and calib["chosen_knee_ratio"] >= 5.0,
           f"chosen sigma={calib['chosen_noise']:g} gives knee ratio "
           f"{calib['chosen_knee_ratio']:.1f} (threshold 5.0); effective dimension "
           f"{calib['chosen_effective_dimension']:.1f} vs rank {calib['rank']} "
           f"and vs Gaussian control {calib['gaussian_effective_dimension']:.1f}",
           {"chosen_noise": calib["chosen_noise"],
            "knee_ratio": calib["chosen_knee_ratio"],
            "effective_dimension": calib["chosen_effective_dimension"],
            "rank": calib["rank"]})

    noise = calib["chosen_noise"]

    # ---------------------------------------------------------------- CHECK 3a: FD bound
    hr("[3/6] CHECK 3a -- Frequent Directions vs. Liberty's bound")
    bound_rows = []
    for r_, L_ in [(8, 16), (16, 32), (32, 64), (32, 128), (64, 128)]:
        rep = m.covariance_error_report(A, L=L_, k=r_)
        bound_rows.append(rep)
        print(f"  L={L_:>4} k={r_:>3} | err={rep['empirical_spectral_error']:>10.2f} "
              f"| loose bound={rep['bound_loose_frob']:>10.2f} "
              f"({rep['slack_vs_loose']:>5.1f}x slack) "
              f"| tight={rep['bound_tight_residual']:>9.2f} "
              f"{'OK' if rep['passes_tight'] else 'VIOLATED'} "
              f"| svd calls={rep['n_svd_calls']}")
    bound_ok = all(r_["passes_loose"] for r_ in bound_rows)

    # ---------------------------------------------------------------- grid
    hr("[4/6] Experiment grid")
    datasets = {
        "real": A,
        "gaussian": B,
        "lowrank": data_mod.build_lowrank(N, d, rank=calib["rank"],
                                          noise=noise, seed=0),
    }
    cells = run.build_cells(["jl", "fd", "tsvd", "pca"],
                            ["real", "gaussian", "lowrank"],
                            R_GRID, SEEDS, N, d, CORPUS)
    ckpt = run.Checkpoint(RESULTS / f"checkpoint_{TAG}.jsonl")
    records = run.run_grid(cells, datasets, ckpt, K=K, n_queries=1000,
                           n_pairs=None, eval_seed=0, verbose=True)
    meta = {"n": N, "d": d, "corpus": CORPUS, "lowrank_rank": calib["rank"],
            "lowrank_noise": noise, "K": K, "seeds": SEEDS, "r_grid": R_GRID,
            "effective_dimension": {"real": eff_real, "gaussian": eff_gauss}}
    run.consolidate(ckpt, RESULTS / f"results_{TAG}.json", meta)

    def pick(dataset: str, method: str, r: int, metric: str, best=min):
        vals = [rec[metric] for rec in records if rec["dataset"] == dataset
                and rec["method"] == method and rec["r"] == r]
        return best(vals) if vals else float("nan")

    def mean_of(dataset: str, method: str, r: int, metric: str):
        vals = [rec[metric] for rec in records if rec["dataset"] == dataset
                and rec["method"] == method and rec["r"] == r]
        return float(np.mean(vals)) if vals else float("nan")

    # ---------------------------------------------------------------- CHECK 1
    hr("[5/6] CHECK 1 -- reproduce the pilot's JL vs PCA distortion")
    got = {
        "pca_real_r128": mean_of("real", "pca", 128, "distortion_p95"),
        "pca_gaussian_r128": mean_of("gaussian", "pca", 128, "distortion_p95"),
        "jl_real_r128": mean_of("real", "jl", 128, "distortion_p95"),
        "jl_gaussian_r128": mean_of("gaussian", "jl", 128, "distortion_p95"),
    }
    print(f"\n  {'quantity':<22} | {'pilot':>8} | {'phase 1':>8} | {'delta':>8}")
    print("  " + "-" * 55)
    deltas = {}
    for key, target in [(k_, PILOT[k_]) for k_ in got]:
        delta = got[key] - target
        deltas[key] = delta
        print(f"  {key:<22} | {target:>8.3f} | {got[key]:>8.3f} | {delta:>+8.3f}")

    jl_gap = abs(got["jl_real_r128"] - got["jl_gaussian_r128"])
    pca_gap = got["pca_gaussian_r128"] - got["pca_real_r128"]
    print(f"\n  JL  real-vs-gaussian gap : {jl_gap:.4f}   (pilot: ~0.004 -- "
          f"the two should be on top of each other)")
    print(f"  PCA real-vs-gaussian gap : {pca_gap:+.4f}   (pilot: +0.085 -- "
          f"real should be decisively better)")

    c1 = (all(abs(deltas[k_]) <= TOL for k_ in deltas)
          and jl_gap < 0.02 and pca_gap > 0.05)
    record(1, "JL vs PCA distortion matches the pilot",
           c1,
           f"all four r=128 values within {TOL} of the pilot "
           f"(worst |delta| = {max(abs(v) for v in deltas.values()):.3f}); "
           f"JL real-vs-gaussian gap {jl_gap:.4f} (< 0.02, i.e. identical); "
           f"PCA real-vs-gaussian gap {pca_gap:+.4f} (> 0.05, i.e. real wins)",
           {"pilot": {k_: PILOT[k_] for k_ in got}, "phase1": got,
            "deltas": deltas, "jl_gap": jl_gap, "pca_gap": pca_gap,
            "effective_dimension": {"real": eff_real, "gaussian": eff_gauss}})

    # ---------------------------------------------------------------- CHECK 3b
    hr("CHECK 3b -- FD sits between JL and PCA on Dataset A")
    print("""
  Two things have to be separated here, and n=400 forces the issue.

  (a) A sketch of size L only compresses if the 2L-row buffer actually fills, i.e.
      if 2L < n. At n=400 several of the theory-guided L candidates are larger than
      the dataset itself, so FD never shrinks and is *exactly* TruncatedSVD. Those
      rows are marked DEGENERATE below: they are not evidence about FD either way.
      This is precisely the reason Stage B exists.

  (b) At small r, PCA/TSVD has *worse* distortion than JL -- truncation only ever
      shrinks distances, which the pilot already flagged. So "between JL and PCA"
      is not a meaningful ordering on distortion at small r. Recall@K does not have
      this artifact, so both metrics are reported.
""")
    print(f"  {'r':>4} | {'L':>4} | {'svd':>4} | {'rows':>5} | "
          f"{'JL':>7} | {'FD':>7} | {'TSVD':>7} || "
          f"{'JL':>7} | {'FD':>7} | {'TSVD':>7} | status")
    print(f"  {'':>4} | {'':>4} | {'':>4} | {'':>5} | "
          f"{'--- distortion p95 ---':^25} || {'--- recall@K ---':^25} |")
    print("  " + "-" * 104)

    between_hits = []
    for r_ in [16, 32, 64, 128]:
        base = {}
        for meth in ("jl", "tsvd", "pca"):
            base[meth] = {mt: mean_of("real", meth, r_, mt)
                          for mt in ("distortion_p95", "recall_at_k")}
        for L_ in sorted({rec["L"] for rec in records if rec["method"] == "fd"
                          and rec["dataset"] == "real" and rec["r"] == r_}):
            sel = [rec for rec in records if rec["method"] == "fd"
                   and rec["dataset"] == "real" and rec["r"] == r_
                   and rec["L"] == L_]
            fd_d = float(np.mean([rec["distortion_p95"] for rec in sel]))
            fd_k = float(np.mean([rec["recall_at_k"] for rec in sel]))
            rows = int(np.max([rec["extra_sketch_rows"] for rec in sel]))
            svd = int(np.max([rec["svd_calls"] for rec in sel]))
            compressed = rows < N          # the buffer really did shrink

            def strictly(v, a, b):
                lo, hi = min(a, b), max(a, b)
                return bool(lo < v < hi and abs(v - a) > 1e-6 and abs(v - b) > 1e-6)

            btw_d = strictly(fd_d, base["jl"]["distortion_p95"],
                             base["tsvd"]["distortion_p95"])
            btw_k = strictly(fd_k, base["jl"]["recall_at_k"],
                             base["tsvd"]["recall_at_k"])
            status = ("DEGENERATE (2L>=n, no shrink)" if not compressed
                      else ("BETWEEN on both" if (btw_d and btw_k)
                            else "BETWEEN on recall" if btw_k
                            else "BETWEEN on distortion" if btw_d
                            else "not between"))
            between_hits.append({
                "r": r_, "L": L_, "svd_calls": svd, "sketch_rows": rows,
                "compressed": compressed,
                "jl_distortion": base["jl"]["distortion_p95"], "fd_distortion": fd_d,
                "tsvd_distortion": base["tsvd"]["distortion_p95"],
                "pca_distortion": base["pca"]["distortion_p95"],
                "jl_recall": base["jl"]["recall_at_k"], "fd_recall": fd_k,
                "tsvd_recall": base["tsvd"]["recall_at_k"],
                "between_distortion": btw_d, "between_recall": btw_k,
                "status": status})
            print(f"  {r_:>4} | {L_:>4} | {svd:>4} | {rows:>5} | "
                  f"{base['jl']['distortion_p95']:>7.4f} | {fd_d:>7.4f} | "
                  f"{base['tsvd']['distortion_p95']:>7.4f} || "
                  f"{base['jl']['recall_at_k']:>7.4f} | {fd_k:>7.4f} | "
                  f"{base['tsvd']['recall_at_k']:>7.4f} | {status}")

    real_cfgs = [h for h in between_hits if h["compressed"]]
    n_recall = sum(1 for h in real_cfgs if h["between_recall"])
    n_dist = sum(1 for h in real_cfgs if h["between_distortion"])
    n_degen = len(between_hits) - len(real_cfgs)

    print(f"\n  Of {len(between_hits)} (r, L) combinations, {n_degen} are degenerate "
          f"at n=400 (2L >= n).")
    print(f"  Among the {len(real_cfgs)} that genuinely compress: "
          f"{n_recall} sit strictly between JL and TSVD on Recall@{K}, "
          f"{n_dist} on distortion.")
    print(f"\n  FD interpolating towards the batch method as L grows "
          f"(r=16, Recall@{K}):")
    for h in [h for h in real_cfgs if h["r"] == 16]:
        print(f"    L={h['L']:>4} ({h['svd_calls']:>2} SVD calls) -> "
              f"{h['fd_recall']:.4f}   "
              f"[JL {h['jl_recall']:.4f} ... TSVD {h['tsvd_recall']:.4f}]")

    record(3, "Frequent Directions is correct and behaves as a middle ground",
           bound_ok and n_recall >= 1,
           f"Liberty's bound holds at all {len(bound_rows)} tested (L, k) "
           f"combinations. Of {len(between_hits)} grid (r, L) combinations, "
           f"{n_degen} are degenerate at n=400 (2L >= n, so the buffer never fills "
           f"and FD reduces exactly to TruncatedSVD). Among the {len(real_cfgs)} "
           f"that genuinely compress, FD lands strictly between JL and "
           f"TruncatedSVD -- identical to neither -- at {n_recall}/{len(real_cfgs)} "
           f"on Recall@{K} and {n_dist}/{len(real_cfgs)} on distortion",
           {"bound_rows": bound_rows, "combinations": between_hits,
            "n_degenerate": n_degen, "n_compressing": len(real_cfgs),
            "n_between_recall": n_recall, "n_between_distortion": n_dist})

    # ---------------------------------------------------------------- CHECK 4
    hr("[6/6] CHECK 4 -- Recall@K harness sanity")
    print(f"\n  Recall@{K} on Dataset A (r = d = {d} means no information is lost)\n")
    print(f"  {'r':>5} | {'jl':>8} | {'fd':>8} | {'tsvd':>8} | {'pca':>8}")
    print("  " + "-" * 48)
    recall_table = {}
    for r_ in R_GRID:
        row = {meth: mean_of("real", meth, r_, "recall_at_k")
               for meth in ("jl", "fd", "tsvd", "pca")}
        recall_table[r_] = row
        print(f"  {r_:>5} | " + " | ".join(
            f"{row[meth]:>8.4f}" if not np.isnan(row[meth]) else f"{'--':>8}"
            for meth in ("jl", "fd", "tsvd", "pca")))

    at_d = {meth: recall_table[d][meth] for meth in ("tsvd", "pca")}
    unity = all(v > 0.999 for v in at_d.values())
    monotone = all(
        recall_table[R_GRID[i]][meth] <= recall_table[R_GRID[i + 1]][meth] + 1e-9
        for meth in ("tsvd", "pca") for i in range(len(R_GRID) - 1))
    jl_at_d = recall_table[d]["jl"]

    print(f"\n  At r = d = {d}: tsvd={at_d['tsvd']:.4f}  pca={at_d['pca']:.4f} "
          f"(both must be 1.0)")
    print(f"  At r = d = {d}: jl  ={jl_at_d:.4f} -- NOT 1.0, and correctly so: a square")
    print(f"    Gaussian matrix is invertible but is not an isometry, so it still moves")
    print(f"    distances. FD cannot be evaluated at r=d at all (it requires L > r).")

    record(4, "Recall@K harness produces sane numbers",
           unity and monotone,
           f"at r=d={d} the data-aware batch methods recover Recall@{K}=1.0 "
           f"(tsvd {at_d['tsvd']:.4f}, pca {at_d['pca']:.4f}); recall is monotone "
           f"non-decreasing in r for both. JL at r=d is {jl_at_d:.4f} by construction, "
           f"not a harness defect",
           {"recall_table": {str(k_): v for k_, v in recall_table.items()},
            "at_r_equals_d": at_d, "jl_at_r_equals_d": jl_at_d,
            "monotone": monotone})

    # ---------------------------------------------------------------- CHECK 5
    hr("CHECK 5 -- checkpoint kill / resume")
    c5 = check_five()

    # ---------------------------------------------------------------- figures + out
    hr("Figures")
    plots.plot_metric_vs_r(records, "distortion_p95", "distance distortion (p95)",
                           "Geometric distortion vs. output dimension "
                           "(Stage A, n=400; compression regime r < d)",
                           "stageA_distortion_vs_r.png", logy=True, max_r=256)
    plots.plot_metric_vs_r(records, "recall_at_k", f"Recall@{K}",
                           f"Retrieval quality vs. output dimension (Stage A, n=400)",
                           "stageA_recall_vs_r.png")
    # r=16 is the informative panel at n=400: all three theory-guided L candidates
    # genuinely compress there, whereas at r>=64 most of them are degenerate.
    plots.plot_fd_vs_L(records, r=16, dataset="real")

    payload = {"environment": run.environment(), "meta": meta, "checks": checks,
               "calibration": calib, "recall_table":
                   {str(k_): v for k_, v in recall_table.items()},
               "elapsed_s": time.perf_counter() - t_start}
    (RESULTS / "stageA_checks.json").write_text(
        json.dumps(payload, indent=2, default=run._json_safe))

    hr("STAGE A SUMMARY")
    for c in sorted(checks, key=lambda c_: c_["check"]):
        print(f"  CHECK {c['check']}: [{'PASS' if c['passed'] else 'FAIL'}] {c['name']}")
    n_fail = sum(1 for c in checks if not c["passed"])
    print(f"\n  {len(checks) - n_fail}/{len(checks)} checks passed  "
          f"({time.perf_counter() - t_start:.1f}s total)")
    print(f"  -> results/stageA_checks.json")
    return 1 if n_fail else 0


def check_five() -> bool:
    """Run a small grid in a subprocess, hard-kill it mid-run, resume, verify.

    The runner's --crash-after uses os._exit, which skips every finally-block and
    atexit hook -- the same thing a kill -9 or a power cut does to the process.
    """
    tag = "resume_test"
    ckpt_path = RESULTS / f"checkpoint_{tag}.jsonl"
    if ckpt_path.exists():
        ckpt_path.unlink()

    base = [sys.executable, str(Path(__file__).parent / "experiment_runner.py"),
            "--tag", tag, "--n", "400", "--methods", "jl", "tsvd", "pca",
            "--datasets", "real", "--r", "32", "64", "128", "--seeds", "0", "1",
            "--queries", "200", "--pairs", "20000"]

    print("\n  [pass 1] running with a simulated hard kill after 5 cells ...")
    p1 = subprocess.run(base + ["--crash-after", "5"], capture_output=True, text=True)
    after_crash = len(ckpt_path.read_text().strip().splitlines()) if ckpt_path.exists() else 0
    print(f"    exit code = {p1.returncode} (17 = the simulated crash)")
    print(f"    checkpoint holds {after_crash} completed cells")

    print("\n  [pass 2] re-running the same grid -- must skip what is already done ...")
    t0 = time.perf_counter()
    p2 = subprocess.run(base, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    after_resume = len(ckpt_path.read_text().strip().splitlines())

    skip_line = [ln for ln in p2.stdout.splitlines() if "already done" in ln]
    print(f"    exit code = {p2.returncode}")
    print(f"    {skip_line[0].strip() if skip_line else '(no runner line captured)'}")
    print(f"    checkpoint now holds {after_resume} cells ({elapsed:.1f}s)")

    print("\n  [pass 3] re-running once more -- a completed grid must do no work ...")
    p3 = subprocess.run(base, capture_output=True, text=True)
    no_work = [ln for ln in p3.stdout.splitlines() if "0 to run" in ln]
    final = len(ckpt_path.read_text().strip().splitlines())
    print(f"    {no_work[0].strip() if no_work else '(grid was NOT fully skipped)'}")

    total_expected = 3 * 3 * 2  # methods x r x seeds
    ok = (p1.returncode == 17 and after_crash == 5 and p2.returncode == 0
          and after_resume == total_expected and bool(no_work) and final == total_expected)

    record(5, "Checkpointing survives a hard kill and resumes idempotently", ok,
           f"crashed after {after_crash} cells (exit {p1.returncode}); resumed and "
           f"skipped those {after_crash}, finishing all {after_resume}/"
           f"{total_expected} cells; a third run recomputed nothing",
           {"cells_before_crash": after_crash, "cells_after_resume": after_resume,
            "expected_total": total_expected, "third_run_no_work": bool(no_work),
            "crash_exit_code": p1.returncode})
    return ok


if __name__ == "__main__":
    raise SystemExit(main())
