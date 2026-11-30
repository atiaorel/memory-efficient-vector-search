"""Stage B -- full-scale infrastructure confirmation at n = 50,000.

Same code as Stage A, run once at target scale. This is NOT the Phase 2 experiment
grid: it is one representative combination per method, to confirm four things.

  1. Embedding generation (or cache load) completes in reasonable time.
  2. The ground-truth Recall@K harness completes without a memory error.
  3. Frequent Directions' memory footprint is visibly bounded relative to holding the
     full dataset -- reported side by side, because at n=400 it was not.
  4. Wall clock and theoretical operation count are logged per method, so Phase 2's
     full grid can be time-budgeted before anyone commits to running it.

FD streams from a memory-mapped .npy here, so the bounded-memory claim is exercised
rather than asserted: the full matrix is never resident in its address space.

Run:  python code/stage_b.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data as data_mod          # noqa: E402
import evaluation as ev          # noqa: E402
import experiment_runner as run  # noqa: E402
import methods as m              # noqa: E402
import plots                     # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

N = 50_000
CORPUS = "wikipedia"
R = 128
K = 10
N_QUERIES = 2000
N_PAIRS = 200_000
TAG = "stageB"


def hr(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main() -> int:
    t_start = time.perf_counter()
    hr(f"STAGE B -- full-scale confirmation (n={N}, corpus={CORPUS}, r={R})")

    # ---------------------------------------------------------------- Dataset A
    hr("[1/5] Dataset A -- embeddings (cache or encode)")
    t0 = time.perf_counter()
    A, meta_A = data_mod.build_real_embeddings(CORPUS, N, seed=0, batch_size=256)
    t_embed = time.perf_counter() - t0
    d = A.shape[1]
    print(f"  shape={A.shape}  dtype={A.dtype}  fallback={meta_A['used_fallback']}")
    print(f"  time: {t_embed:.1f}s  ({'cache load' if t_embed < 60 else 'encoded'})")
    print(f"  resident size: {A.nbytes / 1024**2:.1f} MB (float64)")

    # ---------------------------------------------------------------- B and C on disk
    hr("[2/5] Datasets B and C, materialised on disk for streaming")
    calib_path = RESULTS / "stageA_calibration.json"
    noise = json.loads(calib_path.read_text())["chosen_noise"]
    print(f"  using Dataset C noise sigma={noise:g} from the Stage A calibration")

    emb_npy, _ = data_mod._cache_paths(CORPUS, data_mod.EMBED_MODEL, N, 0)
    paths = {"real": emb_npy}
    datasets = {"real": A}

    for name, builder in (("gaussian", lambda: data_mod.build_gaussian(N, d, seed=0)),
                          ("lowrank", lambda: data_mod.build_lowrank(
                              N, d, rank=data_mod.DEFAULT_LOWRANK_RANK,
                              noise=noise, seed=0))):
        path = DATA / f"stageB_{name}_n{N}_d{d}.npy"
        X = builder()
        if not path.exists():
            np.save(path, X.astype(np.float32))
        datasets[name] = X
        paths[name] = path
        print(f"  {name:<9} shape={X.shape}  -> {path.name}")

    mmaps = {k: np.load(v, mmap_mode="r") for k, v in paths.items()}
    print(f"\n  memory-mapped views ready; FD will stream from these, so the full "
          f"matrix\n  is never resident in its address space.")

    # ---------------------------------------------------------------- grid
    hr("[3/5] Confirmation run -- one representative combination per method")
    cells = run.build_cells(["jl", "fd", "tsvd", "pca"],
                            ["real", "gaussian", "lowrank"],
                            [R], [0], N, d, CORPUS)
    print(f"  {len(cells)} cells "
          f"(FD contributes its theory-guided L candidates: "
          f"{m.fd_candidate_L(R, d)})")

    ckpt = run.Checkpoint(RESULTS / f"checkpoint_{TAG}.jsonl")
    t0 = time.perf_counter()
    records = run.run_grid(cells, datasets, ckpt, K=K, n_queries=N_QUERIES,
                           n_pairs=N_PAIRS, eval_seed=0, verbose=True,
                           mmap_sources=mmaps)
    t_grid = time.perf_counter() - t0

    meta = {"n": N, "d": d, "corpus": CORPUS, "r": R, "K": K,
            "n_queries": N_QUERIES, "n_pairs": N_PAIRS,
            "lowrank_noise": noise, "embed_time_s": t_embed,
            "grid_time_s": t_grid}
    run.consolidate(ckpt, RESULTS / f"results_{TAG}.json", meta)

    # ---------------------------------------------------------------- timing / memory
    hr("[4/5] Timing and memory, per method (Dataset A, r=%d)" % R)
    real = [rec for rec in records if rec["dataset"] == "real" and rec["r"] == R]

    summary = []
    for meth in ("jl", "fd", "tsvd", "pca"):
        sel = [rec for rec in real if rec["method"] == meth]
        if not sel:
            continue
        # For FD, the smallest sketch is the one that actually demonstrates the
        # constraint; report it, and list the rest below.
        rec = min(sel, key=lambda x: x["L"] or 0)
        summary.append(rec)

    print(f"\n  {'method':<7} {'L':>5} {'passes':>7} {'wall s':>9} {'op count':>13} "
          f"{'kind':>10} {'state MB':>10} {'peak RSS':>10} {'recall':>8} {'dist':>8}")
    print("  " + "-" * 100)
    for rec in summary:
        print(f"  {rec['method']:<7} {str(rec['L'] or '-'):>5} "
              f"{str(rec['n_passes']):>7} {rec['wall_time_s']:>9.2f} "
              f"{rec['op_count']:>13.3g} {rec['op_count_kind']:>10} "
              f"{rec['algo_state_mb']:>10.2f} {rec['peak_rss_delta_mb']:>10.1f} "
              f"{rec['recall_at_k']:>8.4f} {rec['distortion_p95']:>8.4f}")

    full_mb = summary[0]["input_bytes_mb"]
    fd_rec = next(r_ for r_ in summary if r_["method"] == "fd")
    sketch_mb = fd_rec["extra_sketch_state_mb"]

    print(f"\n  THE MEMORY POINT, side by side:")
    print(f"    full dataset resident (n x d x 8B)   : {full_mb:>9.1f} MB")
    print(f"    PCA / TSVD working state             : "
          f"{next(r_ for r_ in summary if r_['method'] == 'pca')['algo_state_mb']:>9.1f} MB"
          f"   (must hold all of it)")
    print(f"    FD total working state (L={fd_rec['L']})       : "
          f"{fd_rec['algo_state_mb']:>9.1f} MB   "
          f"({full_mb / fd_rec['algo_state_mb']:.0f}x smaller)")
    print(f"    ... of which the sketch itself (2L x d): {sketch_mb:>9.2f} MB   "
          f"({full_mb / sketch_mb:.0f}x smaller, and independent of n)")
    print(f"    FD SVD calls over the stream         : {fd_rec['svd_calls']:>9}")
    print(f"\n  At n=400 the same comparison was {400 * 384 * 8 / 1024**2:.1f} MB vs "
          f"{sketch_mb:.2f} MB -- the sketch was *larger* than the data.")
    print(f"  That is the whole reason this stage exists.")

    print(f"\n  All FD configurations at n={N}:")
    print(f"    {'L':>5} {'svd calls':>10} {'sketch rows':>12} {'sketch MB':>10} "
          f"{'wall s':>9} {'recall':>8}")
    for rec in sorted([r_ for r_ in real if r_["method"] == "fd"],
                      key=lambda x: x["L"]):
        print(f"    {rec['L']:>5} {rec['svd_calls']:>10} "
              f"{rec['extra_sketch_rows']:>12} "
              f"{rec['extra_sketch_state_mb']:>10.2f} {rec['wall_time_s']:>9.2f} "
              f"{rec['recall_at_k']:>8.4f}")

    # ---------------------------------------------------------------- Phase 2 budget
    hr("[5/5] Phase 2 time budget, extrapolated from these timings")
    per_cell = {}
    for meth in ("jl", "fd", "tsvd", "pca"):
        sel = [rec for rec in real if rec["method"] == meth]
        if sel:
            per_cell[meth] = float(np.mean([rec["wall_time_s"] for rec in sel]))
    eval_mean = float(np.mean([rec["eval_time_s"] for rec in real]))

    print(f"\n  mean reduce time per cell (r={R}, n={N}):")
    for meth, t in per_cell.items():
        print(f"    {meth:<7} {t:>8.2f} s")
    print(f"  mean evaluation time per cell (recall + distortion): {eval_mean:.2f} s")

    # A plausible Phase 2 grid: 4 methods x 3 datasets x 6 r values x 3 seeds,
    # with FD carrying 3 L candidates per r.
    n_r, n_seeds, n_ds = 6, 3, 3
    cells_non_fd = 3 * n_ds * n_r * n_seeds
    cells_fd = n_ds * n_r * 3 * n_seeds
    est = (sum(per_cell[k_] for k_ in ("jl", "tsvd", "pca")) / 3 * cells_non_fd
           + per_cell["fd"] * cells_fd
           + eval_mean * (cells_non_fd + cells_fd))
    print(f"\n  A Phase 2 grid of 4 methods x {n_ds} datasets x {n_r} r-values x "
          f"{n_seeds} seeds\n  (FD x3 L candidates) = "
          f"{cells_non_fd + cells_fd} cells")
    print(f"  Estimated wall clock: {est / 60:.0f} min ({est / 3600:.1f} h), "
          f"single-threaded, excluding harness construction.")
    print(f"  NOTE: this scales with r -- these timings are r={R} only, and the "
          f"reduce\n  step is roughly linear in r, so treat it as an order-of-"
          f"magnitude figure.")

    plots.plot_stage_b(summary)

    payload = {"environment": run.environment(), "meta": meta,
               "summary": summary, "per_cell_time": per_cell,
               "eval_time_mean_s": eval_mean,
               "phase2_estimate_s": est,
               "memory": {"full_dataset_mb": full_mb,
                          "fd_state_mb": fd_rec["algo_state_mb"],
                          "fd_sketch_mb": sketch_mb,
                          "fd_L": fd_rec["L"],
                          "fd_svd_calls": fd_rec["svd_calls"]},
               "elapsed_s": time.perf_counter() - t_start}
    (RESULTS / "stageB_confirmation.json").write_text(
        json.dumps(payload, indent=2, default=run._json_safe))

    hr("STAGE B COMPLETE")
    print(f"  total elapsed: {time.perf_counter() - t_start:.1f}s")
    print(f"  -> results/stageB_confirmation.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
