"""Phase 2 -- parallel, memmap-backed, checkpointed grid runner.

Reuses Phase 1 infrastructure unchanged: `methods.reduce`, the `Cell` / `Checkpoint`
classes and atomic consolidation from `experiment_runner.py`, and the evaluation
primitives from `evaluation.py` (extended additively there with array-only scoring
functions and a harness-cache save/load, so ground truth built once in this process
can be scored from inside a worker without rebuilding a RecallHarness object).

What is new here, and why:

  - **Parallel execution** across `phase2_config.N_WORKERS_REQUESTED` processes, each
    reading datasets via a read-only `numpy.memmap` (never duplicated across workers --
    the OS shares the underlying pages) and BLAS-thread-limited so 4 workers x 2
    threads don't oversubscribe the 16 logical processors.
  - **A memory guard** that checks `psutil.virtual_memory().available` before choosing
    the worker count, so a machine under memory pressure degrades to fewer workers
    instead of thrashing or OOM-killing itself.
  - **Per-cell failure isolation**: a worker never lets an exception (including
    MemoryError) escape; it returns a `status: "failed"` record instead, so one bad
    cell cannot take down the run. A worker *process* dying outright (OS-level OOM
    kill, segfault) poisons the whole pool (`BrokenProcessPool`); that is caught at the
    orchestration level, a fresh pool is created, and whatever wasn't checkpointed yet
    is retried -- up to `POOL_MAX_RETRIES` times.
  - **A config lock file**, written once per `--tag` on first run and compared against
    `phase2_config.py` on every subsequent invocation of the same tag, so parameters
    cannot silently change between a crash and a resume (or between "I looked at the
    results and tweaked something"). Genuine parameter changes require a new `--tag`
    and get flagged as exploratory.

Checkpointing itself is unchanged from Phase 1: only the main process ever appends to
the JSONL checkpoint (workers return results to the main process via the pool's
futures; they never write to the file themselves), so the existing single-writer,
fsync'd, crash-safe `Checkpoint` class is reused exactly as is -- there is no
concurrent-write hazard to design around.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase2_config as cfg       # noqa: E402
import data as data_mod           # noqa: E402
import evaluation as ev           # noqa: E402
import experiment_runner as run   # noqa: E402
import methods as m               # noqa: E402

try:
    from threadpoolctl import threadpool_limits
except ImportError:                # pragma: no cover -- present in this environment
    threadpool_limits = None

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def hr(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


# --------------------------------------------------------------------------------------
# Memory guard
# --------------------------------------------------------------------------------------

def memory_guard() -> tuple[int, dict]:
    """Choose a worker count from *measured* available RAM, not just the request."""
    vm = psutil.virtual_memory()
    avail_gb = vm.available / 1024**3
    usable_gb = max(0.0, avail_gb - cfg.MIN_FREE_RAM_RESERVE_GB)
    max_by_mem = max(1, int(usable_gb // cfg.PER_WORKER_MEM_BUDGET_GB))
    n_workers = min(cfg.N_WORKERS_REQUESTED, max_by_mem)
    reduced = n_workers < cfg.N_WORKERS_REQUESTED
    info = {"total_gb": vm.total / 1024**3, "available_gb": avail_gb,
            "usable_gb": usable_gb, "requested_workers": cfg.N_WORKERS_REQUESTED,
            "chosen_workers": n_workers, "reduced": reduced,
            "per_worker_budget_gb": cfg.PER_WORKER_MEM_BUDGET_GB,
            "reserve_gb": cfg.MIN_FREE_RAM_RESERVE_GB}
    if reduced:
        print(f"  [memory guard] {avail_gb:.2f} GB available, {usable_gb:.2f} GB usable "
              f"after the {cfg.MIN_FREE_RAM_RESERVE_GB} GB reserve -> reducing workers "
              f"from {cfg.N_WORKERS_REQUESTED} to {n_workers} "
              f"(budget {cfg.PER_WORKER_MEM_BUDGET_GB} GB/worker)")
    else:
        print(f"  [memory guard] {avail_gb:.2f} GB available -> using the requested "
              f"{n_workers} workers ({cfg.PER_WORKER_MEM_BUDGET_GB} GB/worker budget)")
    return n_workers, info


# --------------------------------------------------------------------------------------
# Dataset preparation -- chunked, memmap-backed, never fully materialised in RAM
# --------------------------------------------------------------------------------------

def prepare_datasets() -> tuple[dict, dict]:
    """Ensure every dataset variant exists on disk as a float32 .npy, memmap-ready.

    Dataset A reuses Phase 1's embedding cache directly (already float32, already
    memmap-compatible). B and C are (re)built via the chunked writers in `data.py`,
    which never hold more than one row-chunk in RAM regardless of n.
    """
    reg: dict[str, dict] = {}

    _, meta = data_mod.build_real_embeddings(cfg.CORPUS, cfg.N_HEADLINE, seed=0,
                                             verbose=True, mmap=False)
    real_path, _ = data_mod._cache_paths(cfg.CORPUS, data_mod.EMBED_MODEL,
                                         cfg.N_HEADLINE, 0)
    d = meta["d"]
    reg["real"] = {"path": real_path, "shape": (meta["n"], d), "dtype": "float32"}

    g_path = DATA_DIR / f"phase2_gaussian_n{cfg.N_HEADLINE}_d{d}.npy"
    if not g_path.exists():
        print(f"  [build] {g_path.name} (chunked -> memmap) ...")
        data_mod.build_gaussian_to_memmap(g_path, cfg.N_HEADLINE, d, seed=0)
    else:
        print(f"  [cache hit] {g_path.name}")
    reg["gaussian"] = {"path": g_path, "shape": (cfg.N_HEADLINE, d), "dtype": "float32"}

    calib: dict[str, dict] = {}
    for rank in cfg.LOWRANK_RANK_SWEEP:
        name = "lowrank" if rank == cfg.LOWRANK_RANK_HEADLINE else f"lowrank_r{rank}"
        path = DATA_DIR / (f"phase2_lowrank_rank{rank}_n{cfg.N_HEADLINE}_d{d}"
                           f"_sigma{cfg.LOWRANK_NOISE:g}.npy")
        if not path.exists():
            print(f"  [build] {path.name} (chunked -> memmap) ...")
            data_mod.build_lowrank_to_memmap(path, cfg.N_HEADLINE, d, rank=rank,
                                             noise=cfg.LOWRANK_NOISE, seed=0)
        else:
            print(f"  [cache hit] {path.name}")
        reg[name] = {"path": path, "shape": (cfg.N_HEADLINE, d), "dtype": "float32",
                    "rank": rank}

        Xs = np.load(path, mmap_mode="r")
        sample = np.asarray(Xs[:5000], dtype=np.float64)
        del Xs
        sv = data_mod.singular_spectrum(sample, n_sample=2000, seed=0)
        kr = data_mod.knee_ratio(sv, rank)
        calib[name] = {"rank": rank, "knee_ratio": kr,
                       "passed": bool(kr >= cfg.LOWRANK_MIN_KNEE_RATIO)}

    return reg, calib


def prepare_harness_caches(reg: dict) -> dict[str, Path]:
    """Exact ground truth, once per dataset, cached to disk for every worker to share.

    Runs in the main process with full BLAS threading (this happens before the
    worker thread-limit env vars are set) -- deliberately, since this is the one
    genuinely expensive serial step (exact kNN over the full corpus) and benefits from
    it, whereas the parallel grid that follows would only fight itself if every worker
    also used full threads.
    """
    paths: dict[str, Path] = {}
    for name, info in reg.items():
        hpath = RESULTS_DIR / f"harness_{name}_n{cfg.N_HEADLINE}.npz"
        paths[name] = hpath
        if hpath.exists():
            print(f"  [harness cache hit] {name}")
            continue
        print(f"  [harness cache build] {name} ...")
        X = np.load(info["path"], mmap_mode="r")
        t0 = time.perf_counter()
        meta = ev.build_harness_cache(X, K=cfg.K_MAX, n_queries=cfg.N_QUERIES,
                                      n_pairs=cfg.N_PAIRS, seed=cfg.EVAL_SEED,
                                      out_path=hpath)
        print(f"    done in {time.perf_counter() - t0:.1f}s -- {meta}")
    return paths


# --------------------------------------------------------------------------------------
# Cell grid
# --------------------------------------------------------------------------------------

def build_phase2_cells(d: int) -> tuple[dict[str, "run.Cell"], dict[str, set]]:
    """The locked grid: base x FD-sensitivity x lowrank-rank-sweep, deduplicated.

    Returns (cells keyed by Cell.key(), group memberships keyed by the same key --
    a cell can belong to more than one group, e.g. the r=128 lowrank(rank=50) cells
    are simultaneously part of "base" and "lowrank_sweep").
    """
    cells: dict[str, run.Cell] = {}
    groups: dict[str, set] = {}

    def add(method, dataset, r, L, seed, group) -> None:
        c = run.Cell(method, dataset, cfg.N_HEADLINE, d, r, L, seed, cfg.CORPUS)
        k = c.key()
        cells[k] = c
        groups.setdefault(k, set()).add(group)

    for ds in cfg.BASE_DATASETS:
        for meth in ("jl", "tsvd", "pca"):
            for r in cfg.R_GRID:
                for seed in cfg.SEEDS:
                    add(meth, ds, r, None, seed, "base")
        for r in cfg.R_GRID:
            Lp = cfg.fd_primary_L(r, d)
            if Lp > r:
                for seed in cfg.SEEDS:
                    add("fd", ds, r, Lp, seed, "base")

    for r in cfg.R_GRID:
        for L in m.fd_candidate_L(r, d, cfg.FD_L_MULTIPLIERS):
            for seed in cfg.SEEDS:
                add("fd", cfg.FD_SENSITIVITY_DATASET, r, L, seed, "fd_sensitivity")

    for rank in cfg.LOWRANK_RANK_SWEEP:
        ds = "lowrank" if rank == cfg.LOWRANK_RANK_HEADLINE else f"lowrank_r{rank}"
        r = cfg.LOWRANK_SWEEP_R
        for seed in cfg.SEEDS:
            for meth in ("jl", "tsvd", "pca"):
                add(meth, ds, r, None, seed, "lowrank_sweep")
            Lp = cfg.fd_primary_L(r, d)
            if Lp > r:
                add("fd", ds, r, Lp, seed, "lowrank_sweep")

    return cells, groups


# --------------------------------------------------------------------------------------
# Worker
# --------------------------------------------------------------------------------------

_CACHE: dict[str, tuple] = {}   # per-worker-process: dataset name -> (memmap, harness dict)


def _load_cached(task: dict):
    """Open the dataset memmap and harness cache for this task, once per worker process.

    BUG THIS FIXES (found and reported, not silently patched -- see report/PHASE2.md):
    a raw `np.memmap(path, dtype=..., shape=...)` call does NOT know about the .npy
    file format's header (a variable-length magic string + dtype/shape/order dict,
    padded to a 64-byte boundary -- 128 bytes for these files). It maps starting at
    byte 0 of the file, so every element it returns is the *header bytes* reinterpreted
    as data, followed by the true array data shifted earlier by the header length --
    which is not a multiple of the row stride, so apparent "rows" straddle two true
    rows. The array this produces is silently wrong, not absent: no exception, no
    shape mismatch, just numerically incorrect data. `np.load(path, mmap_mode="r")`
    parses the header correctly and maps from the right offset; that is what belongs
    here, and using anything else on an .npy file is the mistake to avoid in this
    codebase generally.
    """
    key = task["dataset"]
    if key not in _CACHE:
        X = np.load(task["data_path"], mmap_mode="r")
        assert X.shape == tuple(task["data_shape"]) and X.dtype == np.dtype(task["data_dtype"]), (
            f"loaded array shape/dtype {X.shape}/{X.dtype} does not match the "
            f"registry's {task['data_shape']}/{task['data_dtype']} for dataset "
            f"{key!r} -- registry and file have drifted apart")
        with np.load(task["harness_path"]) as z:
            h = {k: z[k] for k in z.files}
        _CACHE[key] = (X, h)
    return _CACHE[key]


def run_cell_worker(task: dict) -> dict:
    """Runs entirely inside a worker process. Never raises -- always returns a record.

    `degenerate` is computed from the cell's own (L, n) *parameters*, exactly as
    `degenerate = 2*L >= n`, per the pre-registered definition -- not inferred from
    what the sketch happened to do at runtime.
    """
    t_wall0 = time.perf_counter()
    base = {
        "key": task["key"], "method": task["method"], "dataset": task["dataset"],
        "n": task["n"], "d": task["d"], "r": task["r"], "L": task["L"],
        "seed": task["seed"], "corpus": task["corpus"], "cell_group": task["cell_group"],
        "degenerate": bool(task["L"] is not None and 2 * task["L"] >= task["n"]),
        "timestamp": time.time(),
    }
    try:
        ctx = (threadpool_limits(limits=cfg.THREADS_PER_WORKER) if threadpool_limits
              else contextlib.nullcontext())
        X, h = _load_cached(task)
        kwargs = {"seed": task["seed"]}
        if task["L"] is not None:
            kwargs["L"] = task["L"]

        with ctx:
            res = m.reduce(task["method"], X, task["r"], **kwargs)
            t_eval0 = time.perf_counter()
            recall = ev.score_recall_multi(res.Y, h["query_ids"], h["ground_truth"],
                                           ks=cfg.K_LIST)
            dist = ev.score_distortion_arrays(res.Y, h["pair_i"], h["pair_j"],
                                              h["d_orig"])
            eval_time = time.perf_counter() - t_eval0

        # Whole-process RSS snapshot: corpus memmap pages touched + harness arrays +
        # the algorithm's own state + the output array -- deliberately NOT the same
        # thing as `peak_worker_rss_delta_mb` below, which isolates the algorithm's
        # own footprint around just the reduce() call. See report/PHASE2.md for the
        # distinction this is meant to preserve (Amendment 3: streaming working memory
        # vs. corpus storage memory).
        peak_total_rss_mb = psutil.Process().memory_info().rss / 1024**2

        record = {
            **base, **res.summary(),
            **{f"recall_at_{k}": v for k, v in recall.items()},
            "distortion_p95": dist["p95"], "distortion_mean": dist["mean"],
            "distortion_median": dist["median"], "distortion_max": dist["max"],
            "distortion_pairs_used": dist["n_pairs_used"],
            "eval_time_s": eval_time,
            "peak_worker_rss_delta_mb": res.peak_rss_delta_mb,
            "peak_total_rss_mb": peak_total_rss_mb,
            "status": "ok",
        }
        del res
        return record
    except MemoryError as e:
        return {**base, "status": "failed", "error": f"MemoryError: {e}",
               "wall_time_s": time.perf_counter() - t_wall0}
    except Exception as e:
        return {**base, "status": "failed", "error": f"{type(e).__name__}: {e}",
               "traceback": traceback.format_exc(limit=6),
               "wall_time_s": time.perf_counter() - t_wall0}


# --------------------------------------------------------------------------------------
# Pool orchestration with BrokenProcessPool resilience
# --------------------------------------------------------------------------------------

def run_pool_pass(pending: list, task_by_key: dict, n_workers: int,
                  checkpoint: "run.Checkpoint") -> str:
    """One pass with a fresh pool. Returns 'complete', 'broken', or 'empty'."""
    if not pending:
        return "empty"
    import multiprocessing as mp
    tasks = [task_by_key[c.key()] for c in pending]
    n_done = 0
    try:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            futures = {ex.submit(run_cell_worker, t): t for t in tasks}
            for fut in as_completed(futures):
                t = futures[fut]
                try:
                    record = fut.result()
                except Exception as e:  # defensive: the worker itself already catches
                    record = {"key": t["key"], "method": t["method"],
                             "dataset": t["dataset"], "n": t["n"], "d": t["d"],
                             "r": t["r"], "L": t["L"], "seed": t["seed"],
                             "corpus": t["corpus"], "cell_group": t["cell_group"],
                             "status": "failed", "error": f"{type(e).__name__}: {e}",
                             "timestamp": time.time()}
                checkpoint.append(record)
                n_done += 1
                if record.get("status") == "ok":
                    r10 = record.get("recall_at_10", float("nan"))
                    print(f"  [{n_done}/{len(tasks)}] OK   {record['key']}  "
                         f"recall@10={r10:.4f}  t={record.get('wall_time_s', 0):.2f}s")
                else:
                    print(f"  [{n_done}/{len(tasks)}] FAIL {record['key']}  "
                         f"error={record.get('error')}")
        return "complete"
    except BrokenProcessPool as e:
        print(f"  [pool] BROKEN after {n_done}/{len(tasks)} cells this pass "
             f"({e}) -- will retry remaining cells with a fresh pool")
        return "broken"


def run_all(cells: dict, tasks: dict, checkpoint: "run.Checkpoint",
           n_workers: int) -> dict:
    attempt = 0
    while attempt < cfg.POOL_MAX_RETRIES:
        pending = [c for c in cells.values() if not checkpoint.has(c)]
        if not pending:
            break
        print(f"\n[phase2] pool attempt {attempt + 1}/{cfg.POOL_MAX_RETRIES}: "
             f"{len(pending)} cells pending of {len(cells)} planned")
        result = run_pool_pass(pending, tasks, n_workers, checkpoint)
        if result in ("complete", "empty"):
            break
        attempt += 1
    pending = [c for c in cells.values() if not checkpoint.has(c)]
    return {"attempts": attempt + 1, "remaining_after_retries": len(pending)}


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2 parallel grid runner")
    parser.add_argument("--tag", default=cfg.PRIMARY_TAG)
    parser.add_argument("--exploratory", action="store_true",
                        help="allow the config lock to differ from a prior run of "
                             "this tag; marks the run as exploratory")
    args = parser.parse_args()

    t_start = time.perf_counter()
    hr(f"PHASE 2 -- tag={args.tag}" + ("  [EXPLORATORY]" if args.exploratory else ""))

    lock_path = RESULTS_DIR / f"phase2_locked_config_{args.tag}.json"
    snapshot = cfg.config_snapshot()
    if lock_path.exists():
        prior = json.loads(lock_path.read_text())
        if prior != snapshot and not args.exploratory:
            print("\n  CONFIG MISMATCH -- refusing to run.")
            print(f"  {lock_path} does not match the current phase2_config.py.")
            print("  Parameters must not change after a primary run has started.")
            print("  Use --exploratory (with a different --tag) for a deliberate "
                 "parameter change, or restore phase2_config.py to match the lock.")
            return 2
        print(f"  [lock] current config matches the lock file for tag={args.tag}")
    else:
        run.atomic_write_json(lock_path, snapshot)
        print(f"  [lock] wrote {lock_path} -- this tag's configuration is now locked")

    n_workers, mem_info = memory_guard()

    hr("[1/5] Preparing datasets (memmap, chunked generation where needed)")
    reg, calib = prepare_datasets()
    print()
    for name, c in calib.items():
        status = "PASS" if c["passed"] else "FAIL"
        print(f"  [{status}] {name}: rank={c['rank']}  knee_ratio={c['knee_ratio']:.2f} "
             f"(floor {cfg.LOWRANK_MIN_KNEE_RATIO})")
    failed_calib = [n for n, c in calib.items() if not c["passed"]]
    if failed_calib:
        print(f"\n  WARNING: calibration failed for {failed_calib}. These cells still "
             f"run (for transparency) but are excluded from the headline "
             f"intrinsic-dimension claim; see report/PHASE2.md.")

    d = reg["real"]["shape"][1]

    hr("[2/5] Ground truth (exact kNN + distortion pairs), once per dataset")
    harness_paths = prepare_harness_caches(reg)

    os.environ["OMP_NUM_THREADS"] = str(cfg.THREADS_PER_WORKER)
    os.environ["MKL_NUM_THREADS"] = str(cfg.THREADS_PER_WORKER)
    os.environ["OPENBLAS_NUM_THREADS"] = str(cfg.THREADS_PER_WORKER)
    os.environ["NUMEXPR_NUM_THREADS"] = str(cfg.THREADS_PER_WORKER)
    print(f"\n  [threads] set OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS="
         f"{cfg.THREADS_PER_WORKER} for processes spawned from here on "
         f"(inherited at process-creation time, so each worker's own numpy import "
         f"picks it up)")

    hr("[3/5] Building the cell grid")
    cells, groups = build_phase2_cells(d)
    by_group: dict[str, int] = {}
    for k, gs in groups.items():
        for g in gs:
            by_group[g] = by_group.get(g, 0) + 1
    print(f"  planned cells: {len(cells)}")
    print(f"  by group (a cell may count in more than one): {by_group}")

    tasks = {}
    for k, cell in cells.items():
        info = reg[cell.dataset]
        tasks[k] = {
            "key": k, "method": cell.method, "dataset": cell.dataset,
            "n": cell.n, "d": cell.d, "r": cell.r, "L": cell.L, "seed": cell.seed,
            "corpus": cell.corpus, "cell_group": "+".join(sorted(groups[k])),
            "data_path": str(info["path"]), "data_shape": info["shape"],
            "data_dtype": info["dtype"], "harness_path": str(harness_paths[cell.dataset]),
        }

    ckpt = run.Checkpoint(RESULTS_DIR / f"checkpoint_{args.tag}.jsonl")
    n_already = sum(1 for c in cells.values() if ckpt.has(c))
    print(f"  already completed (resume): {n_already}")

    hr(f"[4/5] Running -- {n_workers} worker processes, "
      f"{cfg.THREADS_PER_WORKER} BLAS threads each")
    pool_stats = run_all(cells, tasks, ckpt, n_workers)

    hr("[5/5] Summary")
    records = ckpt.records()
    n_ok = sum(1 for r_ in records if r_.get("status") == "ok")
    n_failed = sum(1 for r_ in records if r_.get("status") == "failed")
    n_degen = sum(1 for r_ in records
                 if r_.get("status") == "ok" and r_.get("degenerate"))
    print(f"  planned:                {len(cells)}")
    print(f"  executed (in checkpoint): {len(records)}")
    print(f"  successful:              {n_ok}")
    print(f"  failed:                  {n_failed}")
    print(f"  degenerate (FD, 2L>=n):  {n_degen}")
    print(f"  resumed / already done at start: {n_already}")
    print(f"  pool retry attempts used: {pool_stats['attempts']}")
    print(f"  cells still pending after retries: {pool_stats['remaining_after_retries']}")
    if n_failed:
        print("\n  FAILURES:")
        for r_ in records:
            if r_.get("status") == "failed":
                print(f"    {r_['key']}: {r_.get('error')}")

    meta = {"config": snapshot, "memory_guard": mem_info, "calibration": calib,
           "n_planned": len(cells), "n_executed": len(records), "n_ok": n_ok,
           "n_failed": n_failed, "n_degenerate": n_degen, "n_resumed": n_already,
           "pool_stats": pool_stats, "by_group": by_group,
           "elapsed_s": time.perf_counter() - t_start}
    out = run.consolidate(ckpt, RESULTS_DIR / f"results_{args.tag}.json", meta)
    run.atomic_write_json(RESULTS_DIR / f"phase2_summary_{args.tag}.json", meta)
    print(f"\n  -> {out}")
    print(f"  total elapsed: {time.perf_counter() - t_start:.1f}s")
    return 0 if pool_stats["remaining_after_retries"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
