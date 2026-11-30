"""Phase 3 Tasks 1 & 2 -- the retrieval cells, run through Phase 2's machinery.

This file adds no new execution infrastructure. It builds the Phase 3 cell grid and
hands it to `phase2_runner.run_all`, which already provides the memmap loading (with
the header-aware `np.load(mmap_mode='r')` fix), per-cell failure isolation,
BrokenProcessPool retry, and the append-only fsync'd checkpoint plus atomic
consolidated write. `methods.py` / `evaluation.py` / `data.py` are imported read-only.

Datasets:

  Task 1 reuses Phase 2's Dataset C files AND Phase 2's cached harnesses verbatim, so
  the corrected scaled-r cells are paired against the confounded fixed-r cells on
  identical corpora, query sets, and ground truth -- a genuine paired comparison rather
  than two independent runs that happen to use the same generator settings.

  Task 2 needs Dataset A at n = 2,000 / 10,000 / 50,000. Those are built as the first
  n rows of the existing 50,000-row embedding cache, which is *exactly* what encoding n
  sentences would produce: `data.load_sentences_wikipedia` permutes with a fixed seed
  and truncates, so its output at n is a strict prefix of its output at any larger n
  (verified directly: sentences(2000) == sentences(10000)[:2000]). Nested subsets also
  make n the only moving part in the n-sweep, which independent draws would not.

Run:  python code/phase3_runner.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase3_config as p3cfg      # noqa: E402
import data as data_mod            # noqa: E402  (read-only)
import evaluation as ev            # noqa: E402  (read-only)
import experiment_runner as run    # noqa: E402
import phase2_runner as p2         # noqa: E402
import methods as m                # noqa: E402  (read-only)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def hr(t: str) -> None:
    print("\n" + "=" * 80)
    print(t)
    print("=" * 80)


# --------------------------------------------------------------------------------------
# Dataset registry
# --------------------------------------------------------------------------------------

def prepare_datasets(verbose: bool = True) -> dict:
    """Register every dataset Phase 3 needs; build only what doesn't already exist."""
    reg: dict[str, dict] = {}
    d = p3cfg.D

    # --- Task 1: Phase 2's Dataset C files, reused as-is -------------------------------
    for rank, name in p3cfg.T1_DATASET_OF_RANK.items():
        path = DATA_DIR / (f"phase2_lowrank_rank{rank}_n{p3cfg.N_HEADLINE}_d{d}"
                          f"_sigma{p3cfg.T1_NOISE:g}.npy")
        if not path.exists():
            raise FileNotFoundError(
                f"expected Phase 2 Dataset C file {path.name}; Task 1 is defined as a "
                f"paired re-analysis of Phase 2's exact corpora and must not silently "
                f"regenerate them")
        reg[name] = {"path": path, "shape": (p3cfg.N_HEADLINE, d),
                    "dtype": "float32", "rank": rank,
                    "harness": RESULTS_DIR / f"harness_{name}_n{p3cfg.N_HEADLINE}.npz",
                    "reused_phase2_harness": True}
        if verbose:
            print(f"  [task1] {name:<14} rank={rank:<4} -> {path.name}")

    # --- Task 2: Dataset A at three n, as nested prefixes ------------------------------
    src, _ = data_mod._cache_paths(p3cfg.CORPUS, data_mod.EMBED_MODEL,
                                   p3cfg.N_HEADLINE, 0)
    if not src.exists():
        raise FileNotFoundError(f"missing Phase 1/2 embedding cache {src}")

    for n in p3cfg.T2_N_VALUES:
        name = f"realA_n{n}"
        if n == p3cfg.N_HEADLINE:
            path = src
        else:
            path = DATA_DIR / f"phase3_realA_n{n}_d{d}.npy"
            if not path.exists():
                if verbose:
                    print(f"  [task2] building {path.name} (first {n} rows of "
                         f"{src.name}) ...")
                head = np.asarray(np.load(src, mmap_mode="r")[:n])
                np.save(path, head)
                del head
        reg[name] = {"path": path, "shape": (n, d), "dtype": "float32",
                    "harness": RESULTS_DIR / f"harness_phase3_narrowL_{name}.npz",
                    "n_queries": p3cfg.T2_N_QUERIES,
                    "n_pairs": p3cfg.T2_N_PAIRS}
        if verbose:
            print(f"  [task2] {name:<14} n={n:<6} -> {path.name}")

    return reg


def prepare_harnesses(reg: dict, verbose: bool = True) -> None:
    """Exact ground truth for the sampled queries, once per dataset.

    Task 1's entries point at Phase 2's existing harness files and are asserted to
    exist rather than rebuilt -- rebuilding would silently break the pairing with
    Phase 2's fixed-r cells even if the settings matched, because the query sample
    would be redrawn.
    """
    for name, info in reg.items():
        hpath = Path(info["harness"])
        if info.get("reused_phase2_harness"):
            if not hpath.exists():
                raise FileNotFoundError(
                    f"Phase 2 harness {hpath.name} missing; Task 1 requires it for the "
                    f"paired comparison")
            if verbose:
                print(f"  [harness] {name:<14} reusing Phase 2's {hpath.name}")
            continue
        if hpath.exists():
            if verbose:
                print(f"  [harness] {name:<14} cache hit {hpath.name}")
            continue
        if verbose:
            print(f"  [harness] {name:<14} building {hpath.name} ...")
        X = np.load(info["path"], mmap_mode="r")
        t0 = time.perf_counter()
        meta = ev.build_harness_cache(X, K=p3cfg.K_MAX,
                                      n_queries=info["n_queries"],
                                      n_pairs=info["n_pairs"], seed=0, out_path=hpath)
        if verbose:
            print(f"             done in {time.perf_counter() - t0:.1f}s -- {meta}")


# --------------------------------------------------------------------------------------
# Cell grid
# --------------------------------------------------------------------------------------

def build_cells(reg: dict) -> tuple[dict, dict, list[dict]]:
    """Task 1 + Task 2 cells. Returns (cells, groups, excluded)."""
    cells: dict[str, run.Cell] = {}
    groups: dict[str, set] = {}
    excluded: list[dict] = []
    d = p3cfg.D

    def add(method, dataset, n, r, L, seed, group):
        c = run.Cell(method, dataset, n, d, r, L, seed, p3cfg.CORPUS)
        k = c.key()
        cells[k] = c
        groups.setdefault(k, set()).add(group)

    # --- Task 1: r scaled with rank ----------------------------------------------------
    for ratio in p3cfg.T1_RATIOS:
        for rank in p3cfg.T1_RANKS:
            ds = p3cfg.T1_DATASET_OF_RANK[rank]
            r = ratio * rank
            if r > d:
                excluded.append({"task": "1", "reason": f"r={r} > d={d}",
                                "rank": rank, "ratio": ratio})
                continue
            for seed in p3cfg.SEEDS:
                for meth in ("jl", "tsvd", "pca"):
                    add(meth, ds, p3cfg.N_HEADLINE, r, None, seed, f"t1_ratio{ratio}")
                Lp = p3cfg.fd_primary_L(r, d)
                if Lp > r:
                    add("fd", ds, p3cfg.N_HEADLINE, r, Lp, seed, f"t1_ratio{ratio}")
                else:
                    excluded.append({"task": "1", "reason":
                                    f"FD primary L={Lp} <= r={r}", "rank": rank,
                                    "ratio": ratio})

    # --- Task 2: narrow-L sweep across n -----------------------------------------------
    for n in p3cfg.T2_N_VALUES:
        ds = f"realA_n{n}"
        for r in p3cfg.T2_R_VALUES:
            for mult in p3cfg.T2_L_MULTIPLIERS:
                L, valid, note = p3cfg.t2_L_for(r, mult, d)
                if not valid:
                    excluded.append({"task": "2", "reason": note, "n": n, "r": r,
                                    "multiplier": mult, "L": L})
                    continue
                for seed in p3cfg.SEEDS:
                    add("fd", ds, n, r, L, seed, "t2_narrowL")
            for meth in p3cfg.T2_BASELINE_METHODS:
                for seed in p3cfg.SEEDS:
                    add(meth, ds, n, r, None, seed, "t2_baseline")

    return cells, groups, excluded


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 3 Tasks 1 & 2 runner")
    ap.add_argument("--tag", default=p3cfg.PRIMARY_TAG)
    args = ap.parse_args()

    t_start = time.perf_counter()
    hr(f"PHASE 3 -- Tasks 1 & 2  (tag={args.tag})  [EXPLORATORY]")
    print("  Supplements Phase 2's locked results; does not replace them.")

    lock = RESULTS_DIR / f"phase3_config_{args.tag}.json"
    run.atomic_write_json(lock, p3cfg.config_snapshot())
    print(f"  [config] snapshot -> {lock.name}")

    n_workers, mem_info = p2.memory_guard()

    hr("[1/4] Datasets")
    reg = prepare_datasets()

    hr("[2/4] Ground truth (exact kNN over the full corpus, for the sampled queries)")
    prepare_harnesses(reg)

    os.environ["OMP_NUM_THREADS"] = str(p3cfg.THREADS_PER_WORKER)
    os.environ["MKL_NUM_THREADS"] = str(p3cfg.THREADS_PER_WORKER)
    os.environ["OPENBLAS_NUM_THREADS"] = str(p3cfg.THREADS_PER_WORKER)
    os.environ["NUMEXPR_NUM_THREADS"] = str(p3cfg.THREADS_PER_WORKER)

    hr("[3/4] Cell grid")
    cells, groups, excluded = build_cells(reg)
    by_group: dict[str, int] = {}
    for k, gs in groups.items():
        for g in gs:
            by_group[g] = by_group.get(g, 0) + 1
    print(f"  planned cells: {len(cells)}")
    print(f"  by group: {by_group}")
    if excluded:
        print(f"\n  EXCLUDED (flagged, not silently run): {len(excluded)}")
        for e in excluded:
            print(f"    {e}")
    else:
        print("  excluded cells: none (every L candidate satisfied L > r)")

    tasks = {}
    for k, cell in cells.items():
        info = reg[cell.dataset]
        tasks[k] = {"key": k, "method": cell.method, "dataset": cell.dataset,
                   "n": cell.n, "d": cell.d, "r": cell.r, "L": cell.L,
                   "seed": cell.seed, "corpus": cell.corpus,
                   "cell_group": "+".join(sorted(groups[k])),
                   "data_path": str(info["path"]), "data_shape": info["shape"],
                   "data_dtype": info["dtype"], "harness_path": str(info["harness"])}

    ckpt = run.Checkpoint(RESULTS_DIR / f"checkpoint_{args.tag}.jsonl")
    n_already = sum(1 for c in cells.values() if ckpt.has(c))
    print(f"  already completed (resume): {n_already}")

    hr(f"[4/4] Running -- {n_workers} workers x {p3cfg.THREADS_PER_WORKER} BLAS threads")
    pool_stats = p2.run_all(cells, tasks, ckpt, n_workers)

    records = ckpt.records()
    n_ok = sum(1 for r_ in records if r_.get("status") == "ok")
    n_failed = sum(1 for r_ in records if r_.get("status") == "failed")
    n_degen = sum(1 for r_ in records
                 if r_.get("status") == "ok" and r_.get("degenerate"))

    hr("Summary")
    print(f"  planned:     {len(cells)}")
    print(f"  executed:    {len(records)}")
    print(f"  successful:  {n_ok}")
    print(f"  failed:      {n_failed}")
    print(f"  degenerate:  {n_degen}")
    print(f"  excluded (L <= r or r > d): {len(excluded)}")
    print(f"  resumed at start: {n_already}")
    print(f"  pool attempts: {pool_stats['attempts']}, "
         f"pending after retries: {pool_stats['remaining_after_retries']}")
    if n_failed:
        for r_ in records:
            if r_.get("status") == "failed":
                print(f"    FAILED {r_['key']}: {r_.get('error')}")

    meta = {"config": p3cfg.config_snapshot(), "memory_guard": mem_info,
           "n_planned": len(cells), "n_executed": len(records), "n_ok": n_ok,
           "n_failed": n_failed, "n_degenerate": n_degen, "excluded": excluded,
           "by_group": by_group, "pool_stats": pool_stats,
           "elapsed_s": time.perf_counter() - t_start}
    run.consolidate(ckpt, RESULTS_DIR / f"results_{args.tag}.json", meta)
    run.atomic_write_json(RESULTS_DIR / f"phase3_summary_{args.tag}.json", meta)
    print(f"\n  total elapsed: {time.perf_counter() - t_start:.1f}s")
    return 0 if pool_stats["remaining_after_retries"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
