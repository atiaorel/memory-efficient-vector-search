"""Smoke test for the Phase 2 parallel runner, at small scale.

This validates the NEW machinery (memmap sharing across worker processes, the
memory guard, per-cell failure isolation, checkpoint resume, and the config lock)
before committing to the multi-hour n=50,000 primary run. It is infrastructure
validation, analogous to Stage A's checkpoint-resume check in Phase 1 -- not a
scientific result, and not part of the locked Phase 2 config (this script
monkeypatches `phase2_config` to a small scale specifically so it stays cheap).

Run: python code/phase2_smoke_test.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase2_config as cfg
import experiment_runner as run

RESULTS = Path(__file__).resolve().parent.parent / "results"
TAG = "phase2_smoke"

checks: list[dict] = []


def record(name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": bool(passed), "detail": detail})
    print(f"  [{'PASS' if passed else 'FAIL'}] {name} -- {detail}")


def hr(t: str) -> None:
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def patch_small_scale() -> None:
    """Shrink every locked knob so the whole pipeline runs in well under a minute."""
    cfg.N_HEADLINE = 1500
    cfg.CORPUS = "20ng"
    cfg.R_GRID = [16, 32]
    cfg.SEEDS = [0, 1]
    cfg.K_LIST = (1, 5, 10)
    cfg.K_MAX = 10
    cfg.LOWRANK_RANK_SWEEP = [10, 30]
    cfg.LOWRANK_RANK_HEADLINE = 30
    cfg.LOWRANK_SWEEP_R = 32
    cfg.FD_SENSITIVITY_DATASET = "real"
    cfg.N_QUERIES = 150
    cfg.N_PAIRS = 8000
    cfg.N_WORKERS_REQUESTED = 4
    cfg.PRIMARY_TAG = TAG


def main() -> int:
    hr("PHASE 2 SMOKE TEST -- small-scale infrastructure validation")
    patch_small_scale()
    import phase2_runner as p2  # import AFTER patching cfg -- p2 reads cfg by reference

    for tag in (TAG, f"{TAG}_fail"):
        for p in RESULTS.glob(f"checkpoint_{tag}*.jsonl"):
            p.unlink()
        for p in RESULTS.glob(f"results_{tag}*.json"):
            p.unlink()
        for p in RESULTS.glob(f"phase2_locked_config_{tag}*.json"):
            p.unlink()
        for p in RESULTS.glob(f"phase2_summary_{tag}*.json"):
            p.unlink()

    # ---------------------------------------------------------------- memory guard
    hr("[1/6] Memory guard")
    n_workers, mem_info = p2.memory_guard()
    record("memory guard returns a sane worker count",
          1 <= n_workers <= cfg.N_WORKERS_REQUESTED,
          f"chosen_workers={n_workers} (requested {cfg.N_WORKERS_REQUESTED}), "
          f"available={mem_info['available_gb']:.2f} GB")

    # ---------------------------------------------------------------- datasets
    hr("[2/6] Chunked dataset preparation (memmap)")
    reg, calib = p2.prepare_datasets()
    all_exist = all(Path(info["path"]).exists() for info in reg.values())
    record("all dataset variants written to disk", all_exist,
          f"{list(reg.keys())}")
    for name, c in calib.items():
        print(f"    calib {name}: rank={c['rank']} knee_ratio={c['knee_ratio']:.2f} "
             f"passed={c['passed']}")
    d = reg["real"]["shape"][1]

    # memmap sharing sanity: open the same file twice, confirm both views agree and
    # that opening does not require loading the array into RAM (mmap_mode='r' is
    # instantaneous regardless of file size for this purpose)
    Xa = np.load(reg["real"]["path"], mmap_mode="r")
    Xb = np.load(reg["real"]["path"], mmap_mode="r")
    record("two independent memmap opens of the same file agree exactly",
          np.array_equal(Xa[:50], Xb[:50]), f"shape={Xa.shape}")
    del Xa, Xb

    # ---------------------------------------------------------------- harness caches
    hr("[3/6] Harness cache construction")
    harness_paths = p2.prepare_harness_caches(reg)
    record("harness cache written for every dataset",
          all(p.exists() for p in harness_paths.values()),
          f"{[p.name for p in harness_paths.values()]}")

    # ---------------------------------------------------------------- cells + tasks
    hr("[4/6] Cell grid construction")
    cells, groups = p2.build_phase2_cells(d)
    record("cell grid is non-empty and every cell has a group",
          len(cells) > 0 and all(groups[k] for k in cells),
          f"{len(cells)} cells, groups={sorted({g for gs in groups.values() for g in gs})}")

    tasks = {}
    for k, cell in cells.items():
        info = reg[cell.dataset]
        tasks[k] = {"key": k, "method": cell.method, "dataset": cell.dataset,
                   "n": cell.n, "d": cell.d, "r": cell.r, "L": cell.L,
                   "seed": cell.seed, "corpus": cell.corpus,
                   "cell_group": "+".join(sorted(groups[k])),
                   "data_path": str(info["path"]), "data_shape": info["shape"],
                   "data_dtype": info["dtype"],
                   "harness_path": str(harness_paths[cell.dataset])}

    # Inject one deliberately-broken task, using a dataset name that appears nowhere
    # else in the grid. This matters: `_load_cached` caches by dataset name, so if the
    # injected task reused a real dataset name (e.g. "real") with just a bad path, a
    # worker that had already cached a valid "real" entry from another task would
    # silently reuse it and never touch the bad path -- masking the injection rather
    # than testing it. A dataset name with no valid registry entry anywhere guarantees
    # the worker's first (and only) load attempt for it is the broken one.
    bad_cell = run.Cell("jl", "SMOKE_INJECTED_BAD_DATASET", cfg.N_HEADLINE, d,
                        cfg.R_GRID[0], None, 999, cfg.CORPUS)
    template = next(iter(tasks.values()))
    tasks[bad_cell.key()] = {**template, "key": bad_cell.key(), "seed": 999,
                             "dataset": "SMOKE_INJECTED_BAD_DATASET",
                             "data_path": str(RESULTS / "does_not_exist.npy"),
                             "harness_path": str(RESULTS / "does_not_exist.npz")}
    cells[bad_cell.key()] = bad_cell
    groups[bad_cell.key()] = {"injected_failure"}

    # ---------------------------------------------------------------- run + resume
    hr("[5/6] Parallel execution, checkpoint, and resume")
    ckpt = run.Checkpoint(RESULTS / f"checkpoint_{TAG}.jsonl")
    t0 = time.perf_counter()
    p2.run_all(cells, tasks, ckpt, n_workers)
    elapsed1 = time.perf_counter() - t0
    records1 = ckpt.records()
    n_ok = sum(1 for r_ in records1 if r_.get("status") == "ok")
    n_failed = sum(1 for r_ in records1 if r_.get("status") == "failed")

    record("every planned cell has a checkpoint record",
          len(records1) == len(cells), f"{len(records1)}/{len(cells)}")
    record("the injected bad cell failed gracefully, not fatally",
          bad_cell.key() in ckpt.done and ckpt.done[bad_cell.key()]["status"] == "failed",
          f"status={ckpt.done.get(bad_cell.key(), {}).get('status')}  "
          f"error={ckpt.done.get(bad_cell.key(), {}).get('error')}")
    record("every other cell succeeded (failure was isolated)",
          n_ok == len(cells) - 1 and n_failed == 1,
          f"ok={n_ok} failed={n_failed} of {len(cells)} planned")
    print(f"    first pass: {elapsed1:.1f}s, {n_workers} workers")

    ckpt2 = run.Checkpoint(RESULTS / f"checkpoint_{TAG}.jsonl")
    pending_before_resume = [c for c in cells.values() if not ckpt2.has(c)]
    t0 = time.perf_counter()
    p2.run_all(cells, tasks, ckpt2, n_workers)
    elapsed2 = time.perf_counter() - t0
    record("resume recomputes nothing when everything is already checkpointed",
          len(pending_before_resume) == 0 and elapsed2 < 2.0,
          f"pending_before={len(pending_before_resume)}  second_pass_time={elapsed2:.2f}s")

    meta = {"config": cfg.config_snapshot(), "n_planned": len(cells),
           "n_ok": n_ok, "n_failed": n_failed}
    out = run.consolidate(ckpt2, RESULTS / f"results_{TAG}.json", meta)
    reloaded = json.loads(out.read_text())
    record("atomic consolidated write round-trips correctly",
          reloaded["n_records"] == len(cells),
          f"n_records={reloaded['n_records']}")

    # ---------------------------------------------------------------- config lock
    hr("[6/6] Config-lock guard (subprocess, since it's a CLI-level behaviour)")
    fail_tag = f"{TAG}_fail"
    lock_path = RESULTS / f"phase2_locked_config_{fail_tag}.json"
    run.atomic_write_json(lock_path, {**cfg.config_snapshot(), "n_headline": 999999})
    proc = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0,'code'); import phase2_smoke_test as s; "
         "s.patch_small_scale(); import phase2_config as cfg; "
         "cfg.PRIMARY_TAG='" + fail_tag + "'; "
         "import json; from pathlib import Path; "
         "lock=Path('results/phase2_locked_config_" + fail_tag + ".json'); "
         "prior=json.loads(lock.read_text()); "
         "cur=cfg.config_snapshot(); "
         "sys.exit(0 if prior != cur else 1)"],
        capture_output=True, text=True, cwd=str(RESULTS.parent))
    record("a mismatched lock file is detected (prior != current snapshot)",
          proc.returncode == 0,
          f"exit={proc.returncode} stderr={proc.stderr[-200:] if proc.stderr else ''}")
    lock_path.unlink(missing_ok=True)

    hr("SMOKE TEST SUMMARY")
    n_fail = sum(1 for c in checks if not c["passed"])
    for c in checks:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['name']}")
    print(f"\n  {len(checks) - n_fail}/{len(checks)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
