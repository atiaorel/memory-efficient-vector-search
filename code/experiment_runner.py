"""Checkpointed grid runner over (method x dataset x r x L x seed).

Checkpointing is not an add-on here. Every completed cell is appended to a JSONL file
and flushed to disk immediately, before the next cell starts. A crash at 90% of a
multi-hour run loses at most the cell that was in flight. Re-running the same grid
reads the JSONL, skips every cell already present, and continues -- so resume is
idempotent and needs no separate bookkeeping.

JSONL rather than a rewritten JSON blob on purpose: appending a line is atomic enough
that a kill -9 mid-write costs one truncated trailing line, which the loader discards,
instead of corrupting the whole file.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data as data_mod            # noqa: E402
import evaluation as ev            # noqa: E402
import methods as m                # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# --------------------------------------------------------------------------------------
# Cells
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Cell:
    method: str
    dataset: str
    n: int
    d: int
    r: int
    L: int | None
    seed: int
    corpus: str

    def key(self) -> str:
        return (f"{self.corpus}|{self.dataset}|n{self.n}|d{self.d}|"
                f"{self.method}|r{self.r}|L{self.L}|s{self.seed}")


# --------------------------------------------------------------------------------------
# Checkpoint store
# --------------------------------------------------------------------------------------

class Checkpoint:
    """Append-only JSONL of completed cells, with idempotent resume."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        bad = 0
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    bad += 1          # truncated trailing line from a hard kill
                    continue
                self.done[rec["key"]] = rec
        if bad:
            print(f"  [checkpoint] discarded {bad} truncated line(s)")

    def has(self, cell: Cell) -> bool:
        return cell.key() in self.done

    def append(self, record: dict) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=_json_safe) + "\n")
            fh.flush()
            os.fsync(fh.fileno())     # survive a power-off, not just a process kill
        self.done[record["key"]] = record

    def records(self) -> list[dict]:
        return list(self.done.values())


def atomic_write_json(path: Path, payload: dict) -> Path:
    """Write JSON via a temp file + os.replace, so a crash mid-write can't corrupt
    the previous good copy.

    Used for the *consolidated* summary (a single full-file rewrite each time it is
    called) -- unlike the per-cell checkpoint, which is append-only and already safe
    because each append is a single fsync'd line (a truncated trailing line from a
    hard kill is detected and discarded on load, per Checkpoint._load). A full
    rewrite has no such self-repair, so it gets the temp-file-then-replace treatment
    instead: write to `path.tmp`, fsync, then `os.replace` -- an atomic rename on both
    POSIX and Windows NTFS, so any reader only ever sees the fully-old or fully-new
    file, never a half-written one.
    """
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_json_safe)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def _json_safe(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# --------------------------------------------------------------------------------------
# Grid construction
# --------------------------------------------------------------------------------------

def build_cells(methods: list[str], datasets: list[str], r_grid: list[int],
                seeds: list[int], n: int, d: int, corpus: str,
                L_multipliers=(2, 4, 8)) -> list[Cell]:
    """Expand the grid. FD gets its theory-guided L candidates; others get L=None."""
    cells: list[Cell] = []
    for ds in datasets:
        for meth in methods:
            for r in r_grid:
                if r > d:
                    continue
                Ls = (m.fd_candidate_L(r, d, L_multipliers) if meth == "fd" else [None])
                for L in Ls:
                    for seed in seeds:
                        cells.append(Cell(meth, ds, n, d, r, L, seed, corpus))
    return cells


# --------------------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------------------

def run_grid(cells: list[Cell], datasets: dict[str, np.ndarray],
             checkpoint: Checkpoint, K: int = 10, n_queries: int = 1000,
             n_pairs: int | None = None, eval_seed: int = 0,
             crash_after: int | None = None, verbose: bool = True,
             mmap_sources: dict[str, object] | None = None) -> list[dict]:
    """Run every cell not already in the checkpoint, writing each result immediately.

    `mmap_sources` optionally maps a dataset name to a memory-mapped view of the same
    matrix. When present, FD streams from it, so its bounded-memory claim is exercised
    for real rather than asserted over an already-resident array.

    `crash_after` simulates a hard failure after N freshly-computed cells; it is how
    Stage A check 5 verifies resume without needing an external kill.
    """
    pending = [c for c in cells if not checkpoint.has(c)]
    if verbose:
        skipped = len(cells) - len(pending)
        print(f"\n[runner] {len(cells)} cells total | {skipped} already done "
              f"(skipping) | {len(pending)} to run")

    harnesses: dict[str, tuple[ev.RecallHarness, ev.DistortionHarness]] = {}
    completed = 0

    for idx, cell in enumerate(pending, 1):
        X = datasets[cell.dataset]

        if cell.dataset not in harnesses:
            if verbose:
                print(f"  [harness] building ground truth for {cell.dataset} "
                      f"(n={X.shape[0]}, K={K}, queries={n_queries}) ...")
            t0 = time.perf_counter()
            rh = ev.RecallHarness(X, K=K, n_queries=n_queries, seed=eval_seed)
            dh = ev.DistortionHarness(X, n_pairs=n_pairs, seed=eval_seed)
            harnesses[cell.dataset] = (rh, dh)
            if verbose:
                print(f"  [harness] done in {time.perf_counter() - t0:.1f}s "
                      f"| pairs: {dh.mode}")
        rh, dh = harnesses[cell.dataset]

        src = X
        if mmap_sources and cell.method == "fd" and cell.dataset in mmap_sources:
            src = mmap_sources[cell.dataset]

        kwargs = {"seed": cell.seed}
        if cell.L is not None:
            kwargs["L"] = cell.L

        t0 = time.perf_counter()
        res = m.reduce(cell.method, src, cell.r, **kwargs)
        recall = rh.score(res.Y)
        dist = dh.score(res.Y)
        eval_time = time.perf_counter() - t0 - res.wall_time_s

        record = {
            "key": cell.key(),
            **asdict(cell),
            **res.summary(),
            "recall_at_k": recall,
            "K": K,
            "n_queries": len(rh.query_ids),
            "distortion_p95": dist["p95"],
            "distortion_mean": dist["mean"],
            "distortion_median": dist["median"],
            "distortion_max": dist["max"],
            "distortion_pairs_mode": dh.mode,
            "distortion_pairs_used": dist["n_pairs_used"],
            "eval_time_s": eval_time,
            "timestamp": time.time(),
        }
        del res
        checkpoint.append(record)
        completed += 1

        if verbose:
            print(f"  [{idx}/{len(pending)}] {cell.key()}  "
                  f"recall@{K}={recall:.4f}  dist_p95={dist['p95']:.4f}  "
                  f"t={record['wall_time_s']:.3f}s  mem={record['algo_state_mb']:.1f}MB")

        if crash_after is not None and completed >= crash_after:
            print(f"\n[runner] SIMULATED CRASH after {completed} fresh cells "
                  f"(checkpoint holds {len(checkpoint.done)} records)")
            os._exit(17)

    return checkpoint.records()


def environment() -> dict:
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }


def consolidate(checkpoint: Checkpoint, out_path: Path, meta: dict | None = None) -> Path:
    """Write the checkpoint's contents out as one consolidated JSON, atomically."""
    payload = {
        "environment": environment(),
        "meta": meta or {},
        "n_records": len(checkpoint.done),
        "records": checkpoint.records(),
    }
    return atomic_write_json(out_path, payload)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Checkpointed DR experiment grid runner")
    p.add_argument("--tag", default="adhoc", help="checkpoint file tag")
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--corpus", default="20ng", choices=sorted(data_mod.CORPORA))
    p.add_argument("--methods", nargs="+", default=["jl", "fd", "tsvd", "pca"])
    p.add_argument("--datasets", nargs="+", default=["real", "gaussian", "lowrank"])
    p.add_argument("--r", nargs="+", type=int, default=[32, 64, 128])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--K", type=int, default=10)
    p.add_argument("--queries", type=int, default=1000)
    p.add_argument("--pairs", type=int, default=None,
                   help="pairs for distortion; omit for all-pairs when affordable")
    p.add_argument("--lowrank-noise", type=float, default=None)
    p.add_argument("--lowrank-rank", type=int, default=data_mod.DEFAULT_LOWRANK_RANK)
    p.add_argument("--crash-after", type=int, default=None,
                   help="simulate a hard crash after N fresh cells (resume test)")
    args = p.parse_args()

    print(f"=== grid runner: tag={args.tag} n={args.n} corpus={args.corpus} ===")
    datasets, meta = data_mod.build_all(
        args.n, corpus=args.corpus, seed=0,
        lowrank_rank=args.lowrank_rank, lowrank_noise=args.lowrank_noise)
    d = meta["d"]

    cells = build_cells(args.methods, args.datasets, args.r, args.seeds,
                        args.n, d, args.corpus)
    ckpt = Checkpoint(RESULTS_DIR / f"checkpoint_{args.tag}.jsonl")
    run_grid(cells, datasets, ckpt, K=args.K, n_queries=args.queries,
             n_pairs=args.pairs, crash_after=args.crash_after)
    out = consolidate(ckpt, RESULTS_DIR / f"results_{args.tag}.json", meta)
    print(f"\n[runner] consolidated -> {out}")


if __name__ == "__main__":
    main()
