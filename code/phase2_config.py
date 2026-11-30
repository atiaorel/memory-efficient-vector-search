"""Phase 2 locked configuration.

Everything in this file is fixed BEFORE the primary grid runs and is not to be edited
after seeing results. If a rerun is needed after inspecting output, it must use a
different `--tag` and gets reported as exploratory, never substituted for the primary
numbers (see report/PHASE2.md, "no post-hoc tuning").

Design choices made here and why, so the reasoning is auditable rather than assumed:

- **r grid** reuses Phase 1's exactly ([16, 32, 64, 128, 256, 384]) for continuity with
  Stage A/B. r = 384 = d gives exact reconstruction for the batch methods (a known,
  reported degenerate point, not a bug) and yields no valid FD sketch size at all
  (see `methods.fd_candidate_L`, which requires L > r and caps L at d).

- **Primary FD sketch size** is fixed to **L = min(4r, d)**, the middle of Phase 1's
  three theory-guided candidates (2r, 4r, 8r). At L = 4r Liberty's bound is
  err <= ||X||_F^2 / (3r) -- tighter than 2r's 1/r, more sketch-size-efficient than
  8r's 1/(7r). This is the single FD configuration shown in every headline JL-vs-FD-vs-
  PCA figure and table; 2r and 8r appear only in the dedicated FD-sensitivity figure.
  This reuses Phase 1's exact L-candidate rule (`fd_candidate_L`) rather than inventing
  a new one.

- **Seeds**: 3, reused from Phase 1 (Stage A used the same). Not added to or removed
  after seeing results.

- **Dataset C rank sweep**: {10, 50, 150} at the noise scale Stage A calibrated
  (sigma = 1.0, knee ratio 5.71 at rank 50). n, d, noise, seeds, and the query-generation
  procedure are held fixed across the sweep; only `rank` varies, per the requirement
  that this be a controlled comparison. rank = 50 is exactly the headline Dataset C
  used in the base grid, so it is not regenerated -- the sweep re-uses those cells and
  only adds rank = 10 and rank = 150. The sweep runs at a single representative
  r = 128 (Stage B's representative value) across all four methods, to bound cost; a
  6-way r sweep per rank level was judged not worth 6x the compute for a figure whose
  claim is about the *trend across rank*, not about r.

- **FD sensitivity sweep** (L in {2r, 4r, 8r}) runs on Dataset A (real embeddings)
  only, at full n = 50,000, across the whole r grid and all seeds. Restricting the
  L-sensitivity question to one dataset (rather than all three) was a deliberate cost
  cut: the scientific question -- does more sketch buy retrieval quality, and where do
  the returns flatten -- does not need re-asking on synthetic controls whose behaviour
  Phase 1 already characterised. This restriction is a Phase 2 scoping decision, not
  a Phase 1 rule, and is stated here so it is visible before results exist.

- **Degeneracy** is defined exactly as specified: `degenerate = (2*L >= n)`. This is a
  property of the *cell's parameters*, computed before the cell runs, not inferred from
  what the sketch happened to do -- so it can't be affected by anything the run
  observes. At n = 50,000 no FD cell in this grid is degenerate by this definition; the
  field is still recorded on every FD row for transparency and because a --n override
  for a small-scale illustration run would make it fire again.

- **Worker / memory configuration**: 4 worker processes (hardware has 10 physical / 16
  logical cores; not scaled to core count because RAM, not CPU, is the binding
  constraint here), 2 BLAS threads each (4 x 2 = 8, leaving headroom on 16 logical
  processors), per-worker memory budget 0.6 GB (covers a full float64 copy of the
  50,000 x 384 corpus that PCA/TruncatedSVD each materialise -- ~146 MB -- plus
  sklearn's randomized-SVD working buffers and Python/NumPy baseline overhead), with a
  1 GB reserve held back from the guard's availability check.
"""

from __future__ import annotations

N_HEADLINE = 50_000
CORPUS = "wikipedia"
EVAL_SEED = 0                       # query sampling / ground-truth seed, fixed per dataset

R_GRID = [16, 32, 64, 128, 256, 384]
SEEDS = [0, 1, 2]

K_LIST = (1, 5, 10)                 # Recall@1, @5, @10, all derived from one K=10 exact kNN
K_MAX = max(K_LIST)

FD_L_MULTIPLIERS = (2, 4, 8)        # Phase 1's rule, reused verbatim
FD_PRIMARY_MULTIPLIER = 4           # LOCKED primary: L = min(4r, d)

LOWRANK_NOISE = 1.0                 # Stage A's calibrated sigma (knee ratio 5.71 @ rank 50)
LOWRANK_RANK_HEADLINE = 50          # the "lowrank" dataset in the base 3-dataset grid
LOWRANK_RANK_SWEEP = [10, 50, 150]  # >= 3 levels; 50 reuses the headline cells, no rebuild
LOWRANK_SWEEP_R = 128               # representative r for the intrinsic-dimension figure
LOWRANK_MIN_KNEE_RATIO = 5.0        # Stage A's acceptance floor, reused

FD_SENSITIVITY_DATASET = "real"     # L-sweep restricted to Dataset A; see module docstring

N_QUERIES = 2000                    # Stage B's query count
N_PAIRS = 200_000                   # Stage B's distortion-pair sample size

# ---- parallel runner ----
N_WORKERS_REQUESTED = 4
THREADS_PER_WORKER = 2
PER_WORKER_MEM_BUDGET_GB = 0.6
MIN_FREE_RAM_RESERVE_GB = 1.0
POOL_MAX_RETRIES = 3                # fresh-pool retries after a BrokenProcessPool

BASE_DATASETS = ["real", "gaussian", "lowrank"]
METHODS = ["jl", "fd", "tsvd", "pca"]

PRIMARY_TAG = "phase2"              # the locked run's checkpoint tag


def fd_primary_L(r: int, d: int) -> int:
    """The single FD configuration used in headline figures/tables."""
    return min(FD_PRIMARY_MULTIPLIER * r, d)


def config_snapshot() -> dict:
    """Every knob above, as a plain dict, for writing a lock file alongside the run."""
    return {
        "n_headline": N_HEADLINE, "corpus": CORPUS, "eval_seed": EVAL_SEED,
        "r_grid": R_GRID, "seeds": SEEDS, "k_list": list(K_LIST),
        "fd_l_multipliers": list(FD_L_MULTIPLIERS),
        "fd_primary_multiplier": FD_PRIMARY_MULTIPLIER,
        "lowrank_noise": LOWRANK_NOISE,
        "lowrank_rank_headline": LOWRANK_RANK_HEADLINE,
        "lowrank_rank_sweep": LOWRANK_RANK_SWEEP,
        "lowrank_sweep_r": LOWRANK_SWEEP_R,
        "lowrank_min_knee_ratio": LOWRANK_MIN_KNEE_RATIO,
        "fd_sensitivity_dataset": FD_SENSITIVITY_DATASET,
        "n_queries": N_QUERIES, "n_pairs": N_PAIRS,
        "n_workers_requested": N_WORKERS_REQUESTED,
        "threads_per_worker": THREADS_PER_WORKER,
        "per_worker_mem_budget_gb": PER_WORKER_MEM_BUDGET_GB,
        "min_free_ram_reserve_gb": MIN_FREE_RAM_RESERVE_GB,
        "base_datasets": BASE_DATASETS, "methods": METHODS,
        "primary_tag": PRIMARY_TAG,
    }
