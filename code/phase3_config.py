"""Phase 3 configuration -- mechanism analysis and targeted corrections.

STATUS: **EXPLORATORY.** Every parameter here was chosen *after* seeing Phase 2's
results, by design -- Phase 3 exists to close questions Phase 2 raised. Nothing in this
phase replaces or amends Phase 2's locked primary results; it supplements them. Where a
Phase 3 number sits beside a Phase 2 number, the Phase 2 one is the primary and the
Phase 3 one is labelled as the exploratory correction.

The anti-refactoring shield for this phase: `methods.py`, `evaluation.py`, and `data.py`
are READ-ONLY. Phase 3 imports and calls them, and adds nothing to them. All new logic
lives in `phase3_*.py`.

Task 1 -- Dataset C correction
    Phase 2 swept intrinsic rank in {10, 50, 150} at a FIXED r=128, so the provisioning
    ratio r/rank swung from 0.85 (under-provisioned) to 12.8 (hugely over-provisioned).
    That confounds "intrinsic rank changed" with "how generously r covers the rank
    changed". Here r scales WITH rank so the ratio is held constant and rank is
    genuinely the only variable.

    Two ratios are run, not one: r = 1*rank and r = 2*rank. A single ratio would leave
    the result vulnerable to being an artifact of that particular choice; if both
    ratios show the same trend, the trend is a property of rank, not of the ratio.

    n, d, noise scale (sigma=1.0), seeds, and the query set / ground truth are the
    SAME objects Phase 2 used -- the exact same cached harness files -- so Phase 2's
    fixed-r cells and Phase 3's scaled-r cells are paired, not merely comparable.

Task 2 -- where does FD's sketch-size sensitivity live?
    Phase 2 found the Recall@10 spread across L collapsed from 0.076 (n=400, Phase 1)
    to 0.0001 (n=50,000). Hypothesis under test: at large n even L=2r has absorbed
    enough updates to converge, so sensitivity only reappears as L approaches r from
    above. So: sweep L/r down to 1.25 (much closer to r than Phase 2's minimum of 2.0),
    at three n spanning a 25x range, to locate the threshold and see how it moves.

    Liberty's bound needs L > r strictly. L is computed as round(mult*r), capped at d,
    and any cell with L <= r is FLAGGED AND EXCLUDED rather than silently run -- at
    these values none should trigger, but the guard is explicit.

Task 3 -- why is FD nearly identical to PCA?
    Pure analysis, no new retrieval cells: it reuses Phase 2's already-measured recall
    and computes the *subspaces* the methods learn. FD is deterministic (`fd_reduce`
    accepts a seed but never uses it -- which is why every FD entry in Phase 2's tables
    reads +/- 0.0000), so its sketch is built once per L rather than once per seed.
"""

from __future__ import annotations

# ---- shared ----
N_HEADLINE = 50_000
CORPUS = "wikipedia"
D = 384
SEEDS = [0, 1, 2]
K_LIST = (1, 5, 10)
K_MAX = 10
PRIMARY_TAG = "phase3"

# ---- Task 1: Dataset C correction ----
T1_RANKS = [10, 50, 150]
T1_RATIOS = [1, 2]            # r = ratio * rank
T1_NOISE = 1.0                # Phase 1's calibrated sigma; held fixed across ranks
T1_PHASE2_FIXED_R = 128       # the confounded value, for side-by-side reporting

# Maps a Dataset C rank level onto the dataset name / cached files Phase 2 already
# built, so Task 1 reuses Phase 2's exact corpus AND its exact query set + ground truth.
T1_DATASET_OF_RANK = {10: "lowrank_r10", 50: "lowrank", 150: "lowrank_r150"}

# ---- Task 2: narrow-L sensitivity ----
T2_R_VALUES = [32, 64]
T2_N_VALUES = [2_000, 10_000, 50_000]
T2_L_MULTIPLIERS = [1.25, 1.5, 2.0, 4.0, 8.0]
T2_N_QUERIES = 1_000          # held CONSTANT across n, so query count is not a
                              # second moving part in the n-sweep (Phase 2 used 2000;
                              # absolute recall therefore differs slightly, but the
                              # quantity of interest is the spread ACROSS L within n)
T2_N_PAIRS = 100_000
T2_BASELINE_METHODS = ["jl", "tsvd", "pca"]

# ---- Task 3: subspace mechanism ----
T3_R_GRID = [16, 32, 64, 128, 256]
T3_DATASETS = ["real", "gaussian"]   # A, and B as the no-structure contrast
T3_TOP_K_REFERENCE = 64              # how many PCA eigenvectors define "rogue" directions
T3_REPRESENTATIVE_R = 64             # r for the per-direction curve

# ---- parallel runner (same conventions as Phase 2) ----
N_WORKERS_REQUESTED = 4
THREADS_PER_WORKER = 2
PER_WORKER_MEM_BUDGET_GB = 0.6
MIN_FREE_RAM_RESERVE_GB = 1.0


def fd_primary_L(r: int, d: int = D) -> int:
    """Phase 2's locked primary sketch size, reused unchanged: L = min(4r, d)."""
    return min(4 * r, d)


def t2_L_for(r: int, mult: float, d: int = D) -> tuple[int, bool, str]:
    """L for a (r, multiplier), with the Liberty-bound guard.

    Returns (L, valid, note). `valid` is False when L <= r, which makes Liberty's
    bound vacuous -- such cells are excluded from the run and reported as excluded.
    """
    raw = int(round(mult * r))
    L = min(raw, d)
    capped = L < raw
    if L <= r:
        return L, False, f"L={L} <= r={r}: Liberty bound vacuous, cell excluded"
    note = f"capped at d={d} (requested {raw} = {mult:g}r, effective {L/r:.2f}r)" if capped else ""
    return L, True, note


def config_snapshot() -> dict:
    return {
        "status": "EXPLORATORY -- supplements, does not replace, Phase 2 locked results",
        "n_headline": N_HEADLINE, "corpus": CORPUS, "d": D, "seeds": SEEDS,
        "k_list": list(K_LIST),
        "t1_ranks": T1_RANKS, "t1_ratios": T1_RATIOS, "t1_noise": T1_NOISE,
        "t1_phase2_fixed_r": T1_PHASE2_FIXED_R,
        "t2_r_values": T2_R_VALUES, "t2_n_values": T2_N_VALUES,
        "t2_l_multipliers": T2_L_MULTIPLIERS, "t2_n_queries": T2_N_QUERIES,
        "t2_n_pairs": T2_N_PAIRS,
        "t3_r_grid": T3_R_GRID, "t3_datasets": T3_DATASETS,
        "t3_top_k_reference": T3_TOP_K_REFERENCE,
        "t3_representative_r": T3_REPRESENTATIVE_R,
        "n_workers_requested": N_WORKERS_REQUESTED,
        "threads_per_worker": THREADS_PER_WORKER,
    }
