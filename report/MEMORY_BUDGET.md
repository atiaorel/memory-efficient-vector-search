# Memory-budget feasibility

**Scope.** This section answers the reviewer's request to "ensure a fair comparison under
the same memory budget / dimensionality where possible." It is an analysis of results
already in `results/`, not a new experiment: no cells were run, and `methods.py`,
`evaluation.py` and `data.py` were treated as read-only, as in Phase 3. All derivations
are in `code/memory_budget.py`. Units are MiB (2^20 bytes) throughout, matching the
`_mb()` helper in `methods.py`; every method works in float64.

## The dimensionality half is already covered

Every headline comparison in Phases 2 and 3 held the reduced dimension `r` fixed across
methods. Phase 2's grid swept r in {16, 32, 64, 128, 256, 384} and evaluated JL, FD,
TruncatedSVD and PCA at each value against a shared query set and a shared exact ground
truth per (dataset, seed) — a paired comparison, not independently resampled per method.
FD's sketch size `L` is a separate parameter and was swept separately (Phase 2 at
L/r in {2, 4, 8}, Phase 3 down to L/r = 1.25) precisely so that it never contaminated the
fixed-`r` comparison. So the "same dimensionality" condition holds by construction, and
nothing further is needed for it.

## Why a memory-budget trade-off curve would be the wrong framing

The natural-looking next step — sweep a memory budget and plot the recall each method
achieves within it — does not survive contact with the numbers. At n = 50,000, batch
PCA's working memory is **146.86 MiB, of which 146.48 MiB (99.7%) is the dataset held
resident**; only 0.38 MiB is the r-dependent basis. Across the entire r grid, a 24×
change in r, PCA's footprint moves from 146.53 to 147.61 MiB — a **0.7% change**:

| method | smallest floor on the grid | largest floor on the grid | range over the r grid |
|---|---:|---:|---:|
| JL | 0.047 MiB (r=16) | 1.125 MiB (r=384) | 24.0× |
| FD (primary L = min(4r, d)) | 0.422 MiB (r=16) | 3.000 MiB (r=256) | 7.1× |
| batch PCA / TruncatedSVD | 146.531 MiB (r=16) | 147.609 MiB (r=384) | **1.01×** |

So lowering PCA's memory budget does not buy "PCA at a smaller `r`". Below roughly
146.5 MiB there is no `r` at which batch PCA runs at all — the constraint binds on
dataset residency, which `r` does not touch. A smooth curve through that region would
imply a graceful degradation that does not exist; the honest object is a **boundary**.

## The feasibility boundary

![Memory-budget feasibility](../figures/memory_budget_feasibility.png)

Peak working memory decomposes into two buckets, a distinction already recorded in
Phase 1 Stage B and Phase 2 and reused unchanged here:

**Streaming working memory** — what the algorithm must hold while processing the stream,
excluding the n × r output array that every method produces identically. This is the
quantity the budget constrains.

| method | L | streaming floor | as run (incl. 12.0 MiB chunk buffer) | recall@10 (Dataset A, r=128) | wall time |
|---|---:|---:|---:|---:|---:|
| JL | — | **0.375** MiB | 12.375 MiB | 0.4472 | 0.36 s |
| FD | 384 | **2.625** MiB | 14.625 MiB | **0.6636** | 24.79 s |
| FD | 256 | **1.875** MiB | 13.875 MiB | 0.6637 | 21.04 s |
| TruncatedSVD | — | **146.859** MiB | 146.859 MiB | 0.6615 | 8.68 s |
| PCA | — | **146.859** MiB | 146.859 MiB | 0.6624 | 4.99 s |

JL holds a d × r projection matrix; FD holds a 2L × d sketch (1.50 MiB at L=256, matching
Phase 1's measurement, 2.25 MiB at Phase 2's primary L=384) plus the d × r basis it
extracts from it; PCA and TruncatedSVD hold the full n × d matrix. The "floor" column
drops the streaming chunk buffer (4096 × 384 × 8 B = 12.0 MiB as run), which Phase 1
flagged as a tunable of the I/O loop rather than a property of the algorithm — at
chunk = 1 row it is 3 KiB. The as-run column reproduces the recorded `algo_state_mb` from
`results/results_phase2.json` **exactly**, to 0.000000 MiB, which is the cross-check that
the analytic model used here is the same one the runs recorded.

**Corpus storage** — paid regardless of which method is used, and therefore not part of
the comparison: the cached embeddings at rest (73.24 MiB as float32 on disk; 146.48 MiB
if materialised as float64), the one-off exact ground-truth harness (4.67 MiB per dataset,
built once via `np.load(..., mmap_mode="r")` and shared across every method/r/L/seed
cell), and the n × r reduced output (48.83 MiB at r = 128, identical for all four methods).
Note that FD and the ground-truth builder both touch the corpus only in bounded chunks
through a memmap; PCA is the only method that requires all of it resident simultaneously.

### Thresholds

At n = 50,000, d = 384, r = 128, four regimes:

| budget | feasible | best Recall@10 |
|---|---|---:|
| < 0.375 MiB | none (at this r) | — |
| 0.375 – 2.625 MiB | JL only | 0.4472 |
| **2.625 – 146.859 MiB** | **JL + FD** | **0.6636** |
| ≥ 146.859 MiB | JL + FD + PCA/TSVD | 0.6624 (PCA), 0.6636 (FD) |

The middle band is the result. It spans a **56× range of memory budgets in which FD
attains PCA-level retrieval quality and batch PCA cannot run at any `r`** — and FD's
recall there (0.6636) is not a degraded fallback but 0.0012 *above* PCA's (0.6624),
inside the seed-to-seed noise band, consistent with Phase 3's finding that FD recovers
essentially the exact principal subspace (overlap 1.0000 with the exact uncentred
eigenbasis at r ≥ 32). Crossing the 146.859 MiB threshold buys no recall at all; it buys
only wall-clock time (PCA 4.99 s vs FD 24.79 s). Note also that FD's threshold could be
lowered further at no measured cost: L = 256 gives a 1.875 MiB floor and Recall@10 of
0.6637, and Phase 3 found FD within ~1.2% of PCA at L/r = 2 generally.

### Why the boundary widens with n

FD's floor is 8(2Ld + dr) bytes — a function of `L`, `r` and `d` only, with **no dependence
on n**. PCA's is 8(nd + dr), linear in n. The band between them therefore widens
proportionally to the corpus: 56× at n = 50,000, and at n = 500,000 PCA's floor is
1,465 MiB while FD's is unchanged at 2.625 MiB, a 558× band. This is exact arithmetic on
the same formulas validated above, not a measurement — but the property it rests on was
measured: Phase 1 confirmed FD's sketch at 1.50 MiB at both n = 400 and n = 50,000, a
125× change in corpus size, and Phase 2 confirmed FD genuinely streamed at n = 50,000
(194 SVD calls, 399 sketch rows retained, zero degenerate cells). The streaming
constraint is what makes the comparison at n = 50,000 a lower bound on FD's advantage
rather than a best case.

## Limits of what the existing results can answer

- **The claim is about batch PCA as implemented**, i.e. sklearn's randomized solver on a
  fully resident matrix, which is what the grid ran. Out-of-core or incremental PCA
  variants (e.g. `IncrementalPCA`) would occupy a different point on this axis and were
  never in the grid, so this analysis says nothing about them. The honest statement is
  "the batch PCA reference used throughout this project is unavailable below 146.9 MiB",
  not "no PCA-like method is".
- **The thresholds are analytic, not measured process memory.** Measured peak RSS cannot
  be used here for the reason Phase 1 documented: it counts memmap pages the OS has
  faulted in and not yet evicted, which for FD produced a backwards ordering (141.8 MiB
  at L=256 against 63.6 MiB at L=384). `algo_state_mb` is the defensible quantity, and it
  is a model of the algorithm's working set — validated against the recorded values to
  0.000000 MiB, but still a model rather than an observation of RSS.
- **Only n = 50,000 was measured at the headline grid.** Phase 3 ran n = 2,000 / 10,000 /
  50,000, but as a sketch-size study, not a memory sweep. The n = 500,000 figure above is
  arithmetic, and is labelled as such in the figure.
- **FD has no feasibility point at r = d = 384**, since Liberty's construction requires
  L > r and L is capped at d. This is the same gap Phase 1 recorded, not a new one; the
  r = 384 column of the r-grid table above is JL and PCA only.
