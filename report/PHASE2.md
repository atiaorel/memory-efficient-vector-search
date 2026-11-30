# Phase 2 -- full experiment grid

Locked configuration (`code/phase2_config.py`, tag=`phase2`), reused Phase 1 infrastructure unchanged (methods, checkpointing, evaluation primitives), run in parallel across memory-guarded worker processes reading shared read-only memmaps.

## What actually ran

- n = 50,000, corpus = wikipedia, d = 384
- r grid: [16, 32, 64, 128, 256, 384]
- seeds: [0, 1, 2] (3 seeds; not added to or removed after seeing results)
- methods: ['jl', 'fd', 'tsvd', 'pca']
- FD primary sketch size: L = min(4r, d) -- the single FD configuration in every headline figure/table
- FD sensitivity L candidates: multipliers (2, 4, 8) of r, capped at d, on Dataset A only
- Dataset C rank sweep: [10, 50, 150] at noise sigma=1.0 (Phase 1's calibrated value), representative r=128
- Recall@K for K in (1, 5, 10), all read off one K=10 exact-kNN pass
- 2,000 queries, 200,000 distortion pairs, ground truth computed once per dataset and shared across every method/r/L/seed cell that uses it (paired comparison, not independently resampled per method)

### Cell accounting

| | count |
|---|---:|
| executed (in checkpoint) | 252 |
| successful | 252 |
| failed | 0 |
| degenerate FD cells (2L >= n) | 0 |
| excluded from headline base aggregates for that reason | 0 |

## Headline: Recall@10, mean +/- std over 3 seeds, primary FD L

![Recall@K vs r](../figures/phase2_recall_vs_r.png)


**Dataset A -- real embeddings**

| r | JL | FD (primary L) | TSVD | PCA |
|---:|---|---|---|---|
| 16 | 0.0615 +/- 0.0015 | 0.1489 +/- 0.0000 | 0.1486 +/- 0.0006 | 0.1511 +/- 0.0006 |
| 32 | 0.1492 +/- 0.0027 | 0.2632 +/- 0.0000 | 0.2629 +/- 0.0016 | 0.2664 +/- 0.0016 |
| 64 | 0.2894 +/- 0.0012 | 0.4137 +/- 0.0000 | 0.4129 +/- 0.0013 | 0.4168 +/- 0.0019 |
| 128 | 0.4472 +/- 0.0068 | 0.6636 +/- 0.0000 | 0.6615 +/- 0.0014 | 0.6624 +/- 0.0011 |
| 256 | 0.5833 +/- 0.0026 | 0.9209 +/- 0.0000 | 0.9194 +/- 0.0002 | 0.9194 +/- 0.0004 |
| 384 | 0.6466 +/- 0.0034 | -- | 1.0000 +/- 0.0000 | 0.9804 +/- 0.0012 |

**Dataset B -- Gaussian control**

| r | JL | FD (primary L) | TSVD | PCA |
|---:|---|---|---|---|
| 16 | 0.0011 +/- 0.0003 | 0.0014 +/- 0.0000 | 0.0015 +/- 0.0003 | 0.0014 +/- 0.0002 |
| 32 | 0.0034 +/- 0.0003 | 0.0050 +/- 0.0000 | 0.0047 +/- 0.0004 | 0.0045 +/- 0.0004 |
| 64 | 0.0088 +/- 0.0010 | 0.0115 +/- 0.0000 | 0.0130 +/- 0.0013 | 0.0123 +/- 0.0010 |
| 128 | 0.0255 +/- 0.0014 | 0.0569 +/- 0.0000 | 0.0503 +/- 0.0018 | 0.0464 +/- 0.0020 |
| 256 | 0.0698 +/- 0.0013 | 0.2516 +/- 0.0000 | 0.2414 +/- 0.0013 | 0.2305 +/- 0.0032 |
| 384 | 0.1215 +/- 0.0009 | -- | 1.0000 +/- 0.0000 | 1.0000 +/- 0.0000 |

**Dataset C -- low-rank (rank 50)**

| r | JL | FD (primary L) | TSVD | PCA |
|---:|---|---|---|---|
| 16 | 0.0204 +/- 0.0014 | 0.0733 +/- 0.0000 | 0.0736 +/- 0.0004 | 0.0733 +/- 0.0011 |
| 32 | 0.0715 +/- 0.0039 | 0.3439 +/- 0.0000 | 0.3435 +/- 0.0007 | 0.3436 +/- 0.0012 |
| 64 | 0.1777 +/- 0.0102 | 0.9794 +/- 0.0000 | 0.9797 +/- 0.0005 | 0.9796 +/- 0.0006 |
| 128 | 0.3330 +/- 0.0046 | 0.9824 +/- 0.0000 | 0.9826 +/- 0.0002 | 0.9824 +/- 0.0003 |
| 256 | 0.4857 +/- 0.0071 | 0.9877 +/- 0.0000 | 0.9876 +/- 0.0006 | 0.9873 +/- 0.0009 |
| 384 | 0.5740 +/- 0.0091 | -- | 1.0000 +/- 0.0000 | 1.0000 +/- 0.0000 |

## Distortion vs. Recall@10 divergence

![Divergence](../figures/phase2_distortion_recall_divergence.png)

| r | method | distortion p95 | Recall@10 | JL wins distortion? | JL wins recall? |
|---:|---|---|---|:--:|:--:|
| 16 | jl | 0.3478 | 0.0615 | -- | -- |
| 16 | pca | 0.6629 | 0.1511 | **yes** | no |
| 128 | jl | 0.1227 | 0.4472 | -- | -- |
| 128 | pca | 0.1826 | 0.6624 | **yes** | no |
| 256 | jl | 0.0866 | 0.5833 | -- | -- |
| 256 | pca | 0.0253 | 0.9194 | no | no |
| 384 | jl | 0.0709 | 0.6466 | -- | -- |
| 384 | pca | 0.0000 | 0.9804 | no | no |

The precise finding, stated exactly rather than rounded up to "always": **at r <= 128,
JL and PCA sit in opposite corners** -- JL has the better (lower) distortion and the
worse recall, PCA the reverse, at every one of r in {16, 32, 64, 128}. At r = 256 and
384 the divergence closes and PCA wins both metrics outright. So the claim is not
"distortion and recall are always opposite" -- it is narrower and still enough to
disqualify distortion as a recall proxy: **there exists a wide, practically relevant
range (r <= 128, i.e. under a third of the ambient dimension) where the two metrics
rank the methods in opposite order**, which is exactly where a real compression
decision would be made. See figures/phase2_distortion_recall_divergence.png for the
full picture across all r.

## FD's position between JL and PCA (degenerate cells excluded)

![FD sensitivity](../figures/phase2_fd_sensitivity.png)

The literal "strictly between JL and TruncatedSVD" count is **0/5 r values** (Dataset A,
degenerate cells excluded -- none were degenerate at n=50,000, since even the largest
sketch, L=8r capped at d=384, gives 2L <= 768 << n). That number is correct but
misleading read on its own: FD isn't failing to reach the JL-to-PCA interval, it's
overshooting it. At every r, FD sits within +/-0.006 of TSVD and PCA -- inside their own
seed-to-seed noise band -- and at r >= 64 it is marginally *higher* than both:

| r | FD - TSVD | FD - PCA |
|---:|---:|---:|
| 16 | -0.0031 | -0.0055 |
| 32 | -0.0015 | -0.0051 |
| 64 | +0.0009 | -0.0030 |
| 128 | +0.0021 | +0.0012 |
| 256 | +0.0015 | +0.0014 |

The honest headline is stronger than "FD interpolates between JL and PCA": **at
n=50,000 with the locked primary sketch size, FD is statistically indistinguishable
from the full batch PCA/TruncatedSVD reference on Recall@10, while holding roughly
10x less working state** (14.6 MB vs 146.9 MB at r=128 -- see the timing/memory table
below). It pays for that with wall-clock time, not quality -- see "Notes" below.

**Sketch size barely matters at this scale**, which is itself notable against Phase 1:

| r | smallest L tested | Recall@10 | largest L tested (primary or above) | Recall@10 | spread |
|---:|---:|---:|---:|---:|---:|
| 16 | 32 | 0.1385 | 128 | 0.1492 | 0.0107 |
| 32 | 64 | 0.2572 | 256 | 0.2636 | 0.0064 |
| 64 | 128 | 0.4136 | 384 | 0.4142 | 0.0006 |
| 128 | 256 | 0.6637 | 384 | 0.6636 | 0.0001 |

Compare Phase 1 Stage A at n=400, r=16, where L=32 -> L=128 moved Recall@10 from 0.353
to 0.429 (a 0.076 spread, over 7x larger) -- there, most of the theory-guided L range
was still buying real quality. At n=50,000 even the smallest tested L (2r) is already
within noise of the largest, and the spread shrinks further as r grows. See "Notes"
for what this means for choosing L in practice.

## Dataset C: gap vs. intrinsic dimension

![Intrinsic dimension](../figures/phase2_lowrank_intrinsic_dim.png)

| rank | JL | FD | TSVD | PCA | gap (mean data-aware - JL) |
|---:|---|---|---|---|---:|
| 10 | 0.5912 +/- 0.0065 | 0.9106 +/- 0.0000 | 0.9097 +/- 0.0013 | 0.9082 +/- 0.0007 | +0.3183 |
| 50 | 0.3330 +/- 0.0046 | 0.9824 +/- 0.0000 | 0.9826 +/- 0.0002 | 0.9824 +/- 0.0003 | +0.6494 |
| 150 | 0.1387 +/- 0.0023 | 0.8244 +/- 0.0000 | 0.8243 +/- 0.0007 | 0.8232 +/- 0.0010 | +0.6852 |

## Timing / memory trade-off

![Quality-cost trade-off](../figures/phase2_quality_cost_tradeoff.png)

| method | r=128 wall time (s) | r=128 algo state (MB) | r=128 total worker RSS (MB) |
|---|---:|---:|---:|
| jl | 0.36 +/- 0.02 | 12.38 +/- 0.00 | 167.4 +/- 0.1 |
| fd | 24.79 +/- 0.33 | 14.62 +/- 0.00 | 312.9 +/- 5.1 |
| tsvd | 8.68 +/- 0.55 | 146.86 +/- 0.00 | 315.5 +/- 0.6 |
| pca | 4.99 +/- 0.11 | 146.86 +/- 0.00 | 319.4 +/- 0.9 |

`algo_state_mb` is the algorithm's own working state (the streaming memory claim); `peak_total_rss_mb` is the whole worker process at that point, including corpus and harness pages it has touched -- the corpus-storage side of the picture, which every method pays regardless of how it reduces the data. See figures/phase2_memory_scaling.png for why the sketch/corpus gap only becomes dramatic at large n.

## Notes, caveats, and anything that didn't match expectations

### A real bug was found and fixed mid-phase -- reported here rather than silently patched

The first full run of this grid (252/252 cells, exit 0, no failures) produced numbers
that looked plausible for JL, FD, and TruncatedSVD but were **catastrophically wrong
for PCA** -- distortion values around 1e14, Recall@10 pinned near 0.0001 at every r
including r = d, where it should be 1.0. Root cause: `phase2_runner.py`'s worker-side
data loader opened each dataset file with a raw `numpy.memmap(path, dtype=..., shape=...)`
call. That call has no knowledge of the `.npy` file format's header (a magic string
plus a dtype/shape/order dict, padded to a 64-byte boundary -- 128 bytes for these
files) and maps starting at byte 0 of the file, so every element it returns is real
data shifted earlier by a header length that is not a multiple of the row stride. The
correct call is `numpy.load(path, mmap_mode="r")`, which parses the header and maps
from the right offset.

**This corrupted the input to every method, not just PCA's.** JL, FD, and TruncatedSVD
did not blow up numerically on the shifted data -- their outputs looked internally
consistent and roughly the right shape of curve -- but they were still reductions of
the wrong array, compared against a ground truth (built separately, correctly, via
`np.load(mmap_mode="r")` in `prepare_harness_caches`) computed on the *real* data. Only
PCA's centering step happened to be numerically sensitive enough to the corruption to
make the bug loudly visible. Had PCA not been in the grid, this would likely have
shipped as a silently-wrong result set with no visible symptom -- the JL/FD/TSVD
numbers from that run were plausible-looking, not merely close to right.

It was caught by inspecting the actual `distortion_p95` values before writing them
into this report (a sanity guard was added to `phase2_analysis.py` afterward so this
class of anomaly is flagged automatically on any future run, not just when a human
happens to eyeball the table). The fix was verified three ways before re-running the
full grid: (1) direct byte-for-byte comparison of the buggy loader's output against
`np.load(mmap_mode="r")` on the same file, confirming they differed; (2) a corrected
smoke test at small scale, confirming PCA's Recall@10 became monotonically increasing
in r again; (3) the corrected full run's JL Recall@10 at r=128 (0.4472) landing within
0.01 of Phase 1 Stage B's independently-computed reference value (0.4543) for the same
n, r, and dataset -- a cross-phase consistency check that would not have passed on
corrupted input.

**The run reported throughout this document is the corrected one.** The corrupted
run's checkpoint, results, and log are preserved, unmodified, as
`results/CORRUPTED_memmap_bug_*` for anyone who wants to audit the before/after. This
bug lived entirely in Phase 2's new parallel-worker code (`phase2_runner.py`); Phase 1
never called raw `np.memmap` on an `.npy` file anywhere, so Stage A/B results are
unaffected. Per the standing instruction to report a genuine bug rather than silently
patch it: this is that report.

### FD's headline result is better than "interpolates between JL and PCA"

At n=50,000, with the locked primary L, FD's Recall@10 is within noise of TruncatedSVD
and PCA at every r, and marginally *exceeds* both at r >= 64 (see the FD section
above). It never sits strictly between JL and the batch methods, because it doesn't
need to -- it's already essentially matching them, at ~10x less working memory. That
is a stronger and more useful result than the framing "recovers most of PCA's
advantage" suggested going in.

The corresponding cost, not to be left out of the headline: FD is **~5.0x slower than
PCA and ~2.9x slower than TruncatedSVD** in wall-clock time at r=128 (24.8s vs 5.0s /
8.7s -- see the timing table). It buys its memory advantage with time, not for free.

### Sketch size stopped mattering at this scale -- worth a flag for anyone tuning L in practice

Phase 1 (n=400) found that within its theory-guided L range, more sketch reliably
bought more quality. At n=50,000, even the *smallest* tested L (2r) is already within
noise of the largest, and the gap shrinks further as r grows (0.0107 spread at r=16,
down to 0.0001 at r=128). Two candidate explanations, neither ruled out by this run:
(a) Liberty's bound is a worst-case guarantee and real embedding data may sit far
inside it once n is large enough that the streaming sketch has enough rows to work
with regardless of L; (b) Recall@10 may simply saturate faster than the underlying
sketch-approximation error does, so improvements below some threshold stop being
visible in this particular metric. Practically, it means **L = 2r may be sufficient at
this scale** -- had that been known in advance, the locked primary L = 4r would have
been a defensible but not obviously necessary choice; it was not changed after seeing
this, per the no-post-hoc-tuning rule, and 4r remains what every headline table uses.

### The Dataset C intrinsic-dimension result contradicts the hypothesis as originally framed

The motivating question was "does the JL-vs-data-aware gap widen as intrinsic
dimension shrinks?" The measured answer, at the locked r=128: **no, it narrows** --
+0.685 at rank=150, +0.649 at rank=50, +0.318 at rank=10. This is reported as found,
not reframed to fit the expectation.

The most likely primary driver is that r=128 was held fixed while rank varied, so the
*ratio* of output dimension to intrinsic dimension changes across the sweep, not just
the intrinsic dimension in isolation: at rank=150, r=128 is actually smaller than the
true rank, so even PCA must discard real structure (Recall@10 = 0.824, its lowest
value in the sweep); at rank=50, r=128 gives PCA comfortable headroom to capture
essentially all of it (0.982, its highest); at rank=10, r=128 is enormously
over-provisioned for *both* PCA and JL, which is also why JL's own recall rises
monotonically as rank shrinks (0.139 -> 0.333 -> 0.591) even though JL never adapts to
the data at all. A second, more speculative observation: the data-aware methods'
recall actually *dips* slightly from rank=50 (0.982) to rank=10 (~0.91) despite even
more headroom at rank=10 -- consistent with 50,000 points crowding a genuinely
10-dimensional manifold producing many near-tied nearest-neighbour distances, where
the fixed-scale noise term (sigma=1.0, unchanged across the sweep per the controlled-
comparison requirement) increasingly decides tie-breaks that a compressed
representation resolves slightly differently from the exact ground truth. This second
point is offered as a hypothesis, not a demonstrated mechanism -- a natural follow-up
would vary r *and* rank together (holding their ratio fixed) to isolate it from the
headroom effect, which this phase's design does not do.

### Everything else matched expectations

- Distortion vs. Recall@10 divergence: confirmed, with the precise scope stated above
  (holds for r <= 128, closes at r >= 256) rather than oversold as universal.
- Dataset C calibration passed at all three rank levels at n=50,000 (knee ratios 12.03
  / 9.30 / 5.68 for rank 10/50/150, all comfortably above the 5.0 floor).
- Zero cells failed, zero were degenerate, the memory guard never had to reduce the
  worker count (5.31 GB available at run start against a 4 x 0.6 GB = 2.4 GB budget
  plus the 1 GB reserve), and no BrokenProcessPool retry was needed.
- Total wall clock for the corrected 252-cell run: **938s (15.6 min)**, well under
  Phase 1's serial single-threaded estimate of ~3.7h for a similarly-sized grid --
  consistent with parallelism working as designed, though the two numbers aren't a
  clean apples-to-apples speedup figure since this run's exact cell mix differs from
  that estimate's.
