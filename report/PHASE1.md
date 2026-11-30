# Phase 1 — JL vs. Frequent Directions vs. PCA: infrastructure

Built and validated the full comparison infrastructure, staged small→large as specified.
**All five Stage A checks pass.** Stage B confirmed the pipeline at n = 50,000.

This phase deliberately does **not** run the experiment grid — that is Phase 2. What
follows is evidence that the instrument is trustworthy, plus three findings about the
instrument itself that change how Phase 2 should be set up.

---

## Headline: four things worth knowing before Phase 2

0. **Distortion and Recall@K point in opposite directions on real embeddings.** At
   n = 50,000, r = 128, JL has the *better* distortion (0.1216 vs PCA's 0.1828) and the
   *worse* recall (0.4543 vs 0.6614). Keeping the two measurements separate was the
   right call; using distortion as a proxy for retrieval quality would invert the
   project's conclusion. Detail in Stage B below.

1. **At n = 400, Frequent Directions is not actually a streaming method.** For 5 of the
   11 theory-guided (r, L) combinations the sketch buffer (2L rows) is larger than the
   dataset, so it never shrinks and FD reduces *exactly* to TruncatedSVD. The pilot's
   scale cannot test the streaming/memory trade-off at all. This is the concrete
   justification for Stage B, and it means Phase 2 must report `svd_calls` per cell so
   degenerate configurations are visible rather than silently averaged in.

2. **"FD sits between JL and PCA" is only well-posed on Recall@K, not on distortion.**
   At small r, PCA/TSVD has *worse* distortion than JL — truncation only shrinks
   distances, which the pilot already flagged. So at r = 16 the ordering is
   JL (0.341) < TSVD (0.613), i.e. inverted, and "between" says nothing about quality.
   On Recall@K the ordering is the intuitive one at every r, and FD interpolates
   cleanly. **Phase 2 should lead with Recall@K and treat distortion as the secondary,
   geometric measurement.**

3. **Dataset C's participation ratio is ~41, not the configured rank of 50.** The knee
   is exactly at 50 as designed, but the effective dimension (a soft, variance-weighted
   count) sits below it because the singular values inside the rank-50 block are not
   uniform. Both numbers are correct and they measure different things; Phase 2's
   "gap vs. intrinsic dimension" analysis needs to say which one it is regressing on.

---

## Stage A — validation at n = 400 (9.6 s end to end)

Corpus, model, and sentence-selection rule are the pilot's, exactly, so the comparison
below is like-for-like.

### CHECK 1 — JL vs PCA distortion matches the pilot ✅ PASS

Distortion = 95th percentile of |d_proj − d_orig| / d_orig over **all 79,800 pairs**,
which is what the pilot's `compare_random_vs_pca` used. Mean over 3 seeds, at r = 128:

| quantity | pilot | Phase 1 | delta |
|---|---:|---:|---:|
| PCA, real embeddings | 0.095 | **0.097** | +0.002 |
| PCA, Gaussian control | 0.180 | **0.183** | +0.003 |
| JL, real embeddings | 0.125 | **0.122** | −0.003 |
| JL, Gaussian control | 0.121 | **0.124** | +0.003 |

Worst absolute deviation **0.003** (tolerance was 0.03). The two structural facts the
pilot rests on both reproduce:

- **JL real-vs-Gaussian gap: 0.0014** — indistinguishable, as the theory demands.
- **PCA real-vs-Gaussian gap: +0.0857** — real embeddings compress decisively better
  under a data-aware map (pilot: +0.085).

Effective dimension (participation ratio) also reproduces: **98.2** for real embeddings
vs **194.7** for matched Gaussian noise (pilot: 96.7 / 195.9).

### CHECK 2 — Dataset C calibration ✅ PASS

`X = ZW + σE`, rank = 50, d = 384, n = 400. Swept σ and measured the knee ratio
s[50]/s[51] rather than eyeballing a plot:

| σ | knee ratio | s[50] | s[51] | eff. dim |
|---:|---:|---:|---:|---:|
| 0.05 | 114.02 | 208.5 | 1.8 | 39.7 |
| 0.10 | 56.99 | 208.4 | 3.7 | 39.7 |
| 0.25 | 22.78 | 208.3 | 9.1 | 39.8 |
| 0.50 | 11.39 | 208.2 | 18.3 | 40.0 |
| **1.00** | **5.71** | **208.5** | **36.5** | **41.0** ← chosen |
| 2.00 | 2.90 | 211.8 | 73.0 | 44.9 |
| 4.00 | 1.57 | 228.4 | 145.3 | 60.4 |

Selection rule, fixed in advance: take the **largest** σ still clearing a knee ratio of
5.0 — largest because a harder dataset is a more honest one. That gives **σ = 1.0**,
knee ratio 5.71, effective dimension 41.0 against the Gaussian control's 194.7. The
structure is unambiguously there and unambiguously not noise. At σ = 4 the knee is gone
(ratio 1.57, eff. dim 60.4 and climbing toward d) — exactly the degeneration the check
exists to prevent.

Figure: `figures/stageA_datasetC_spectrum.png`.

### CHECK 3 — Frequent Directions ✅ PASS

**3a. Liberty's bound holds at every tested (L, k)** on real embeddings. Empirical
spectral error ‖XᵀX − BᵀB‖₂ against both the loose bound ‖X‖²_F/(L−k) and the tight
residual bound ‖X−X_k‖²_F/(L−k):

| L | k | empirical error | loose bound | slack | tight bound | tight holds? | SVD calls |
|---:|---:|---:|---:|---:|---:|:--:|---:|
| 16 | 8 | 14.31 | 50.00 | 3.5× | 39.18 | ✅ | 22 |
| 32 | 16 | 7.05 | 25.00 | 3.5× | 16.97 | ✅ | 11 |
| 64 | 32 | 2.97 | 12.50 | 4.2× | 6.66 | ✅ | 5 |
| 128 | 32 | 0.94 | 4.17 | 4.4× | 2.22 | ✅ | 2 |
| 128 | 64 | 0.94 | 6.25 | 6.6× | 2.11 | ✅ | 2 |

The tighter residual bound holds too, which is the stronger statement.

Three further correctness tests are in `code/test_methods.py` (28/28 pass), including
the hand-checkable one: with L = 8 and only 5 streamed rows the buffer never fills, no
SVD fires, and BᵀB equals XᵀX exactly — verified against a Gram matrix computed by
hand. Plus: FD is *exact* on rank-k input whenever L > k (pins down that the shrink
subtracts the right singular value), and the sketch is invariant to how the stream is
chunked (chunk = 1 vs 600 agree to 0.0).

**3b. FD lands between JL and the batch reference — on the metric where that is
well-posed.** Of 11 grid (r, L) combinations, **5 are degenerate at n = 400** (2L ≥ n,
buffer never fills, FD ≡ TruncatedSVD). Among the 6 that genuinely compress, FD sits
strictly between JL and TSVD — identical to neither — at **5/6 on Recall@10** and 1/6 on
distortion. The distortion result is the inverted-ordering artifact described above, not
an FD defect.

The clean demonstration is FD interpolating toward the batch method as the sketch grows
(Dataset A, r = 16, Recall@10; JL = 0.1198, TSVD = 0.4307):

| L | SVD calls | sketch rows | Recall@10 | fraction of the JL→TSVD gap recovered |
|---:|---:|---:|---:|---:|
| 32 | 12 | 37 | 0.3530 | 75% |
| 64 | 6 | 75 | 0.4172 | 96% |
| 128 | 3 | 142 | 0.4292 | 99.5% |

That is the Phase 2 question in miniature, and the answer at this scale is
"most of it, cheaply". Figure: `figures/stageA_fd_vs_L.png` (hollow markers flag
degenerate configurations).

> **Reading the summary figures.** In `stageA_recall_vs_r.png` and
> `stageA_distortion_vs_r.png` the FD line shows FD at its **best L** for each r. At
> n = 400 that best L is usually a degenerate one, which is why FD appears to sit
> exactly on top of PCA in those panels. It is not evidence that FD matches PCA — it
> is FD *being* TruncatedSVD in those cells. `stageA_fd_vs_L.png` is the honest view.

### CHECK 4 — Recall@K harness ✅ PASS

Recall@10 on Dataset A, mean over 3 seeds (best L shown for FD):

| r | JL | FD | TSVD | PCA |
|---:|---:|---:|---:|---:|
| 16 | 0.1198 | 0.3998 | 0.4307 | 0.4393 |
| 32 | 0.1933 | 0.5473 | 0.5584 | 0.5626 |
| 64 | 0.3145 | 0.7214 | 0.7218 | 0.7198 |
| 128 | 0.4234 | 0.8895 | 0.8869 | 0.8835 |
| 256 | 0.5637 | 0.9842 | 0.9843 | 0.9846 |
| **384 = d** | 0.6392 | — | **1.0000** | **1.0000** |

Both required behaviours hold: **Recall = 1.0000 exactly at r = d** for the data-aware
methods, and monotone non-decreasing in r throughout.

Two entries need saying plainly rather than quietly passing:

- **JL at r = d is 0.6392, not 1.0 — and that is correct.** A square Gaussian matrix is
  invertible but is *not* an isometry; it still moves distances, so neighbours still
  reshuffle. The check's premise ("no real compression happening at r = d") holds for
  data-aware maps only. This is a property of JL, not a harness defect.
- **FD cannot be evaluated at r = d at all**, because it requires L > r and a sketch
  with more rows than the ambient dimension is meaningless. Its equivalent lossless
  case — r = the true rank, L > r — is tested in `test_methods.py` and returns 1.0000.

### CHECK 5 — checkpointing ✅ PASS

Ran an 18-cell grid, hard-killed it with `os._exit` (skips every `finally` block and
`atexit` hook, like `kill -9`), then resumed:

| pass | behaviour | cells in checkpoint |
|---|---|---:|
| 1 | killed after 5 fresh cells, exit code 17 | 5 |
| 2 | re-run: reported "18 cells total \| 5 already done (skipping) \| 13 to run" | 18 |
| 3 | re-run again: reported "0 to run" — recomputed nothing | 18 |

Results are appended as JSONL and `fsync`'d before the next cell begins, so the loss
window is one in-flight cell, and a truncated trailing line from a hard kill is detected
and discarded on load rather than corrupting the file.

---

## Stage B — full-scale confirmation at n = 50,000

50,000 sentences from Simple Wikipedia (one per article), embedded with the same
MiniLM model. **Completed successfully, exit 0, 21.2 min end to end.** Same code as
Stage A, no special-casing.

| stage | time |
|---|---:|
| encode 50,000 sentences (CPU, batch 256) | 805.4 s (13.4 min) |
| build ground truth ×3 datasets (2,000 queries, K=10, exact kNN in d=384) | 15.7 s + 7.6 s + 8.5 s |
| 15-cell confirmation grid | 460.7 s |
| **total** | **1272.4 s** |

All four confirmation criteria met:

1. **Embedding completes in reasonable time** — 13.4 min, cached to
   `data/emb_wikipedia_all-MiniLM-L6-v2_n50000_s0_*.npy` (73 MB float32). Phase 2
   reloads it in under a second; it never needs recomputing.
2. **The ground-truth harness completed with no memory error.** The chunked
   implementation held: 2,000 queries × 50,000 corpus points at d=384 in ≤ 100-query
   blocks, ~40 MB per distance block against the 2.9 TB a naive broadcast would have
   demanded.
3. **FD's memory footprint is visibly bounded** — table below.
4. **Wall clock and operation counts logged per method** — table below, and the
   Phase 2 budget derived from them.

### Timing and memory, Dataset A, r = 128

| method | L | passes | wall | op count | unit | working state | Recall@10 | distortion |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| jl | — | 1 | **0.46 s** | 4.92e9 | FLOPs | 12.4 MB | 0.4543 | **0.1216** |
| fd | 256 | 2 | 54.45 s | **194** | SVD calls | **13.9 MB** | **0.6636** | 0.1821 |
| tsvd | — | batch | 9.95 s | 9.01e10 | FLOPs | 146.9 MB | 0.6611 | 0.1824 |
| pca | — | batch | 6.16 s | 5.83e10 | FLOPs | 146.9 MB | 0.6614 | 0.1828 |

### The memory point, side by side

| | MB |
|---|---:|
| full dataset resident (n × d × 8 B) | 146.5 |
| PCA / TSVD working state (must hold all of it) | 146.9 |
| FD total working state, L = 256 | **13.9** — 11× smaller |
| …of which the sketch itself (2L × d) | **1.50** — **98× smaller, and independent of n** |

At n = 400 this same comparison was 1.2 MB of data against a 1.50 MB sketch — the
sketch was *larger than the dataset*. The constraint only becomes real at this scale,
which is exactly what Stage B was for. FD fired **194 SVD calls** over the stream and
its sketch held 399 rows at the end, so it was genuinely streaming, not degenerate.

Two honesty notes on these numbers:

- **The 13.9 MB is dominated by the streaming I/O chunk buffer** (4096 × 384 × 8 =
  12.6 MB), which is a tunable of the loop, not of the algorithm. The 1.50 MB sketch
  is the real bounded-memory claim, and it is the only quantity here that does not
  grow with n.
- **Measured peak RSS is reported but is not the right number for FD** (141.8 MB for
  L=256, yet 63.6 MB for L=384 — the ordering is backwards). RSS counts memory-mapped
  file pages the OS has faulted in and not yet evicted; FD touches every page as it
  streams, so they accumulate in RSS even though FD never needs them simultaneously.
  The analytic working-state figure excludes both those pages and the n × r output
  array that every method produces, and is the defensible measure.

### The finding that matters most for Phase 2

**Geometric quality and task quality come apart decisively at scale**, on the same
cells:

| Dataset A, r = 128 | distortion (lower better) | Recall@10 (higher better) |
|---|---:|---:|
| JL | **0.1216** ← best | **0.4543** ← worst |
| PCA | 0.1828 ← worst | **0.6614** ← best |

JL preserves *distances* better than PCA while preserving *neighbours* far worse — a
19-point Recall@10 gap in PCA's favour. Phase 1's decision to keep the two measurements
separate was the right one, and it means **Phase 2 must not use distortion as a proxy
for retrieval quality**; on this data it points the wrong way.

### All three datasets at r = 128

| dataset | JL | FD (L=256) | FD (L=384) | TSVD | PCA |
|---|---:|---:|---:|---:|---:|
| A — real embeddings | 0.4543 | **0.6636** | 0.6636 | 0.6611 | 0.6614 |
| B — Gaussian control | 0.0244 | 0.0437 | 0.0569 | 0.0483 | 0.0450 |
| C — low-rank (rank 50) | 0.3492 | 0.9799 | 0.9801 | 0.9800 | 0.9797 |

Recall@10. The controls behave exactly as they should: on Gaussian noise every method
is terrible and nothing separates (there is no structure to exploit); on rank-50 data
every data-aware method is near-perfect at r = 128 > 50 while JL is stuck at 0.35.

**FD recovers essentially all of PCA's advantage** at this (r, L) — 0.6636 vs 0.6614,
against JL's 0.4543 — while holding 98× less state. That is the Phase 2 hypothesis
looking healthy, on a single cell, at one r. It is not yet an answer.

### Phase 2 time budget

Mean reduce time per cell at r = 128, n = 50,000: JL 0.46 s, PCA 6.16 s, TSVD 9.95 s,
**FD 61.9 s**. Mean evaluation (Recall@K + distortion) 7.04 s per cell.

A full grid of 4 methods × 3 datasets × 6 r-values × 3 seeds, with FD carrying 3 L
candidates per r, is **324 cells ≈ 3.7 hours** single-threaded, excluding harness
construction. Two caveats: the reduce step is roughly linear in r and these timings are
r = 128 only, so treat it as an order of magnitude; and **FD is the entire cost** —
it is ~9× slower in wall clock than PCA while using 11× less memory. Phase 2 buys
memory with time, and should say so when it reports.

---

## Notes and caveats carried forward

- **Pass counts are reported honestly.** FD builds its sketch in **one** streaming pass
  under bounded memory. Producing the n × r compressed representation needs a **second**
  streaming pass (`X @ V_r`), because V_r is not known until the stream ends. That pass
  needs only O(d·r) state and never holds the full matrix, so the bounded-memory claim
  stands — but it is two passes over the bytes and `n_passes = 2` in every record.
  Rounding it down to the headline "1" would have been the easy thing to do.
- **FD is compared against uncentered TruncatedSVD, not centered PCA, as its
  apples-to-apples reference.** FD approximates the *uncentered* Gram matrix XᵀX;
  sklearn's `PCA` centers first. Both are implemented and reported. Centered PCA is what
  reproduces the pilot (Check 1); uncentered TSVD is the honest upper bound for FD.
- **Wikipedia corpus has ~4% duplicate sentences** at n = 50,000 (47,892 unique of
  50,000) — Simple Wikipedia boilerplate such as "Year 1074 (MLXXIV) was a common year
  starting on Wednesday…". Duplicates sit at distance 0 in both the original and
  compressed spaces, so they enter and leave the top-K together; the effect is a small
  symmetric tie-breaking noise, not a bias. Worth deduplicating in Phase 2 if the
  Recall@K differences being chased are smaller than ~1%.
- **The pilot's files were left untouched in `jl_pilot/`.** Nothing from the pilot was
  in the project root, so nothing needed moving; the pilot remains a self-contained
  record of the previous phase. (The loose `.ipynb` / `.py` files in the home directory
  are unrelated to this project and were left alone.)
- **`peak_rss_delta_mb` is recorded for every cell but should not be quoted as a
  method's footprint** — see the Stage B note. `algo_state_mb` is the analytic figure.
- **Stage A's grid is 270 cells and reruns in ~10 s from checkpoint**, so all five
  checks can be re-verified cheaply after any change to `methods.py`.

---

## Files

```
code/
  methods.py            JL, Frequent Directions, TruncatedSVD, PCA behind reduce(method, X, r)
  data.py               Datasets A/B/C, corpus loaders, embedding cache, Dataset C calibration
  evaluation.py         chunked exact-kNN Recall@K harness + chunked distortion harness
  experiment_runner.py  checkpointed (method x dataset x r x L x seed) grid runner + CLI
  plots.py              figures (validated palette, light surface)
  stage_a.py            Stage A: the five validation checks
  stage_b.py            Stage B: full-scale confirmation + Phase 2 budget
  test_methods.py       28 correctness tests (FD exactness, Liberty bound, kNN vs brute force)

data/
  emb_20ng_all-MiniLM-L6-v2_n400_s0_a82d0cbf.npy(+.meta.json)        Stage A embeddings
  emb_wikipedia_all-MiniLM-L6-v2_n50000_s0_*.npy(+.meta.json)        Stage B embeddings (73 MB)
  stageB_gaussian_n50000_d384.npy, stageB_lowrank_n50000_d384.npy    controls, for mmap streaming

results/
  checkpoint_stageA.jsonl, checkpoint_stageB.jsonl, checkpoint_resume_test.jsonl
  results_stageA.json, results_stageB.json, results_resume_test.json
  stageA_checks.json, stageA_calibration.json, stageB_confirmation.json
  stageA_run.log, stageB_run.log

figures/
  stageA_datasetC_spectrum.png    Dataset C calibration (spectra + knee ratios)
  stageA_distortion_vs_r.png      distortion vs r, per dataset, per method
  stageA_recall_vs_r.png          Recall@10 vs r, per dataset, per method
  stageA_fd_vs_L.png              FD interpolating between JL and TSVD as L grows
  stageB_time_memory.png          Stage B wall clock and working state, per method

report/
  PHASE1.md                       this file
```

Reproduce with: `python code/test_methods.py`, then `python code/stage_a.py`, then
`python code/stage_b.py`. All corpora and the embedding model are cached locally and
the code runs fully offline (`HF_HUB_OFFLINE=1` is set in `data.py`).
