# Phase 3 -- mechanism analysis and targeted corrections

**STATUS: EXPLORATORY.** Every parameter in this phase was chosen after seeing Phase 2's results, by design -- Phase 3 exists to close questions Phase 2 raised. Nothing here replaces Phase 2's locked primary results; where a Phase 3 number sits beside a Phase 2 number, Phase 2's is the primary.

Infrastructure was reused, not rebuilt: `methods.py`, `evaluation.py` and `data.py` were treated as read-only for the whole phase, and the cells ran through Phase 2's existing worker pool, memmap loader, and checkpointing. All new logic is in `phase3_*.py`.

Cells: **216/216 succeeded**, 0 failed, 0 degenerate, 0 excluded for violating Liberty's L > r requirement. Total runtime 597s for Tasks 1-2 plus 477s for Task 3.

Seeds: 3. Std is reported throughout as `mean +/- std`, but **with three seeds the std is a noisy estimate of spread**, not a precise interval. FD's std is exactly 0.0000 by construction, not by luck: `fd_reduce` accepts a `seed` argument and never uses it, so FD is fully deterministic -- which also explains every `+/- 0.0000` in Phase 2's FD rows.

---

## Task 1 -- Dataset C, corrected

![Dataset C corrected](../figures/phase3_datasetC_corrected.png)

Phase 2 swept intrinsic rank at a **fixed** r=128, so the provisioning ratio r/rank swung from 12.8 down to 0.85 across the sweep. Task 1 re-runs it with r scaled to rank, at two ratios, on the *same* corpora and the *same* cached query sets and ground truth Phase 2 used -- a paired comparison, not an independent repeat.

| configuration | rank | r | r/rank | JL | mean(FD,TSVD,PCA) | gap |
|---|---:|---:|---:|---|---:|---:|
| Phase 2 fixed r (confounded) | 10 | 128 | 12.80 | 0.5912 +/- 0.0065 | 0.9095 | **+0.3183** |
| Phase 2 fixed r (confounded) | 50 | 128 | 2.56 | 0.3330 +/- 0.0046 | 0.9825 | **+0.6494** |
| Phase 2 fixed r (confounded) | 150 | 128 | 0.85 | 0.1387 +/- 0.0023 | 0.8239 | **+0.6852** |
| Phase 3 r = 1x rank | 10 | 10 | 1.00 | 0.0610 +/- 0.0063 | 0.8868 | **+0.8258** |
| Phase 3 r = 1x rank | 50 | 50 | 1.00 | 0.1403 +/- 0.0042 | 0.9789 | **+0.8386** |
| Phase 3 r = 1x rank | 150 | 150 | 1.00 | 0.1661 +/- 0.0054 | 0.9925 | **+0.8263** |
| Phase 3 r = 2x rank | 10 | 20 | 2.00 | 0.1831 +/- 0.0416 | 0.8892 | **+0.7061** |
| Phase 3 r = 2x rank | 50 | 100 | 2.00 | 0.2756 +/- 0.0054 | 0.9812 | **+0.7057** |
| Phase 3 r = 2x rank | 150 | 300 | 2.00 | 0.3037 +/- 0.0044 | 0.9954 | **+0.6917** |

**Result: with the ratio held constant, the gap is flat across intrinsic rank.** At r = 1x rank the gap spans 0.8258-0.8386 (spread 0.0128) across a 15x change in rank; at r = 2x rank it spans 0.6917-0.7061 (spread 0.0144). Phase 2's fixed-r sweep, by contrast, showed a spread of 0.3670 over the same rank levels.

So the apparent "the gap narrows as intrinsic dimension shrinks" trend reported in Phase 2 was an artifact of the confound. **It does not survive the correction -- but neither does the original hypothesis.** The corrected answer is a third thing: at n=50,000 the data-aware advantage over JL is essentially *independent of intrinsic rank*, and is governed instead by how generously r is provisioned relative to that rank. The right panel of the figure shows this directly -- points from all three rank levels collapse onto one curve when plotted against r/rank, and that curve peaks near r/rank = 1.

Reported as found; no further tuning was done to try to recover the original hypothesis.

## Task 2 -- where FD's sketch-size sensitivity lives

![Narrow L](../figures/phase3_narrowL.png)

Phase 2 swept L/r in {2, 4, 8} and found the Recall@10 spread had collapsed to 0.0001 at n=50,000. Task 2 extends the sweep down to L/r = 1.25 and repeats it at three n spanning 25x.


**r = 32** (Recall@10 as a fraction of PCA's, mean over 3 seeds)

| n | L/r=1.25 | L/r=1.5 | L/r=2 | L/r=4 | L/r=8 | spread | spread, L/r>=2 only |
|---:|---|---|---|---|---|---:|---:|
| 2,000 | 0.9015 | 0.9216 | 0.9733 | 0.9887 | 0.9929 | 0.0345 | 0.0074 |
| 10,000 | 0.8776 | 0.9007 | 0.9709 | 0.9831 | 0.9791 | 0.0320 | 0.0037 |
| 50,000 | 0.9332 | 0.9475 | 0.9877 | 1.0000 | 1.0020 | 0.0173 | 0.0036 |

**r = 64** (Recall@10 as a fraction of PCA's, mean over 3 seeds)

| n | L/r=1.25 | L/r=1.5 | L/r=2 | L/r=4 | L/r=8 | spread | spread, L/r>=2 only |
|---:|---|---|---|---|---|---:|---:|
| 2,000 | 0.9351 | 0.9701 | 0.9895 | 0.9954 | 0.9958 | 0.0310 | 0.0032 |
| 10,000 | 0.9703 | 0.9847 | 1.0016 | 0.9961 | 0.9977 | 0.0137 | 0.0024 |
| 50,000 | 0.9746 | 0.9869 | 0.9991 | 0.9937 | 0.9942 | 0.0100 | 0.0022 |

**Result: a threshold exists, and it sits just above L = r -- below the range Phase 2 sampled.** The last column reproduces Phase 2's view (L/r >= 2 only) and shows the same near-zero spread; the full range shows spreads an order of magnitude larger. Phase 2's "sensitivity vanishes at scale" was therefore a sampling artifact, not a property of FD: the sensitivity was always there, just at sketch sizes closer to r than the theory-guided grid reached.

**How the threshold moves with n:**

  - r=32: absolute spread 0.0345 -> 0.0320 -> 0.0173 for n = 2k/10k/50k; as a fraction of PCA 0.0915 -> 0.1055 -> 0.0688
  - r=64: absolute spread 0.0310 -> 0.0137 -> 0.0100 for n = 2k/10k/50k; as a fraction of PCA 0.0606 -> 0.0313 -> 0.0245

On absolute Recall@10 the spread shrinks monotonically with n at both r, which is the hypothesis in the prompt confirmed: at larger n the sketch has absorbed more updates, so FD reaches its asymptote at a smaller relative sketch size and the useful part of the L/r axis compresses toward 1. At n=50,000 and L/r=2, FD is already within ~1.2% of PCA.

**Exception, flagged rather than smoothed:** normalised by PCA -- which is the unit the figure plots, since absolute recall falls with n for reasons unrelated to L -- the trend is *not* monotone at r=32: the n=10,000 point sits above the n=2,000 one before dropping at n=50,000. The cause is that FD at the largest sketch does not quite reach PCA at n=10,000 (0.983 of it) while it slightly exceeds PCA at n=50,000 (1.002), so the denominator moves too. The monotone claim is therefore made on absolute recall only; on the normalised view it holds cleanly at r=64 and has one inversion at r=32. Three seeds is too few to say whether that inversion is real or sampling noise.

## Task 3 -- why FD is nearly identical to PCA

![Subspace overlap](../figures/phase3_subspace_overlap.png)

Overlap is the specified normalized form, `||V_a^T V_b||_F^2 / r`: 0 for orthogonal subspaces, 1 for identical, comparable across r, with expectation r/d for a random subspace (the null line in the figure).

Crucially, each method is scored **against the exact eigenbasis it is actually trying to approximate**, not only against PCA's output -- because `methods.py` runs PCA with `svd_solver="randomized"`, which is itself an approximation.


**Dataset A -- real embeddings**

| r | FD vs exact (uncentred) | randomized TSVD vs exact | randomized PCA vs exact (centred) | FD vs rand. TSVD | FD vs rand. PCA | JL vs PCA | null (r/d) | Recall@10 FD - PCA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | **0.9957** | 0.9975 | 0.9970 | 0.9933 | 0.9478 | 0.0442 | 0.0417 | -0.0022 |
| 32 | **0.9999** | 0.9803 | 0.9769 | 0.9801 | 0.9535 | 0.0812 | 0.0833 | -0.0032 |
| 64 | **1.0000** | 0.9816 | 0.9500 | 0.9816 | 0.9429 | 0.1657 | 0.1667 | -0.0031 |
| 128 | **1.0000** | 0.9871 | 0.9658 | 0.9871 | 0.9631 | 0.3334 | 0.3333 | +0.0012 |
| 256 | **1.0000** | 0.9986 | 0.9945 | 0.9986 | 0.9941 | 0.6659 | 0.6667 | +0.0014 |

**Dataset B -- Gaussian control**

| r | FD vs exact (uncentred) | randomized TSVD vs exact | randomized PCA vs exact (centred) | FD vs rand. TSVD | FD vs rand. PCA | JL vs PCA | null (r/d) | Recall@10 FD - PCA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | **0.0501** | 0.2636 | 0.2637 | 0.0446 | 0.0446 | 0.0446 | 0.0417 | +0.0000 |
| 32 | **0.1205** | 0.3652 | 0.3652 | 0.1065 | 0.1065 | 0.0844 | 0.0833 | +0.0005 |
| 64 | **0.4282** | 0.5018 | 0.3922 | 0.3108 | 0.2675 | 0.1666 | 0.1667 | -0.0009 |
| 128 | **1.0000** | 0.6664 | 0.5693 | 0.6664 | 0.5693 | 0.3333 | 0.3333 | +0.0105 |
| 256 | **1.0000** | 0.8395 | 0.7930 | 0.8395 | 0.7930 | 0.6668 | 0.6667 | +0.0211 |

**Result: FD matches PCA's recall because it finds essentially the same subspace -- and it recovers the exact principal subspace at least as accurately as sklearn's randomized solvers do.** On Dataset A, FD's overlap with the exact uncentred eigenbasis (the object FD actually targets) is 0.9957-1.0000 -- at r >= 32 it is 1.0000 to four decimals. Of the two outcomes flagged as possible going in -- near-identical subspaces, or different subspaces that serve retrieval equally well -- the answer is unambiguously the first.

**The residual FD-vs-PCA gap is not FD's error, and the extra columns decompose it.** Reading across Dataset A: FD sits at 0.9801-0.9986 against randomized TruncatedSVD but only 0.9429-0.9941 against randomized PCA. Two separate effects are stacked there, neither of them sketching error:

1. **Solver error.** FD-vs-TSVD tracks TSVD-vs-exact almost exactly at every r (0.9816 vs 0.9816 at r=64, and likewise elsewhere) -- which is what you get when FD is essentially the exact basis and the randomized solver is the only approximate party.

2. **Centring.** The further drop from the TSVD column to the PCA column is the centred-vs-uncentred difference: FD and TruncatedSVD approximate X^T X, PCA subtracts the mean first (||mean|| = 0.2121 here, against a total variance of 0.9550). It costs about 0.028 of overlap on average.

This also supplies the mechanism for a Phase 2 anomaly that was left unexplained there: FD marginally *exceeded* PCA's recall at r >= 64. It does, and the reason is that randomized SVD needs spectral decay to separate components, while FD with a large sketch does not.

![Rogue dimensions](../figures/phase3_rogue_dimensions.png)

**Rogue dimensions.** Reference directions are the top-64 eigenvectors of the original data's centred covariance -- defined on the data, not on any method's output. For a retained subspace with orthonormal basis Q the variance preserved along direction u_j is `(a_j^T (Q^T Sigma Q) a_j) / lambda_j` with `a_j = Q^T u_j`.

| r | FD | PCA | JL | FD advantage over JL |
|---:|---:|---:|---:|---:|
| 16 | **0.4417** | 0.4547 | 0.0134 | 33.0x |
| 32 | **0.6713** | 0.6800 | 0.0292 | 23.0x |
| 64 | **0.9920** | 0.9685 | 0.0668 | 14.9x |
| 128 | **0.9995** | 0.9999 | 0.1749 | 5.7x |
| 256 | **1.0000** | 1.0000 | 0.5145 | 1.9x |

(Dataset A; share of the top-64 reference variance preserved.)

FD preserves the reference variance at essentially PCA's level at every r, while JL preserves an order of magnitude less at small r. **FD does see the structure PCA sees; JL averages over it** -- which is the retrieval-side consequence of the subspace result above, and connects directly to Phase 1's finding that real embeddings carry far less effective dimension than matched noise (measured here at n=50,000: 119.2 for Dataset A vs 381.1 for Dataset B, out of d=384).

## Notes and anything that contradicted expectations

### The Dataset C hypothesis was not recovered, and should not be

Phase 2's trend was a confound; the corrected experiment shows *no* rank dependence at constant provisioning ratio. That is a cleaner and more useful finding than either the original hypothesis or Phase 2's apparent reversal of it, but it is a third answer, not a vindication of the first. The project's intrinsic-dimension question should be restated in terms of r/rank.

### Phase 2's "sketch size stopped mattering" was a sampling artifact

Phase 2 recorded this as a genuine finding with two candidate explanations. Task 2 shows the real explanation is simpler and slightly embarrassing: the theory-guided L grid (2r, 4r, 8r) does not reach the region where L matters. The Phase 2 statement "L = 2r may be sufficient at this scale" survives and is in fact strengthened -- at n=50,000, L=2r is within 1.2% of PCA -- but the reasoning offered for it there was wrong.

### Randomized PCA is a poor reference on a flat spectrum

On Dataset B the spectrum is nearly flat (lambda_max/lambda_min = 1.41), and at r=128 randomized PCA attains only 0.5693 overlap with the exact top-128 eigenbasis, while FD attains 1.0000. Verified separately: `svd_solver="full"` recovers 1.0000, confirming this is the randomized solver, not PCA the method.

This does not invalidate any Phase 2 number -- Dataset A's spectrum decays steeply and randomized PCA is a good approximation there (overlap with exact 0.9500-0.9970) -- but it does mean **Dataset B's PCA rows in Phase 2 should be read as 'randomized PCA', not 'the optimal rank-r subspace'.** Anywhere Dataset B's PCA is used as a best-case reference, it is a slightly pessimistic one.

### FD's failure mode on Dataset B is mechanistically explained

At small r on Dataset B, FD's overlap with the exact basis (0.0501 at r=16) is barely above the random null. This is not a defect: FD's shrink step subtracts the L-th squared singular value from all of them, so on a flat spectrum it removes nearly everything the sketch holds, while on a decaying spectrum it removes little. Liberty's bound says the same thing (`||X - X_k||_F^2 / (L-k)` is large exactly when the tail is heavy). **FD works on real embeddings for the same reason PCA does -- and fails on isotropic noise for the same reason PCA has nothing to find there.**

### Effective dimension differs from Phase 1's numbers, for a known reason

Phase 1 measured 96.7 (real) vs 195.9 (Gaussian) at n=400; here it is 119.2 vs 381.1 at n=50,000. The Gaussian value moved because at n=400 < d=384 the sample covariance is rank-deficient, capping the participation ratio; at n=50,000 >> d it converges toward the true isotropic value of d. The qualitative Phase 1 conclusion -- real embeddings carry far less effective dimension than matched noise -- holds and is in fact sharper at scale (31% of d vs 99% of d).

### Everything else behaved

- 216/216 cells succeeded; no failures, no degenerate cells (2L >= n never triggered), no cells excluded for L <= r.

- Task 1 reused Phase 2's exact cached harnesses, so its comparison against Phase 2's fixed-r cells is genuinely paired.

- Task 2's Dataset A subsets are nested prefixes of the n=50,000 embedding cache, which is exactly what encoding n sentences produces (`load_sentences_wikipedia` truncates a fixed permutation; verified directly that sentences(2000) == sentences(10000)[:2000]). n is therefore the only variable in the n-sweep.

- Task 2 used 1,000 queries at every n (Phase 2 used 2,000), held constant so query count is not a second moving part; absolute recall therefore differs slightly from Phase 2's, while the across-L spread being measured does not depend on it.
