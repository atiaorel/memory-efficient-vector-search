# Streaming Dimensionality Reduction for Retrieval: JL, Frequent Directions, and Batch PCA

**Course:** Data Streaming Algorithms and Online Learning
**Student Name:** *Orel Atia*
**Project type:** Implementation project

---

## Abstract

Retrieval systems compress high-dimensional vectors before indexing. The data-oblivious
option is a Johnson–Lindenstrauss random projection; the data-aware one, PCA, needs the
whole corpus resident. How much of PCA's advantage survives when the map must instead be
built in one bounded-memory streaming pass, and at what cost? JL, Frequent Directions
(FD), and batch PCA were compared at n = 50,000, d = 384 on real sentence embeddings, a
Gaussian control, and low-rank synthetic data, measuring Recall@K (primary) and distortion
(secondary).

First, JL is provably blind to semantic structure, distorting real embeddings and Gaussian
noise identically. Second, FD's Recall@10 is within 0.0032 of batch PCA at every r tested,
at a tenth of the working memory and five times PCA's wall-clock time. That parity holds
across a 56×-wide band of budgets where batch PCA cannot run at any r. Third, FD matches
because it recovers essentially the exact principal subspace. Finally, at r ≤ 128
distortion ranks the methods opposite to Recall@10, disqualifying it as a retrieval proxy.

---

## 1. Introduction

Retrieval-augmented generation and semantic search reduce to the same primitive: given a
corpus of dense vectors and a query vector, return the nearest neighbours under Euclidean
distance. The corpus is large, the vectors are high-dimensional, and both index size and
query cost scale with the dimension, so systems compress the representation before
indexing. The course covers the data-oblivious way to do this — random projection under
the Johnson–Lindenstrauss lemma (Lecture 7; Johnson & Lindenstrauss, 1984) — motivated by
exactly this setting: a database of document vectors, a stream of queries, and a
requirement for fast nearest-neighbour answers.

The data-aware alternative, PCA, is not a streaming algorithm: it needs the entire corpus
resident before it can produce a basis. Hence the question:

> **How much of the retrieval-quality advantage of data-aware dimensionality reduction
> survives under streaming constraints, and at what cost in time and memory?**

The streaming data-aware method used here is Frequent Directions (FD; Liberty, 2013), a
deterministic matrix sketch whose state does not grow with the number of vectors seen.

**The central finding is that essentially all of it survives.** On n = 50,000 real
sentence embeddings, FD's Recall@10 tracks batch PCA's to within 0.0032 at every reduced
dimension tested — against a JL-to-PCA gap of 0.2152 at r = 128 — while holding roughly a
tenth of the working state.
The cost is wall-clock time, not quality: FD is about five times slower than PCA at
r = 128. The gap that does open is between the data-aware methods and JL, at 0.4472 for JL
against 0.6624 for PCA at r = 128.

The project sits at the intersection of three course themes: random projections
(Lecture 7), matrix sketching, and nearest-neighbour search under a metric (Lecture 7,
slides 26–27). It also extends the lectures' own worked JL example, which reduces a
7,528 × 10,000 TF-IDF matrix built from 20 Newsgroups articles to 893 dimensions at
ε = 0.1 and compares text-classification accuracy under a Fast JL transform against PCA
(Lecture 7, slides 33–34). That example makes two choices this project changes: it
measures a *classification* task rather than retrieval, and it compares JL against a
*batch* data-aware method, so it says nothing about the streaming case. The 20 Newsgroups
corpus is used here too, at the validation scale (Section 3), with dense sentence
embeddings replacing TF-IDF and Recall@K replacing accuracy.

---

## 2. Background

### 2.1 Johnson–Lindenstrauss random projection

The JL lemma as stated in Lecture 7 (slide 28), in this report's notation: for any
0 < ε < 1 and 0 < δ < ½ there is an efficiently computable random linear mapping
φ : ℝ^d → ℝ^r with r = O(ε⁻² log(N/δ)) such that with probability 1 − δ, for every pair
x, y in a set X of N points,

    (1 − ε)‖x − y‖ ≤ ‖φ(x) − φ(y)‖ ≤ (1 + ε)‖x − y‖.

Two properties matter here: r depends on the number of points and the accuracy, not on the
original dimension d; and — central to Section 4.1 — the map makes no use of the data,
since φ is drawn before any vector is seen. The implementation here is the dense Gaussian
construction, a d × r matrix of i.i.d. N(0,1) entries scaled by 1/√r, applied in one
streaming pass with O(dr) state. Faster constructions exist: the Fast JL transform of
Ailon & Chazelle (2006) cuts the per-vector cost from O(dr) to O(d log d) and is the
variant the lecture's 20 Newsgroups example uses. They change the constant, not the
data-obliviousness, which is the property under test. Empirical behaviour of JL transforms
in practice has been studied directly (Venkatasubramanian & Wang, 2011).

Lecture 7 (slide 24) frames the contrast this project measures: JL gives a worst-case
per-pair guarantee for a dimension you do not choose, while SVD gives the best possible
embedding on average for a dimension you do choose.

### 2.2 Frequent Directions

Frequent Directions (Liberty, 2013) adapts the Frequent-Items counter algorithm to
matrices. The mechanism, stated plainly:

The sketch is a buffer of 2L rows in ℝ^d, initialised to zero, where L is the **sketch
size** — a parameter entirely separate from the reduced dimension r. Rows of the data
matrix arrive one at a time (in the implementation, in chunks) and are written into free
buffer slots. When the buffer fills:

1. Compute the SVD of the buffer, giving singular values σ₁ ≥ σ₂ ≥ … in descending order
   and right singular vectors V.
2. Let Δ = σ_L², the L-th squared singular value. Replace every squared singular value
   σ_i² by max(σ_i² − Δ, 0) — the **shrinkage** step.
3. Rebuild the buffer from the shrunk singular values and V.

Because the singular values are sorted, shrinking by σ_L² sends every row from the L-th
onward to exactly zero, so the buffer emerges at most half full and can absorb another L
rows before the next SVD; one SVD fires per L rows amortised, not per row. The analogy to
Frequent-Items is direct: that algorithm periodically deletes ℓ *different* items — ℓ
being the source papers' notation for the sketch size, written L here — and this one
periodically removes ℓ *orthogonal directions*, so the sketch's Frobenius norm falls
faster than its projection onto any single direction can, and no direction is ever reduced
by too much (Liberty, 2013, §1).

The guarantee, for a sketch B of a stream A with ℓ = ⌈1/ε⌉ rows (Liberty, 2013,
Claim 1):

    A^T A ⪰ B^T B    and    ‖A^T A − B^T B‖ ≤ ε · tr(A^T A) = ε‖A‖_F²,

so the covariance error falls as 1/ℓ in the sketch size.

Equivalently, for every unit vector x, ‖Ax‖² ≥ ‖Bx‖² ≥ ‖Ax‖² − ε‖A‖_F². Two features
distinguish this from the random-projection guarantee: it is **deterministic** — no
failure probability, no seed — and it constrains the covariance structure, which is what a
data-aware projection needs, rather than individual pairwise distances. The amortised
buffer-doubling variant used here weakens the constant but not the form (Liberty, 2013,
§2.1); sketches are also mergeable (Liberty, 2013, §2.2), a property this work does not
exploit.

FD therefore delivers a bounded-memory, single-pass, deterministic approximation to A^T A;
the retrieval basis is the top-r right singular vectors of the final sketch. Three
consequences recur below: memory is 2Ld floats and contains no n term; accuracy improves
with L; and L must exceed r for the bound to say anything about a rank-r readout.

A later analysis sharpens this. Ghashami, Liberty, Phillips & Woodruff (2016, Theorem 1.1)
show that for any k < ℓ the same sketch satisfies

    A^T A − B^T B ⪰ 0    and    ‖A^T A − B^T B‖₂ ≤ ‖A − A_k‖_F² / (ℓ − k),

where A_k is the best rank-k approximation of A — a residual-norm bound that reduces to
the looser ‖A‖_F² / (ℓ − k) since ‖A − A_k‖_F ≤ ‖A‖_F. Both forms are what
`code/methods.py` checks the empirical spectral error against, and both held at every
tested (L, k) during validation.

### 2.3 Batch PCA as the data-aware reference

PCA is the unconstrained reference: the retrieval quality achievable if the streaming
constraint is dropped. It computes the top-r eigenvectors of the centred covariance of
the full matrix, requiring all n × d values resident simultaneously, so it is not a
streaming algorithm in the sense of the course — neither pass-efficient nor sublinear in
n — and it appears here only to bound what FD gives up.

Two implementation points matter for reading the results. FD approximates the
**uncentred** Gram matrix X^T X whereas PCA subtracts the mean first, so uncentred
TruncatedSVD is the apples-to-apples batch reference for FD; both are run and reported.
And both batch methods use scikit-learn's randomized SVD solver, itself an approximation
— a caveat with consequences on one dataset (Sections 4.3 and 5).

---

## 3. Methodology

### 3.1 Three methods behind one interface

All four reducers (JL, FD, TruncatedSVD, PCA) are exposed through one call,
`reduce(method, X, r, **kwargs)` in `code/methods.py`, returning the reduced matrix with
wall-clock time, an operation count, SVD calls, an analytic working-state figure, and a
pass count — so every method is measured by the same instrument on the same inputs. Pass
counts are recorded honestly: FD builds its sketch in one streaming pass, but producing
the n × r output needs a second, because the basis is unknown until the stream ends. That
pass needs only O(dr) state and never holds the full matrix, so the bounded-memory claim
stands, but the record says `n_passes = 2`.

### 3.2 Two measurements, kept separate

Recall@K is the **primary** measurement: the fraction of each query's true K nearest
neighbours, computed exactly in the original dimension d, that are recovered among its K
nearest neighbours in the reduced space. Distance distortion — the 95th percentile of
|d_proj − d_orig| / d_orig over sampled pairs — is **secondary**.

The separation is deliberate. Distortion is a statement about geometry, Recall@K about the
retrieval task, and a method can preserve distances well while reshuffling which points
are nearest. Section 4.2.4 shows this is not hypothetical here.

### 3.3 Datasets

Three datasets at matched n = 50,000 and d = 384, each with a distinct role:

- **Dataset A — real sentence embeddings.** 50,000 sentences from Simple Wikipedia (one
  per article), embedded with `all-MiniLM-L6-v2` (d = 384): the realistic test case. The
  20 Newsgroups corpus of the lectures' JL example is used at the validation scale
  (n = 400) with the same sentence-selection rule; it caps at roughly 11,000 usable
  sentences, which is why the headline scale uses Wikipedia.
- **Dataset B — Gaussian control.** i.i.d. N(0,1) at matched n and d. No structure to
  exploit, so any data-aware advantage here is an artefact and any method that appears to
  find structure is measuring noise.
- **Dataset C — calibrated low-rank synthetic.** X = ZW + ηE with an explicitly
  constructed intrinsic rank: the ceiling case for linear methods, since the structure is
  exactly a linear subspace. The noise scale η = 1.0 was chosen in advance by a fixed rule
  — the largest η still producing a singular-value knee ratio above 5.0 at the configured
  rank — so the dataset cannot silently degenerate into Dataset B.

### 3.4 Streaming model and the basis-drift scoping decision

FD sees each vector once, in a fixed order, holding only its 2L × d buffer. Retrieval is
evaluated **after the stream ends**, using the final basis applied to the whole corpus.
This is a deliberate scope restriction: evaluating retrieval *during* the stream would
confound the quality of the representation the sketch converges to with the drift of the
basis while it is still converging, which changes the coordinates of vectors already
indexed. This project isolates the first; the second is a separate research question
(Sections 5 and 6).

### 3.5 Scale

n = 50,000 is not arbitrary. At the validation scale of n = 400, FD's buffer (2L rows) is
larger than the dataset for 5 of the 11 theory-guided (r, L) combinations, so it never
fills, no SVD fires, and FD reduces exactly to TruncatedSVD — the streaming constraint
does not bind and cannot be measured; the sketch at L = 256 occupies 1.50 MB against a
1.2 MB dataset. At n = 50,000 the same sketch is 1.50 MB against 146.5 MB of data, FD
fired 194 SVD calls over the stream, and no cell in either grid was degenerate. Since FD's
memory is independent of n while the corpus is linear in n, n = 50,000 is a *lower bound*
on FD's advantage, not a best case.

### 3.6 Experimental controls

The grid swept r ∈ {16, 32, 64, 128, 256, 384} × 3 seeds × 4 methods × 3 datasets, with
FD's primary sketch size locked in advance at L = min(4r, d) and L swept separately so it
never contaminated the fixed-r comparison. Ground truth is **exact**: the true K nearest
neighbours of each of 2,000 queries by exhaustive search in dimension d, chunked so no
distance block exceeds 64 MB, computed once per dataset and shared with the query set
across every method/r/L/seed cell — a paired comparison, not independently resampled.
Distortion uses a fixed shared sample of 200,000 pairs, and Recall@K for K ∈ {1, 5, 10} is
read off one K = 10 exact-kNN pass. Seeds {0, 1, 2} were fixed before the run and not
adjusted afterwards; FD's standard deviation is exactly zero everywhere because it is
deterministic and ignores the seed it is passed. All 252 main-grid and all 216 follow-up
cells succeeded. Quantities quoted in the prose are computed from the full-precision
results and rounded only for display, so subtracting two rounded table entries can differ
from a quoted difference in the last digit.

A data-loading bug — a raw `numpy.memmap` call that ignored the 128-byte `.npy` header and
so shifted every element — was found and corrected before the final results were produced,
and the corrected run was verified by cross-phase consistency, its JL Recall@10 at r = 128
landing within 0.01 of the independently computed reference value from the earlier
full-scale confirmation run.

The follow-up grid's parameters were chosen after seeing the main grid's results, so it is
treated as exploratory: where its numbers sit beside the main grid's, the locked main-grid
result is primary.

---

## 4. Results

### 4.1 Does data-oblivious projection exploit semantic structure at all?

Real sentence embeddings occupy far fewer effective dimensions than their ambient 384, and
a data-oblivious projection makes no use of that. Under JL, real embeddings and matched
Gaussian noise are distorted identically. At the validation scale (n = 400, r = 128, all
79,800 pairs, mean over 3 seeds) the
95th-percentile distortion under JL is 0.122 on real embeddings and 0.124 on the Gaussian
control, a gap of 0.0014; the same measurement under PCA separates them, at 0.097 against
0.183, a gap of 0.0857. The structure is real — the participation ratio (a
variance-weighted effective-dimension count) at n = 50,000 is 119.2 for Dataset A against
381.1 for Dataset B out of d = 384, so real embeddings occupy 31% of the nominal dimension
against noise's 99% — and a data-aware map sees it while a data-oblivious one does not.

![Distortion vs r by dataset](../figures/stageA_distortion_vs_r.png)

*Validation scale, n = 400.* The JL curve is the same in all three panels; only the
data-aware curve moves.

This is structural, not a property of this corpus. For a fixed pair of points,
‖R(x − y)‖² / ‖x − y‖² under a Gaussian random projection into r dimensions follows a
χ²_r / r distribution that does not depend on the data at all: only the *direction* of the
difference vector meets R, and a rotation-invariant Gaussian map treats every direction
alike, so a percentile over sampled pairs converges to a data-independent quantity
whatever the point cloud looks like. The only remaining route to a data-dependent effect
is dependence *across* pairs, which would require the cloud to be confined to a subspace
so small that its ~n²/2 difference vectors could not point in many distinct directions.

Dataset C rules that route out. It is a rank-50 subspace inside d = 384 — an intrinsic
dimension far lower than any real embedding set — and the right-hand panel above shows JL
landing on the same curve as on full-rank noise while the data-aware methods separate
sharply; at n = 50,000 the same control gives JL a Recall@10 of 0.3330 at r = 128 against
0.9824 for the data-aware methods. A rank-50 subspace still has ample room for the
distinct difference directions the argument needs, and the JL bound's dependence on the
number of points — N in §2.1's statement of the lemma, n throughout the rest of this
report — enters only as log n: the ~n²/2 pairs contribute 2 log n, the factor of 2
absorbed by the O(·). That is fixed by n alone; intrinsic dimension would have to collapse
to roughly log n before it could move this statistic.

Any advantage the data-aware methods show below is therefore an advantage of *being
data-aware*, which no better random projection recovers.

### 4.2 How much of PCA's advantage does streaming FD recover, and at what cost?

#### 4.2.1 Retrieval quality

Forcing the data-aware map into one bounded-memory streaming pass turns out to cost no
retrieval quality at n = 50,000. Recall@10 on Dataset A, mean ± std over 3 seeds, at FD's
locked primary sketch size:

| r | JL | FD (L = min(4r, d)) | TruncatedSVD | PCA |
|---:|---|---|---|---|
| 16 | 0.0615 ± 0.0015 | 0.1489 ± 0.0000 | 0.1486 ± 0.0006 | 0.1511 ± 0.0006 |
| 32 | 0.1492 ± 0.0027 | 0.2632 ± 0.0000 | 0.2629 ± 0.0016 | 0.2664 ± 0.0016 |
| 64 | 0.2894 ± 0.0012 | 0.4137 ± 0.0000 | 0.4129 ± 0.0013 | 0.4168 ± 0.0019 |
| 128 | 0.4472 ± 0.0068 | 0.6636 ± 0.0000 | 0.6615 ± 0.0014 | 0.6624 ± 0.0011 |
| 256 | 0.5833 ± 0.0026 | 0.9209 ± 0.0000 | 0.9194 ± 0.0002 | 0.9194 ± 0.0004 |
| 384 | 0.6466 ± 0.0034 | — | 1.0000 ± 0.0000 | 0.9804 ± 0.0012 |

![Recall@10 vs r, all three datasets](../figures/phase2_recall_vs_r.png)

FD never sits *between* JL and the batch methods, which was the expected outcome going in.
It sits on top of them. Read off the table above — that is, at the locked primary L — the
signed differences on Dataset A are −0.0022, −0.0032, −0.0031, +0.0012, +0.0014 against
PCA at r = 16 … 256, and +0.0002, +0.0004, +0.0008, +0.0021, +0.0015 against
TruncatedSVD. FD is at or above TruncatedSVD at every r, below PCA at r ≤ 64 and above it
at r ≥ 128, and its largest shortfall anywhere is 0.0032 — against a JL-to-PCA gap of
0.2152 at r = 128.

These differences are small but not pure seed noise: each is one to four times PCA's own
seed-to-seed standard deviation, which ranges from 0.0004 to 0.0019 across
the grid. The sign flip is systematic, and Section 4.3 accounts for both halves of it. The
statement is therefore not that FD recovers most of the data-aware advantage but that at
this scale it recovers all but 0.003 of it.

FD has no entry at r = d = 384 because Liberty's construction requires L > r and L is
capped at d. JL's 0.6466 at r = d is correct: a square Gaussian matrix is invertible but is
not an isometry, so it still moves distances and neighbours still reshuffle.

#### 4.2.2 Cost

What FD pays for that quality is time rather than accuracy. At r = 128 on Dataset A:

| method | wall time (s) | working state (MB) | passes |
|---|---:|---:|---|
| JL | 0.36 ± 0.02 | 12.38 | 1 |
| FD (L = 384) | 24.79 ± 0.33 | 14.62 | 2 |
| TruncatedSVD | 8.68 ± 0.55 | 146.86 | batch |
| PCA | 4.99 ± 0.11 | 146.86 | batch |

FD is 5.0× PCA's wall clock and 2.9× TruncatedSVD's, at 10.0× less working state. The
time cost is intrinsic to the mechanism: FD fires an SVD of a 2L × d buffer once per L
rows, 194 times over the stream, where the batch methods run one randomized SVD.

The working-state column is the analytic figure for the algorithm's own state, excluding
the n × r output every method produces identically. Measured peak resident set size is
recorded per cell but is the wrong number for FD: it counts memory-mapped corpus pages the
OS has faulted in and not yet evicted, which FD accumulates as it streams even though it
never needs them simultaneously, producing a backwards ordering (141.8 MB at L = 256
against 63.6 MB at L = 384). The analytic figure is the defensible measure and reproduces
the recorded values to 0.000000 MiB.

#### 4.2.3 The memory-feasibility boundary

**Question: under a fixed memory budget, which method gives the best retrieval, and how
does the answer change as the budget shrinks?**

The natural way to answer this would be a trade-off curve: sweep a memory budget, plot the
best recall achievable within it. That framing would misrepresent this comparison. At
n = 50,000, batch PCA's working memory is 146.86 MiB, of which 146.48 MiB — 99.7% — is the
dataset held resident; only 0.38 MiB is the r-dependent basis, so across a 24× change in r
the footprint moves from 146.53 to 147.61 MiB, a change of 0.7%. Lowering the budget
therefore does not buy "PCA at a smaller r": below roughly 146.5 MiB there is no r at
which batch PCA runs at all, because the binding constraint is dataset residency, which r
does not touch. A curve through that region would imply a graceful degradation that does
not exist. The honest object is a **boundary**.

![Memory-budget feasibility boundary](../figures/memory_budget_feasibility.png)

Streaming working-memory floors at n = 50,000, d = 384, r = 128, dropping the 12.0 MiB
chunk buffer (a tunable of the I/O loop, not a property of any algorithm):

| budget | methods that can run | best Recall@10 |
|---|---|---:|
| < 0.375 MiB | none | — |
| 0.375 – 2.625 MiB | JL only | 0.4472 |
| **2.625 – 146.859 MiB** | **JL + FD** | **0.6636** |
| ≥ 146.859 MiB | JL + FD + PCA / TruncatedSVD | 0.6636 (FD), 0.6624 (PCA) |

The middle band is the result: a 56×-wide range of memory budgets across which FD attains
PCA-level retrieval quality and batch PCA cannot run at any r. FD's recall there is not a
degraded fallback — at 0.6636 it is 0.0012 above PCA's, comparable to PCA's own
seed-to-seed standard deviation of 0.0011 at this r. Crossing the 146.859 MiB threshold
buys no recall, only wall-clock time (4.99 s against 24.79 s).

The band widens with corpus size, which follows from the formulas rather than from a
measurement. FD's floor is 8(2Ld + dr) bytes — a function of L, r and d only, with **no
n term** — while PCA's is 8(nd + dr), linear in n. At n = 500,000, PCA's floor is
1,465 MiB while FD's is unchanged at 2.625 MiB, a 558× band. That is exact arithmetic on
the formulas validated above, labelled as arithmetic in the figure; the property it rests
on was measured, in that FD's sketch occupied 1.50 MiB at both n = 400 and n = 50,000.

FD's threshold could be lowered further at no measured cost: L = 256 gives a 1.875 MiB
floor and Recall@10 of 0.6637. A sweep of L down to L/r = 1.25 located where sketch size
starts to matter — at n = 50,000 and r = 64, FD reaches 0.9746 / 0.9869 / 0.9991 of PCA's
recall at L/r = 1.25 / 1.5 / 2 — so the threshold sits just above L = r, below the range
the theory-guided grid (L/r ∈ {2, 4, 8}) sampled. L = 2r suffices at this scale.

#### 4.2.4 Distortion and recall disagree for r ≤ 128

**Question: does preserving distances well imply preserving neighbours well?**

Not over the range where a compression decision is actually made. On Dataset A:

| r | JL distortion | PCA distortion | JL Recall@10 | PCA Recall@10 |
|---:|---:|---:|---:|---:|
| 16 | **0.3478** | 0.6629 | 0.0615 | **0.1511** |
| 128 | **0.1227** | 0.1826 | 0.4472 | **0.6624** |
| 256 | 0.0866 | **0.0253** | 0.5833 | **0.9194** |
| 384 | 0.0709 | **0.0000** | 0.6466 | **0.9804** |

![Distortion vs Recall@10 divergence](../figures/phase2_distortion_recall_divergence.png)

**The precise claim, stated with its bounds: at every r ∈ {16, 32, 64, 128}, JL has the
lower (better) distortion and the lower (worse) Recall@10, and PCA the reverse. At
r ∈ {256, 384} the divergence closes and PCA wins both metrics outright.** It is not a
universal inversion, and it is not claimed as one.

The mechanism is that truncation to a subspace only ever *shrinks* distances, so a
data-aware map with a small r takes a systematic geometric penalty on every pair while a
random projection distributes its error symmetrically. Recall@K is indifferent to uniform
shrinkage; it depends only on the ordering of neighbours, which the data-aware subspace
preserves and the random one does not.

The bounded range is enough to disqualify distortion as a retrieval proxy, because
r ≤ 128 is under a third of the ambient dimension and is exactly where a real compression
decision would be made. At r = 128 the two metrics disagree by 0.0599 of distortion in
JL's favour and 0.2152 of Recall@10 in PCA's. Measuring only distortion — the natural
choice, given that the JL guarantee is a statement about distances — would have yielded
the conclusion that random projection compresses these embeddings better than PCA does,
the opposite of the retrieval result.

### 4.3 Why does FD match PCA?

Two explanations were possible going in: FD finds the same subspace PCA does, or it finds a
different one that happens to serve retrieval equally well. The measurements point to the
first. Subspace overlap is measured as ‖V_a^T V_b‖_F² / r — zero for orthogonal
subspaces, one for identical, with expectation r/d for a random subspace. Each method is
scored against the **exact** eigenbasis it is trying to approximate, not merely against
PCA's output, because scikit-learn's randomized solver is itself an approximation. On
Dataset A:

| r | FD vs exact (uncentred) | randomized TSVD vs exact | randomized PCA vs exact | JL vs PCA | random-subspace null (r/d) |
|---:|---:|---:|---:|---:|---:|
| 16 | 0.9957 | 0.9975 | 0.9970 | 0.0442 | 0.0417 |
| 32 | 0.9999 | 0.9803 | 0.9769 | 0.0812 | 0.0833 |
| 64 | 1.0000 | 0.9816 | 0.9500 | 0.1657 | 0.1667 |
| 128 | 1.0000 | 0.9871 | 0.9658 | 0.3334 | 0.3333 |
| 256 | 1.0000 | 0.9986 | 0.9945 | 0.6659 | 0.6667 |

![Subspace overlap](../figures/phase3_subspace_overlap.png)

FD recovers the exact uncentred eigenbasis to four decimal places at every r ≥ 32. JL sits
exactly on the random-subspace null at every r — 0.3334 against a null of 0.3333 at
r = 128 — which is Section 4.1's argument restated in subspace geometry.

**The residual FD-versus-PCA difference is not FD's error.** Two effects decompose it,
neither of them sketching error. **Solver error**: FD's overlap with randomized
TruncatedSVD tracks TruncatedSVD's own overlap with the exact basis almost exactly at
every r — 0.9816 against 0.9816 at r = 64 — which is what happens when FD is essentially
the exact basis and the randomized solver is the only approximate party. **Centring**: the
further drop from the TruncatedSVD column to the PCA column is the centred-versus-
uncentred difference, since FD and TruncatedSVD approximate X^T X while PCA subtracts the
mean first (‖mean‖ = 0.2121 against a total variance of 0.9550), costing about 0.028 of
overlap on average. This also explains the sign flip in Section 4.2.1 — FD marginally
exceeding PCA's recall at r ≥ 128: randomized SVD needs spectral decay to separate
components, and FD with a large sketch does not, so once FD's own overlap with the exact
basis saturates at 1.0000 the solver becomes the limiting party.

The retrieval-side consequence is visible in the variance each method retains along
directions defined on the data rather than on any method's output — the top-64
eigenvectors of the original data's centred covariance (Dataset A):

| r | FD | PCA | JL |
|---:|---:|---:|---:|
| 16 | 0.4417 | 0.4547 | 0.0134 |
| 32 | 0.6713 | 0.6800 | 0.0292 |
| 64 | 0.9920 | 0.9685 | 0.0668 |
| 128 | 0.9995 | 0.9999 | 0.1749 |
| 256 | 1.0000 | 1.0000 | 0.5145 |

FD preserves the reference variance at PCA's level throughout, while JL preserves 33×
less at r = 16 and 5.7× less at r = 128. FD sees the structure PCA sees; JL averages over
it.

The Gaussian control confirms this is a property of the data, not of FD. On Dataset B FD's
overlap with the exact basis is 0.0501 at r = 16, barely above the random null — the
shrinkage step behaving as the bound predicts, since subtracting the L-th squared singular
value removes nearly everything the sketch holds on a flat spectrum and little on a
decaying one. **FD works on real embeddings for the same reason PCA does, and fails on
isotropic noise for the same reason PCA has nothing to find there.**

### 4.4 What governs the size of the data-aware advantage?

The hypothesis going in was that the data-aware advantage grows as the data's intrinsic
dimension falls. The initial sweep varied intrinsic rank ∈ {10, 50, 150} on Dataset C at a
fixed r = 128
and found the JL-versus-data-aware Recall@10 gap *narrowing* as rank fell: +0.685 at
rank 150, +0.649 at rank 50, +0.318 at rank 10. That sweep confounded two variables. With
r held fixed, the provisioning ratio r/rank swung from 0.85 to 12.80 across it, so the
generosity of the output dimension relative to the true rank moved along with the rank
itself. At rank 150, r = 128 is smaller than the true rank and even PCA must discard real
structure; at rank 10, r = 128 is over-provisioned for both PCA and JL, which is why JL's
own recall rises as rank falls even though JL never adapts to the data.

Re-running with r scaled to rank, at two fixed ratios, on the same corpora and the same
cached query sets and ground truth, separates them:

| configuration | rank | r | r/rank | JL | mean(FD, TSVD, PCA) | gap |
|---|---:|---:|---:|---|---:|---:|
| fixed r = 128 (confounded) | 10 | 128 | 12.80 | 0.5912 | 0.9095 | +0.3183 |
| fixed r = 128 (confounded) | 50 | 128 | 2.56 | 0.3330 | 0.9825 | +0.6494 |
| fixed r = 128 (confounded) | 150 | 128 | 0.85 | 0.1387 | 0.8239 | +0.6852 |
| r = 1× rank | 10 | 10 | 1.00 | 0.0610 | 0.8868 | +0.8258 |
| r = 1× rank | 50 | 50 | 1.00 | 0.1403 | 0.9789 | +0.8386 |
| r = 1× rank | 150 | 150 | 1.00 | 0.1661 | 0.9925 | +0.8263 |
| r = 2× rank | 10 | 20 | 2.00 | 0.1831 | 0.8892 | +0.7061 |
| r = 2× rank | 50 | 100 | 2.00 | 0.2756 | 0.9812 | +0.7057 |
| r = 2× rank | 150 | 300 | 2.00 | 0.3037 | 0.9954 | +0.6917 |

![Dataset C corrected](../figures/phase3_datasetC_corrected.png)

**With the ratio held constant, the gap is flat across intrinsic rank.** At r = 1× rank it
spans 0.8258–0.8386, a spread of 0.0128 across a 15× change in rank; at r = 2× rank it
spans 0.6917–0.7061, a spread of 0.0144. The confounded sweep showed a spread of 0.3670
over the same rank levels. Plotted against r/rank, points from all three rank levels
collapse onto one curve, peaking near r/rank = 1.

The corrected answer is a third thing, neither the original hypothesis nor the apparent
reversal of it: at n = 50,000 the data-aware advantage over JL is essentially independent
of intrinsic rank and is governed instead by how generously r is provisioned relative to
that rank. This is a methodological refinement — the first sweep varied one quantity while
a second moved with it; the correction was to hold the ratio fixed. The
intrinsic-dimension question should be restated in terms of r/rank.

---

## 5. Discussion and limitations

**Linearity.** JL, FD, and PCA are all linear maps. Dataset C is the ceiling case for that
class — its structure is exactly a linear subspace, and the data-aware methods recover
essentially all of it (Recall@10 of 0.9925 at r = 1× rank = 150), while on Dataset A they
reach 0.6624 at r = 128 and 0.9194 at r = 256. If semantic structure in sentence
embeddings is partly nonlinear, no method here captures that part. The distance between
those two sets of numbers bounds what a *linear* data-aware method leaves on the table,
but does not separate nonlinearity from other real-versus-synthetic differences.

**The randomized-SVD baseline.** Both batch references use scikit-learn's randomized
solver. On Dataset B the spectrum is nearly flat (λ_max/λ_min = 1.41) and randomized PCA
attains only 0.5693 overlap with the exact top-128 eigenbasis while FD attains 1.0000;
`svd_solver="full"` recovers 1.0000, confirming this is the solver and not PCA the method.
**This affects Dataset B's comparisons only** — there PCA is a slightly pessimistic
best-case reference, and FD's apparent margin over it (up to +0.0211 of Recall@10 at
r = 256) is a margin over randomized PCA. **It does not affect Dataset A**, whose spectrum
decays steeply and where randomized PCA's overlap with the exact basis is 0.9500–0.9970.
Every headline claim here is a Dataset A claim.

**IncrementalPCA was not evaluated.** The memory-feasibility claim of Section 4.2.3 is
therefore scoped to batch PCA as implemented — scikit-learn's randomized solver on a fully
resident matrix. Out-of-core and incremental variants occupy a different point on the
memory axis and were never in the grid. The defensible statement is "the batch PCA
reference used throughout this project is unavailable below 146.9 MiB", not "no PCA-like
method is".

**Absolute scale.** 146.9 MiB is well within any modern machine's memory, so at n = 50,000
the constraint demonstrated here is structural rather than operationally binding: it
establishes that PCA's footprint is dataset residency and does not respond to r, and that
FD's does not respond to n. It becomes binding at millions of vectors — at n = 500,000 the
floor is already 1,465 MiB — but that follows from the formula, not from measurement.

**Basis drift.** Retrieval is measured after the stream ends (Section 3.4). The results
say what quality the converged streaming representation delivers, and nothing about what a
live system experiences while the basis is still moving and indexed vectors carry stale
coordinates.

**One unresolved result.** In the sketch-size sweep, normalised by PCA's recall, the
n = 10,000 point at r = 32 sits above the n = 2,000 point before dropping at n = 50,000 —
non-monotone, where the r = 64 series is monotone. Part of the cause is a moving
denominator: FD reaches 0.983 of PCA at n = 10,000 and 1.002 of it at n = 50,000. Three
seeds could not settle whether the inversion is real or sampling noise, so the monotone
claim is made on absolute recall only, where it holds at both r. Three seeds generally
give a noisy estimate of spread rather than a precise interval; the FD-versus-PCA
differences (≤ 0.0032) are one to four times that spread, and the JL-versus-PCA gap at
r = 128 (0.2152) is two orders of magnitude larger than either.

---

## 6. Conclusions and future work

**The research question, answered directly:** at n = 50,000 in d = 384, essentially all of
the retrieval-quality advantage of data-aware dimensionality reduction survives the
streaming constraint. Frequent Directions matches batch PCA's Recall@10 to within 0.0032
at every reduced dimension tested, at roughly a tenth of the working memory and roughly
five times PCA's wall-clock time. It does so because it recovers the exact principal subspace
rather than an approximation that happens to work — matching the exact uncentred
eigenbasis to four decimal places at every r ≥ 32 — whereas JL sits exactly on the
random-subspace null and
cannot exploit structure at all, by a chi-squared invariance argument no choice of random
projection circumvents. The practical consequence is a feasibility boundary rather than a
trade-off: across a 56×-wide band of memory budgets at this scale, widening proportionally
to n, FD delivers PCA-level retrieval where batch PCA cannot run at any r.

Four directions follow:

1. **IncrementalPCA and out-of-core PCA.** Placing incremental variants on the same memory
   axis would establish whether FD's band holds against *all* PCA-like methods or only
   against the batch reference to which it is currently scoped.
2. **Online retrieval under basis drift.** Measuring Recall@K *during* the stream, with
   vectors indexed under earlier bases, would answer the question scoped out here — and it
   is the question a live retrieval system actually asks.
3. **Finer characterisation of the L threshold.** The sweep located the transition just
   above L = r but did not resolve its shape and left one non-monotone point unsettled;
   more seeds and a denser grid in L/r ∈ [1, 2] would settle both.
4. **Nonlinear data-aware sketching.** Every method here is linear. Whether a streaming
   sketch of nonlinear structure can beat FD on real embeddings is open, and Dataset A's
   distance from Dataset C's ceiling is the budget available for it to win.

---

## 7. References

Ailon, N., & Chazelle, B. (2006). Approximate nearest neighbors and the fast
Johnson–Lindenstrauss transform. In *STOC '06*, 557–563. Journal version: *SIAM Journal on
Computing*, 39(1), 302–322, 2009. — §2.1: the Fast JL transform, the variant used in the
course's 20 Newsgroups example (Lecture 7, slides 33–34, 39).

Ghashami, M., Liberty, E., Phillips, J. M., & Woodruff, D. P. (2016). Frequent Directions:
Simple and deterministic matrix sketching. *SIAM Journal on Computing*, 45(5), 1762–1792.
Preprint: arXiv:1501.01711. — §2.2: Theorem 1.1, the residual-norm covariance bound
‖A^T A − B^T B‖₂ ≤ ‖A − A_k‖_F² / (ℓ − k), which the implementation checks against and
which refines Liberty (2013).

Johnson, W. B., & Lindenstrauss, J. (1984). Extensions of Lipschitz mappings into a Hilbert
space. *Contemporary Mathematics*, 26, 189–206. — §2.1: the random-projection guarantee, in
the form stated in Lecture 7, slide 28.

Liberty, E. (2013). Simple and deterministic matrix sketching. In *KDD '13*, 581–588.
Preprint: arXiv:1206.0594. — §§2.2, 4.2, 4.3: the Frequent Directions algorithm
(Algorithm 1), its guarantee (Claim 1), the amortised buffer variant (its §2.1), and
sketch mergeability (its §2.2).

Venkatasubramanian, S., & Wang, Q. (2011). The Johnson–Lindenstrauss transform: An
empirical study. In *ALENEX '11*, 164–173. — §2.1: prior empirical study of JL transforms
in practice.

Yehezkel, A. (2026). *Data Streaming Algorithms*, Lecture 7: Dimensionality reduction, the
JL lemma, and JL in practice. Course lecture slides. — §§1, 2.1. Slide 24 (JL versus
SVD), slide 28 (JL lemma statement), slides 26–27 (kNN and clustering as metric problems),
slides 33–34 (the 20 Newsgroups text-classification example: the baseline list including
PCA on slide 33, the dataset and results on slide 34).
