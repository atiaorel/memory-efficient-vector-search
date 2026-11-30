# JL pilot — findings

**Setup.** 400 sentences from 20 Newsgroups. Three data types at matched n: real
sentence embeddings (`all-MiniLM-L6-v2`, 384d — the real model, no fallback needed),
i.i.d. Gaussian vectors (384d control), and sparse TF-IDF (572d). Gaussian JL maps
scaled by 1/√k, k ∈ {8…256}, 2000 sampled pairs per measurement, 3 projection seeds
averaged, distortion summarised as the 95th percentile of |Δd|/d. Seed fixed, runs in
~35s on CPU.

## Headline: the hypothesis, as stated, is not supported

Real embeddings compress **no better than Gaussian noise**. The curves lie on top of
each other at every k:

| k | real | gaussian | tfidf |
|---:|---:|---:|---:|
| 16 | 0.346 | 0.332 | 0.332 |
| 32 | 0.242 | 0.243 | 0.238 |
| 64 | **0.172** | **0.172** | 0.173 |
| 128 | 0.124 | 0.121 | 0.119 |

Against the bound, for **ε = 0.2**: k_theory = **599**, and k_empirical = **64 for real
embeddings — but also 64 for the Gaussian control** (48 for TF-IDF). Same story at every
ε:

| ε | k_theory | real | gaussian | tfidf |
|---:|---:|---:|---:|---:|
| 0.1 | 2397 | 256 (9.4×) | 256 (9.4×) | 192 (12.5×) |
| 0.2 | 599 | 64 (9.4×) | 64 (9.4×) | 48 (12.5×) |
| 0.3 | 266 | 24 (11.1×) | 24 (11.1×) | 24 (11.1×) |

So there **is** a ~9–12× gap against the textbook bound — but it is not a property of
text. It is the constant in the bound being loose (the union-bound derivation is
conservative, and a p95 criterion is laxer than JL's all-pairs guarantee). The gap is
identical for random noise, so it says nothing about the structure of language.

## Why — and a control that makes it conclusive

There is a clean reason, and it is worth stating because it constrains the whole
research direction. For a fixed pair, ‖R(x−y)‖²/‖x−y‖² is distributed as χ²_k/k
**regardless of the data** — only the *direction* of the difference vector meets R, and a
rotation-invariant Gaussian map treats all directions alike. A percentile over sampled
pairs therefore converges to a data-independent number, whatever the point cloud is.

That leaves cross-pair dependence as the only possible source of a gap. So I added a
fourth, decisive control: **Gaussian data forced into a rank-50 subspace** — intrinsic
dimension of literally 50 inside 384 ambient dims, far more structured than any real
embedding set. It also lands exactly on the same curve (0.347 at k=16, 0.170 at k=64).

The reason is that a rank-50 subspace still has ample room for ~80,000 near-distinct
difference directions. The bound's n-dependence enters as ln(n) — essentially the log of
the *pair count* — and that count is fixed by n alone. Intrinsic dimension would have to
collapse to roughly log(n) before it could move this statistic. **Low intrinsic dimension
cannot help a data-oblivious random projection in this regime**, which is a structural
fact, not a measurement artifact.

## The structure is real — it's just invisible to random projection

Step 4 confirms the embeddings genuinely are low-dimensional: participation ratio
eff_dim = **96.7** for real embeddings vs **195.9** for the Gaussian control (25% vs 51%
of nominal). The structure is there; random projection just cannot see it.

A data-*aware* projection can. Under PCA the two separate decisively:

| k | PCA, real | PCA, gaussian | ratio |
|---:|---:|---:|---:|
| 64 | 0.261 | 0.387 | 1.5× |
| 128 | **0.095** | **0.180** | 1.9× |
| 256 | 0.007 | 0.024 | 3.2× |

At k=128 PCA on real embeddings (0.095) also beats the random projection (0.125), while
PCA on noise (0.180) is much worse than random — exactly the signature of real structure.
(PCA truncation only shrinks distances, so at small k it looks bad on any data; the
informative quantity is the real-vs-Gaussian gap at fixed k.)

## Recommendation: reframe, don't abandon

Don't run the full project as scoped — "real text beats the JL bound under random
projection" is answered, and the answer is no. Three paragraphs of theory plus the
rank-50 control predict that outcome before any experiment, so more corpora, more
embedding models, or a retrieval-task version of the same measurement will reproduce the
null.

The interesting question the pilot *did* surface is the adjacent one: real text
embeddings carry ~2× less effective dimension than matched noise, and that structure is
worth roughly a 2× distortion advantage — but only to projections that adapt to the data.
A reframed project around **data-aware vs data-oblivious dimensionality reduction for
embeddings** (PCA/learned projections vs JL, at matched k, evaluated on retrieval recall)
has a real measured effect behind it. That is where the Recall@k experiment and the
rogue-dimension analysis would actually pay off — a "rogue dimension" is precisely a
direction PCA can exploit and a random map must average over.

One caveat worth carrying forward: n=400 is small, so ln(n) is small and the bound is at
its most forgiving. A larger n would widen the theory-vs-practice gap in the table above
— but it would widen it equally for all data types, so it would not change the
conclusion.

## Files

- `jl_pilot.py` — the pilot (seeded, ~35s, CPU)
- `jl_distortion_vs_k.png` — main plot: distortion vs k, all four data types, p95 and max
- `jl_theory_vs_empirical.png` — k_theory vs k_empirical bars per ε
- `jl_random_vs_pca.png` — where the signal actually lives
- `jl_pilot_results.json` — all numbers
