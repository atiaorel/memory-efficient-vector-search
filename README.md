# Memory-Efficient Vector Search: Streaming Dimensionality Reduction for Retrieval

Search systems compress embedding vectors before indexing them. The best-known data-aware method, PCA, needs the whole
dataset in memory at once. This project asks how much search quality is lost when the compression has to be learned
**in one streaming pass with a fixed, small memory budget**, and what that costs in time and memory.

Three methods are compared behind one interface, on the same data, with the same measurements:

| Method | Learns from the data? | Streaming? | Memory |
|---|---|---|---|
| Random projection (Johnson–Lindenstrauss) | No | Yes, one pass | Tiny |
| Frequent Directions (Liberty, 2013) | Yes | Yes, one pass | Bounded, does not grow with the data |
| Batch PCA / TruncatedSVD | Yes | No, needs all data in memory | Grows with the data |

## Main results

Measured on 50,000 real sentence embeddings (384 dimensions, `all-MiniLM-L6-v2` on Simple Wikipedia):

- **Frequent Directions keeps PCA's search quality.** Its Recall@10 is within 0.0032 of batch PCA at every reduced
  dimension tested, while using about **a tenth of the working memory**. The price is time: it is about five times
  slower than PCA.
- **Random projection cannot use the structure of the data.** At 128 dimensions its Recall@10 is 0.45, against 0.66
  for PCA and Frequent Directions.
- **Why it works:** Frequent Directions recovers essentially the exact principal subspace, not just an approximation
  that happens to work.
- **Distortion is a misleading proxy.** At 128 dimensions or fewer, the classic distance-distortion metric ranks the
  methods in the opposite order to actual search quality.

![Recall@10 vs reduced dimension](figures/phase2_recall_vs_r.png)

## How the results were made trustworthy

- 28 correctness tests (`code/test_methods.py`), including Frequent Directions' theoretical error bound and exact
  nearest-neighbour search against brute force.
- The main experiment grid (252 runs) uses a locked configuration, fixed seeds and checkpointing, so an interrupted run
  resumes instead of restarting.
- A silent data-loading bug was found and fixed before the final run: a raw `numpy.memmap` call ignored the `.npy`
  file header, which shifted every value. The corrected run was cross-checked against an independent earlier run.
- Two control datasets (Gaussian noise and calibrated low-rank data) separate the effect of real structure from noise.

## Repository layout

| Path | Contents |
|---|---|
| `code/` | Methods, data loading, evaluation, experiment runners, analysis and plots |
| `figures/` | All figures used in the report |
| `report/` | The full report (`FINAL_REPORT.md`) and the notes for each phase |
| `results/` | Summary result files (JSON) |
| `jl_pilot/` | An early pilot of random projection on a smaller dataset |
| `REPRODUCE.md` | Step-by-step instructions to reproduce every number, with runtimes |

## Run it

```bash
pip install -r requirements.txt
python code/test_methods.py      # correctness tests
python code/stage_b.py           # full-scale run at n = 50,000 (builds the embedding cache)
```

The full pipeline takes about an hour on a laptop CPU. See [`REPRODUCE.md`](REPRODUCE.md) for every step.

---

Implementation project for the course *Data Streaming Algorithms and Online Learning*, B.Sc. in Data Engineering and
Artificial Intelligence, Bar-Ilan University. Author: Orel Atia.
