# Reproducing the results

Code accompanying the report *Streaming Dimensionality Reduction for Retrieval: JL,
Frequent Directions, and Batch PCA* (Data Streaming Algorithms and Online Learning).

The project compares three dimensionality-reduction methods on a nearest-neighbour
retrieval task at n = 50,000 vectors in d = 384: **JL random projection** (data-oblivious,
one streaming pass), **Frequent Directions** (data-aware, streaming, bounded memory,
Liberty 2013), and **batch PCA / TruncatedSVD** (data-aware, requires the full corpus
resident, used as the unconstrained reference). All three sit behind one interface,
`reduce(method, X, r, ...)`, and are measured on the same inputs with the same instrument:
Recall@K against exact ground truth (primary), pairwise distance distortion (secondary),
wall-clock time, and analytic working memory. Three datasets are used — real sentence
embeddings, an i.i.d. Gaussian control, and calibrated low-rank synthetic data.

---

## Modules

| Module | Responsibility |
|---|---|
| `methods.py` | The four reducers behind `reduce(method, X, r, **kwargs)`: JL, Frequent Directions (`FrequentDirections` class + `fd_reduce`), uncentred TruncatedSVD, centred PCA. Also the cost instrumentation (wall clock, FLOP/SVD counts, analytic `algo_state_mb`, peak-RSS sampler). |
| `data.py` | Datasets A/B/C: corpus loaders (20 Newsgroups, Simple Wikipedia), the sentence filter, the embedding cache, the Gaussian and low-rank builders (including memmap variants for streaming), and `calibrate_lowrank` for choosing Dataset C's noise level from measured knee ratios. |
| `evaluation.py` | Chunked exact k-NN ground truth and Recall@K, plus the chunked pairwise-distortion harness. Everything is blocked so no single allocation blows up at n = 50,000. |
| `experiment_runner.py` | Generic checkpointed grid runner (method × dataset × r × L × seed) with a CLI. Results append as JSONL and are `fsync`ed, so a hard kill loses at most one in-flight cell. |
| `test_methods.py` | 28 correctness tests: FD exactness on low-rank input, Liberty's bound at several (L, k), chunk-order invariance of the sketch, k-NN against brute force. |
| `stage_a.py` | Stage A validation at n = 400 — the five checks (JL/PCA distortion vs. the pilot, Dataset C calibration, FD correctness, the Recall@K harness, checkpoint/resume). |
| `stage_b.py` | Stage B full-scale confirmation at n = 50,000: builds the embedding cache, times each method, and records the memory figures. |
| `phase2_config.py` | The locked main-grid configuration (r grid, seeds, methods, FD's primary `L`, query and pair counts). Hashed into a lock file so a re-run cannot silently drift. |
| `phase2_runner.py` | Main grid, run across memory-guarded worker processes over shared read-only memmaps. Builds datasets and the shared ground-truth harnesses on first use. |
| `phase2_analysis.py` | Aggregates the main grid into tables, runs the sanity guards, and emits the `phase2_*` figures via `plots.py`. |
| `phase3_config.py` | Configuration for the exploratory follow-up grid. |
| `phase3_runner.py` | Follow-up Tasks 1–2: the corrected Dataset C sweep (r scaled to intrinsic rank) and the narrow sketch-size sweep down to L/r = 1.25 across three values of n. |
| `phase3_subspace.py` | Follow-up Task 3: subspace overlap against the *exact* eigenbasis, the solver/centring decomposition, and the rogue-dimension variance-capture analysis. |
| `phase3_analysis.py` | Aggregates the follow-up grid and emits the `phase3_*` figures via `phase3_plots.py`. |
| `memory_budget.py` | Derives the memory-feasibility boundary from results already on disk (no cells are run) and emits `memory_budget_feasibility.png`. |
| `plots.py`, `phase3_plots.py` | Figure generation. Libraries, not entry points — the analysis scripts call them. |
| `phase2_smoke_test.py` | Small-scale end-to-end check of the parallel runner before committing to the full grid. |

---

## Requirements

- **Python 3.10** (developed and run on 3.10.0, Windows 11 / x86-64, CPU only — no GPU).
- Dependencies with the exact versions used are in `requirements.txt`:

```
pip install -r requirements.txt
```

`numpy`, `scipy`, `scikit-learn`, `matplotlib`, `psutil` and `threadpoolctl` are imported
directly by the code. `sentence-transformers` and `datasets` are needed only to build the
corpus and embedding caches on the first run; `torch` and `transformers` come in with
`sentence-transformers` and are pinned because the embeddings depend on them.

### Network access on the first run

`data.py` sets `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` so
that a timed run never stalls on the network. On a machine where the model and corpora are
**not** already in the Hugging Face cache — a download cache maintained by the
`huggingface_hub`/`datasets` libraries outside this repo, distinct from this project's own
`data/` embedding cache described above — clear those for the first run only:

```
# one-off, to populate the caches
HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python code/stage_b.py
```

Two artefacts get fetched and cached: the `sentence-transformers/all-MiniLM-L6-v2` model
and the `pszemraj/simple_wikipedia` dataset (~226k articles). After that, every script
runs fully offline.

> **Check this before trusting any result.** If `SentenceTransformer` cannot load, the
> encoder falls back silently to TF-IDF + SVD, which will *not* reproduce the reported
> numbers. Confirm `"used_fallback": false` in
> `data/emb_wikipedia_all-MiniLM-L6-v2_n50000_s0_*.meta.json` before going further.

---

## Reproducing the results end to end

**Before running anything:** if `sentence-transformers` cannot load its model, `data.py`
falls back silently to TF-IDF + SVD, which will not reproduce the reported numbers — see
the fallback warning under "Network access on the first run" above for how to check.

Run from the project root (the directory containing `code/`). Each step writes into
`data/`, `results/` and `figures/`, which are created on demand. The numbering is the
recommended order, but it is not a strict chain: steps 1, 2 and 4 are each
self-contained — the runners build whatever datasets and harnesses they need. Steps 3
and 6 are not: each has an unguarded read of an earlier step's output and raises
`FileNotFoundError` if run out of order. The list below covers every cross-step read
found by scanning the code against its writer, marking each as a hard prerequisite
(unguarded — the reader crashes without it) or optional (guarded — the reader
degrades gracefully).

```bash
python code/test_methods.py        # 1. 28 correctness tests
python code/stage_a.py             # 2. Stage A validation at n = 400
python code/stage_b.py             # 3. Stage B confirmation at n = 50,000  (builds the embedding cache)
python code/phase2_runner.py       # 4. main grid, 252 cells
python code/phase2_analysis.py     # 5. main-grid tables + phase2_* figures
python code/phase3_runner.py       # 6. follow-up grid Tasks 1-2, 216 cells
python code/phase3_subspace.py     # 7. follow-up Task 3, subspace + rogue-dimension analysis
python code/phase3_analysis.py     # 8. follow-up tables + phase3_* figures
python code/memory_budget.py       # 9. memory-feasibility boundary + its figure
```

### Dependencies between steps

Verified by scanning every read against its writer:

- step 2 writes `results/stageA_calibration.json`; **step 3** reads it unguarded to pick
  Dataset C's noise level — **hard prerequisite**.
- step 4 writes `results/checkpoint_phase2.jsonl`; **steps 5, 7 and 8** each read it
  guarded and degrade gracefully if it's absent (step 5 prints a message and exits;
  steps 7 and 8 just produce less output) — **optional**, though step 5 produces nothing
  useful without it in practice.
- step 4 writes `results/results_phase2.json`; **step 9** reads it unguarded — **hard
  prerequisite**.
- step 4 also builds Dataset C's underlying data files and the Task 1 ground-truth
  caches (`results/harness_lowrank*.npz`); **step 6** reuses them unmodified rather than
  rebuilding them — deliberately, to preserve the paired comparison — and raises
  `FileNotFoundError` if they are missing. **Hard prerequisite**.
- step 6 writes `results/checkpoint_phase3.jsonl` (read guarded/optional by **step 8**)
  and `results/phase3_summary_phase3.json` (read unguarded by **step 8** — **hard
  prerequisite**).
- step 7 writes `results/phase3_subspace.json`; **step 8** reads it unguarded — **hard
  prerequisite**.
- step 3 writes `results/stageB_confirmation.json`; **step 5** reads it guarded and
  optionally — it contributes two measured points to `phase2_memory_scaling.png`, and
  step 5 runs without it.

Steps 4 and 6 are checkpointed: re-running skips cells already in the checkpoint, so an
interrupted run resumes rather than restarting. Step 4 refuses to run if
`phase2_config.py` has changed since the last run under the same tag; pass `--exploratory`
to override and have the run marked as such.

### Expected runtimes

Measured on the reference machine (Windows 11, x86-64, CPU only, four parallel worker
processes for the grid steps):

| Step | Work | Time |
|---|---|---|
| 3. `stage_b.py` | **first run**, including encoding 50,000 sentences | **21.2 min** (of which 13.4 min is encoding) |
| 3. `stage_b.py` | subsequent runs (embedding cache hit) | ~8 min |
| 4. `phase2_runner.py` | 252 cells | **15.6 min** |
| 6. `phase3_runner.py` | 216 cells, Tasks 1–2 | **10.0 min** |
| 7. `phase3_subspace.py` | Task 3 | **8.0 min** |
| 2. `stage_a.py` | 270-cell validation grid at n = 400 | **17.0 s** |
| 1, 5, 8, 9 | tests, aggregation, plotting | seconds each (not separately timed) |

End to end from an empty `data/` and `results/`: **roughly one hour**, dominated by the
13.4-minute embedding pass and the two grids.

Per-method cost at r = 128, n = 50,000, for scale: JL 0.36 s, PCA 4.99 s, TruncatedSVD
8.68 s, Frequent Directions 24.79 s.

### Memory

`phase2_runner.py` sizes its worker pool against available RAM (it budgeted 4 × 0.6 GB
plus a 1 GB reserve on the reference machine) and reduces the worker count rather than
risking a swap storm. Batch PCA holds the full 146.5 MB corpus resident; FD's own state is
14.6 MB at r = 128. Roughly 4 GB of free RAM is comfortable for the full pipeline.

---

## What is not in this repository

`data/` and `references/` are excluded, and `results/` holds only the summary JSON files — they are large and fully regenerable
by the sequence above. Specifically:

- **`data/`** — the embedding cache
  (`emb_wikipedia_all-MiniLM-L6-v2_n50000_s0_*.npy`, 73 MB as float32) plus the Gaussian
  and low-rank memmaps. Rebuilt by step 3 (embeddings; 13.4 min on first run, then a
  cache hit reloading in under a second) and step 4 (the two synthetic memmaps, seconds).
- **`results/`** — checkpoints (JSONL), aggregated result JSON, harness caches (exact
  ground truth per dataset), and run logs. Rebuilt by steps 3, 4, 6 and 7.
- **`references/`** — the cited papers and lecture slides; see the report bibliography.

`figures/` is likewise regenerated by steps 2, 5, 8 and 9.
