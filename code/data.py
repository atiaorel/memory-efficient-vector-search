"""Datasets A / B / C, plus embedding caching.

  A -- real sentence embeddings (all-MiniLM-L6-v2, 384d), TF-IDF+SVD fallback.
  B -- i.i.d. N(0,1) Gaussian control, matched n and d.
  C -- controlled low-rank synthetic: X = Z W + sigma * E, explicit intrinsic dimension.

Dataset C is only usable once its calibration check passes: the singular spectrum has
to show a clear knee at the configured rank. If sigma is too large, C silently becomes
Dataset B and every downstream "does the gap grow as intrinsic dimension shrinks?"
conclusion is void. `calibrate_lowrank` picks sigma from measured knee ratios instead
of from a guess; see `report/`.

Corpora are both cached locally, so everything here runs offline:
  Stage A (n=400)   -- 20 Newsgroups sentences, using the pilot's exact selection rule
                       so the pilot's numbers are reproducible to the digit.
  Stage B (n~50000) -- simple_wikipedia (226k articles), one sentence per article.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

EMBED_MODEL = "all-MiniLM-L6-v2"
FALLBACK_SVD_DIM = 384

# Keep HF fully offline: both artefacts we need are already in the local cache, and we
# do not want a silent network stall in the middle of a timed run.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


# --------------------------------------------------------------------------------------
# Sentence selection
# --------------------------------------------------------------------------------------

def _acceptable(s: str) -> bool:
    """The pilot's sentence filter: moderate length, mostly alphabetic, >= 8 words."""
    if not (40 <= len(s) <= 300):
        return False
    if sum(c.isalpha() or c.isspace() for c in s) / len(s) < 0.9:
        return False
    return len(s.split()) >= 8


def load_sentences_20ng(n: int, seed: int = 0) -> list[str]:
    """Pilot-identical: one sentence per 20 Newsgroups document, headers/quotes stripped.

    One sentence per document buys topical diversity. It also caps the corpus at
    ~11k sentences, which is why Stage B uses Wikipedia instead.
    """
    from sklearn.datasets import fetch_20newsgroups

    news = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"),
                              random_state=seed)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(news.data))

    sentences: list[str] = []
    for idx in order:
        doc = news.data[idx].replace("\n", " ")
        for raw in doc.split(". "):
            s = " ".join(raw.split()).strip(" .")
            if not _acceptable(s):
                continue
            sentences.append(s + ".")
            break  # at most one sentence per document
        if len(sentences) >= n:
            break

    if len(sentences) < n:
        raise RuntimeError(f"20NG yielded only {len(sentences)} usable sentences, "
                           f"wanted {n} -- use corpus='wikipedia' for large n")
    return sentences[:n]


def load_sentences_wikipedia(n: int, seed: int = 0) -> list[str]:
    """One sentence per Simple Wikipedia article, same filter as the pilot's."""
    from datasets import load_dataset

    ds = load_dataset("pszemraj/simple_wikipedia")["train"]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ds))

    # Gather in blocks: one Arrow batch-read per 5000 rows rather than 226k
    # single-row lookups, which is the difference between seconds and many minutes.
    sentences: list[str] = []
    for start in range(0, len(order), 5000):
        block = ds[[int(i) for i in order[start : start + 5000]]]["text"]
        for text in block:
            # Articles carry a trailing category/reference block; only the lead prose
            # is sentence-like, so we stop at the first structural break.
            body = text.split("\nReferences")[0].split("\nOther websites")[0]
            for raw in body.replace("\n", " ").split(". "):
                s = " ".join(raw.split()).strip(" .")
                if not _acceptable(s):
                    continue
                sentences.append(s + ".")
                break
            if len(sentences) >= n:
                break
        if len(sentences) >= n:
            break

    if len(sentences) < n:
        raise RuntimeError(f"wikipedia yielded only {len(sentences)} usable sentences, "
                           f"wanted {n}")
    return sentences[:n]


CORPORA = {"20ng": load_sentences_20ng, "wikipedia": load_sentences_wikipedia}


# --------------------------------------------------------------------------------------
# Dataset A -- real embeddings, cached to disk
# --------------------------------------------------------------------------------------

def _cache_paths(corpus: str, model: str, n: int, seed: int) -> tuple[Path, Path]:
    key = f"{corpus}_{model}_n{n}_seed{seed}"
    digest = hashlib.sha1(key.encode()).hexdigest()[:8]
    stem = f"emb_{corpus}_{model.replace('/', '-')}_n{n}_s{seed}_{digest}"
    return DATA_DIR / f"{stem}.npy", DATA_DIR / f"{stem}.meta.json"


def build_real_embeddings(corpus: str, n: int, seed: int = 0, model: str = EMBED_MODEL,
                          batch_size: int = 256, verbose: bool = True,
                          mmap: bool = False) -> tuple[np.ndarray, dict]:
    """Dataset A. Encodes if needed, otherwise loads the cached .npy.

    Cached as float32 (halves the file), returned as float64 to match the pilot's
    numerics. With `mmap=True` the array is returned memory-mapped, which is what lets
    Stage B stream Frequent Directions without the full matrix ever being resident.
    """
    npy, meta_path = _cache_paths(corpus, model, n, seed)

    if npy.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if verbose:
            print(f"  [cache hit] {npy.name}  shape={tuple(meta['shape'])}")
        if mmap:
            return np.load(npy, mmap_mode="r"), meta
        return np.load(npy).astype(np.float64), meta

    if verbose:
        print(f"  [cache miss] encoding {n} sentences from {corpus} ...")
    sentences = CORPORA[corpus](n, seed=seed)

    used_fallback, label = False, ""
    try:
        from sentence_transformers import SentenceTransformer

        st = SentenceTransformer(model, device="cpu")
        X = st.encode(sentences, batch_size=batch_size, convert_to_numpy=True,
                      normalize_embeddings=False, show_progress_bar=verbose)
        X = X.astype(np.float32)
        label = f"real embeddings ({model}, {X.shape[1]}d)"
    except Exception as exc:
        print(f"  sentence-transformers unavailable ({type(exc).__name__}: {exc})")
        print("  -> TF-IDF+SVD fallback")
        X = _fallback_embeddings(sentences, seed).astype(np.float32)
        used_fallback = True
        label = f"TF-IDF+SVD fallback ({X.shape[1]}d)"

    meta = {"corpus": corpus, "model": model, "n": int(X.shape[0]),
            "d": int(X.shape[1]), "seed": seed, "shape": list(X.shape),
            "used_fallback": used_fallback, "label": label, "dtype": "float32"}
    np.save(npy, X)
    meta_path.write_text(json.dumps(meta, indent=2))
    if verbose:
        print(f"  [cached] {npy.name}  shape={X.shape}  fallback={used_fallback}")

    if mmap:
        return np.load(npy, mmap_mode="r"), meta
    return X.astype(np.float64), meta


def _fallback_embeddings(sentences: list[str], seed: int) -> np.ndarray:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    tfidf = TfidfVectorizer(stop_words="english", min_df=2).fit_transform(sentences)
    dim = min(FALLBACK_SVD_DIM, min(tfidf.shape) - 1)
    return TruncatedSVD(n_components=dim, random_state=seed).fit_transform(tfidf)


# --------------------------------------------------------------------------------------
# Dataset B -- Gaussian control
# --------------------------------------------------------------------------------------

def build_gaussian(n: int, d: int, seed: int = 0) -> np.ndarray:
    """i.i.d. N(0,1), matched to Dataset A's n and d."""
    return np.random.default_rng(seed + 1).standard_normal((n, d))


# --------------------------------------------------------------------------------------
# Dataset C -- controlled low-rank synthetic
# --------------------------------------------------------------------------------------

DEFAULT_LOWRANK_RANK = 50
DEFAULT_LOWRANK_NOISE = 0.5  # provisional; calibrate_lowrank() is the authority


def build_lowrank(n: int, d: int, rank: int = DEFAULT_LOWRANK_RANK,
                  noise: float = DEFAULT_LOWRANK_NOISE, seed: int = 0) -> np.ndarray:
    """X = Z W + noise * E, with Z (n x rank), W (rank x d), E (n x d) all standard normal.

    Intrinsic dimension is `rank` by construction; `noise` controls how visible that is.
    Do not use this without checking `calibrate_lowrank` for the chosen (rank, noise).
    """
    rng = np.random.default_rng(seed + 2)
    Z = rng.standard_normal((n, rank))
    W = rng.standard_normal((rank, d))
    X = Z @ W
    if noise > 0:
        X = X + noise * rng.standard_normal((n, d))
    return X


def singular_spectrum(X: np.ndarray, n_sample: int | None = 2000,
                      seed: int = 0) -> np.ndarray:
    """Singular values of (a row-sample of) X, descending."""
    X = np.asarray(X, dtype=np.float64)
    if n_sample is not None and X.shape[0] > n_sample:
        idx = np.random.default_rng(seed).choice(X.shape[0], n_sample, replace=False)
        X = X[np.sort(idx)]
    return np.linalg.svd(X, compute_uv=False)


def effective_dimension(X: np.ndarray) -> float:
    """Participation ratio of the PCA spectrum: (sum lam)^2 / sum(lam^2).

    d when variance is spread evenly, ~1 when one direction dominates. Same definition
    the pilot used (96.7 for real embeddings vs 195.9 for matched noise).
    """
    X = np.asarray(X, dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Xc, compute_uv=False)
    lam = sv**2 / (Xc.shape[0] - 1)
    return float(lam.sum() ** 2 / (lam**2).sum())


def knee_ratio(sv: np.ndarray, rank: int) -> float:
    """s[rank-1] / s[rank]: how sharply the spectrum falls off the configured rank.

    1.0 means no knee at all (indistinguishable from full-rank noise). We require a
    comfortable margin above that before Dataset C is allowed to be used.
    """
    if len(sv) <= rank:
        return float("inf")
    return float(sv[rank - 1] / sv[rank]) if sv[rank] > 0 else float("inf")


def build_gaussian_to_memmap(path, n: int, d: int, seed: int = 0,
                             chunk: int = 4096) -> Path:
    """Dataset B, written directly to a float32 memmap in row chunks.

    Never holds more than one chunk in RAM. The caller is expected to reopen the file
    read-only (`mode='r'`) afterwards -- this function returns the write handle's path,
    not the array, precisely so the write-mode mapping gets closed and can't be
    accidentally shared across processes.
    """
    path = Path(path)
    rng = np.random.default_rng(seed + 1)
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n, d))
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        mm[s : s + m] = rng.standard_normal((m, d)).astype(np.float32)
    mm.flush()
    del mm
    return path


def build_lowrank_to_memmap(path, n: int, d: int, rank: int, noise: float,
                            seed: int = 0, chunk: int = 4096) -> Path:
    """Dataset C, written directly to a float32 memmap in row chunks.

    X = Z W + noise * E. W (rank x d) is small and built once; Z and the noise term
    are generated one row-chunk at a time and immediately written to disk, so the full
    n x d matrix is never resident in RAM -- only one n_chunk x d block plus the fixed
    n_chunk x rank block at any moment. This matters at n = 50,000: the naive
    in-RAM `build_lowrank` would materialise ~146 MB just for X, which is exactly the
    footprint this function exists to avoid before it ever reaches a worker process.
    """
    path = Path(path)
    rng = np.random.default_rng(seed + 2)
    W = rng.standard_normal((rank, d))  # small: rank x d, e.g. 150 x 384 = 0.5 MB

    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n, d))
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        Z_chunk = rng.standard_normal((m, rank))
        X_chunk = Z_chunk @ W
        if noise > 0:
            X_chunk = X_chunk + noise * rng.standard_normal((m, d))
        mm[s : s + m] = X_chunk.astype(np.float32)
    mm.flush()
    del mm
    return path


def calibrate_lowrank(n: int, d: int, rank: int = DEFAULT_LOWRANK_RANK,
                      noise_grid=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0),
                      min_knee_ratio: float = 5.0, seed: int = 0) -> dict:
    """Mandatory calibration for Dataset C.

    For each candidate noise scale, measure the singular spectrum and the knee ratio at
    the configured rank, plus the participation ratio (which should stay near `rank`
    while the structure is visible, and drift towards d as noise swamps it).

    The chosen default is the *largest* noise scale still clearing `min_knee_ratio` --
    largest, because a harder dataset is a more honest one; we want the knee to be real,
    not trivial. Falls back to the cleanest grid point if nothing clears the threshold,
    and says so in the returned dict.
    """
    rows = []
    gaussian_eff = effective_dimension(build_gaussian(n, d, seed=seed))

    for sigma in noise_grid:
        X = build_lowrank(n, d, rank=rank, noise=sigma, seed=seed)
        sv = singular_spectrum(X, n_sample=None)
        rows.append({
            "noise": float(sigma),
            "knee_ratio": knee_ratio(sv, rank),
            "s_at_rank": float(sv[rank - 1]),
            "s_after_rank": float(sv[rank]) if len(sv) > rank else 0.0,
            "effective_dimension": effective_dimension(X),
            "top_singular_values": [float(v) for v in sv[: rank + 10]],
        })

    passing = [r for r in rows if r["knee_ratio"] >= min_knee_ratio]
    if passing:
        chosen = max(passing, key=lambda r: r["noise"])
        ok = True
    else:
        chosen = min(rows, key=lambda r: r["noise"])
        ok = False

    return {
        "n": n, "d": d, "rank": rank,
        "min_knee_ratio": min_knee_ratio,
        "gaussian_effective_dimension": gaussian_eff,
        "rows": rows,
        "chosen_noise": chosen["noise"],
        "chosen_knee_ratio": chosen["knee_ratio"],
        "chosen_effective_dimension": chosen["effective_dimension"],
        "passed": ok,
    }


# --------------------------------------------------------------------------------------
# Bundle
# --------------------------------------------------------------------------------------

def build_all(n: int, corpus: str = "20ng", seed: int = 0,
              lowrank_rank: int = DEFAULT_LOWRANK_RANK,
              lowrank_noise: float | None = None,
              verbose: bool = True) -> tuple[dict[str, np.ndarray], dict]:
    """Datasets A, B, C at matched n and d. Returns (datasets, metadata)."""
    A, meta = build_real_embeddings(corpus, n, seed=seed, verbose=verbose)
    d = A.shape[1]
    noise = DEFAULT_LOWRANK_NOISE if lowrank_noise is None else lowrank_noise
    datasets = {
        "real": A,
        "gaussian": build_gaussian(n, d, seed=seed),
        "lowrank": build_lowrank(n, d, rank=lowrank_rank, noise=noise, seed=seed),
    }
    meta = dict(meta)
    meta.update({"lowrank_rank": lowrank_rank, "lowrank_noise": noise, "d": d})
    return datasets, meta


DATASET_LABELS = {
    "real": "Dataset A -- real embeddings",
    "gaussian": "Dataset B -- Gaussian control",
    "lowrank": "Dataset C -- controlled low-rank",
}
