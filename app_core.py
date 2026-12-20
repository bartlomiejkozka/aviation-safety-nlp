"""Backend for the Streamlit explorer (`app.py`).

Everything heavy is reused unchanged from the notebook modules (`preprocessing`,
`classification`, `experiments`, `sequence_models`); this file only adds
- loading / caching of the big `merged.csv`,
- generic target selection (any ASRS column, not just `Primary Problem`),
- a sentence-transformer embedding (drop-in for the notebook's embedding specs),
- an `Experiment` object that accumulates (embedding x classifier) runs incrementally.
"""

from __future__ import annotations

import json
import pickle
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from classification import balanced_sample, stratified_holdout
from experiments import (
    EmbeddingSpec,
    bootstrap_macro_f1_ci,
    fit_embeddings,
    make_classifier_specs,
    make_embedding_specs,
    run_classification_grid,
)
from preprocessing import (
    build_spelling_corrections,
    clean_text,
    preprocess_narrative,
    tokenize,
)

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
LABEL = "label"

# Columns of merged.csv that make sensible classification targets (first value is used when a
# cell holds several `;`-separated values).
TARGET_COLUMNS = [
    "Primary Problem",
    "Anomaly",
    "Flight Phase",
    "Flight Conditions",
    "Mission",
    "Aircraft Operator",
    "Operating Under FAR Part",
    "Make Model Name",
    "Function",
    "Light",
    "Detector",
    "Result",
    "Human Factors",
    "Contributing Factors / Situations",
    "Crew Size",
]
NOTEBOOK_CLASSES = ["Human Factors", "Aircraft", "Procedure", "Weather"]

TEXT_SOURCES = {
    "Narrative": ["narrative"],
    "Synopsis": ["synopsis"],
    "Narrative + Synopsis": ["narrative", "synopsis"],
}

TRANSFORMER_MODELS = {
    "Transformer: MiniLM-L6 (fast)": "sentence-transformers/all-MiniLM-L6-v2",
    "Transformer: MPNet-base": "sentence-transformers/all-mpnet-base-v2",
    "Transformer: BERT-base (mean pool)": "bert-base-uncased",
}


# --- Data loading -------------------------------------------------------------------------


def find_csv() -> Path:
    for path in (ROOT / "merged.csv", ROOT / "data" / "merged.csv"):
        if path.exists():
            return path
    raise FileNotFoundError("merged.csv not found in the repository root or data/.")


def load_slim() -> pd.DataFrame:
    """Narratives + target columns of `merged.csv`, cached as parquet (first run ~10 s)."""
    csv = find_csv()
    cache = PROCESSED / "asrs_slim.parquet"
    if cache.exists() and cache.stat().st_mtime >= csv.stat().st_mtime:
        return pd.read_parquet(cache)

    usecols = ["ACN", "Date", "Narrative", "Narrative.1", "Synopsis", *TARGET_COLUMNS]
    raw = pd.read_csv(csv, header=1, usecols=usecols, dtype=str).drop_duplicates("ACN")
    df = pd.DataFrame({"ACN": raw["ACN"]})
    df["year"] = pd.to_numeric(raw["Date"].str[:4], errors="coerce")
    df["narrative"] = (raw["Narrative"].fillna("") + " " + raw["Narrative.1"].fillna("")).str.strip()
    df["synopsis"] = raw["Synopsis"].fillna("").str.strip()
    for col in TARGET_COLUMNS:
        first = raw[col].fillna("").str.split(";").str[0].str.strip()
        df[col] = first.where(first != "")
    df = df.dropna(subset=["year"])
    df = df[df["narrative"].str.len() > 50].set_index("ACN")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache)
    return df


def _corrections(slim: pd.DataFrame, log: Callable[[str], None]) -> dict[str, str]:
    path = PROCESSED / "app_spelling_corrections.json"  # separate from the notebook's dictionary
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    log("Building the domain spelling dictionary (one-time, ~1-2 min)...")
    texts = slim["narrative"].sample(min(10_000, len(slim)), random_state=0)
    counts = Counter(t.lower() for txt in texts for t in tokenize(clean_text(txt)))
    corrections = build_spelling_corrections(counts)
    path.write_text(json.dumps(corrections, sort_keys=True), encoding="utf-8")
    return corrections


def _cache_pos_tagger() -> None:
    """NLTK reloads its POS tagger from disk on every `pos_tag` call; keep one copy in memory."""
    import nltk.tag

    if hasattr(nltk.tag, "_get_tagger") and not hasattr(nltk.tag._get_tagger, "cache_info"):
        nltk.tag._get_tagger = lru_cache(maxsize=None)(nltk.tag._get_tagger)


def prepare_corpus(
    slim: pd.DataFrame,
    target: str,
    classes: list[str],
    text_source: str,
    years: tuple[int, int],
    n_docs: int,
    seed: int,
    log: Callable[[str], None] = lambda _: None,
    progress: Callable[[float], None] = lambda _: None,
) -> pd.DataFrame:
    """Filter + sample reports and attach `cleaned` and `lemmas` text (lemmas cached per report)."""
    pool = slim[slim[target].isin(classes) & slim["year"].between(*years)]
    if len(pool) > n_docs:
        pool = pool.sample(n_docs, random_state=seed)
    parts = TEXT_SOURCES[text_source]
    texts = pool[parts].agg(" ".join, axis=1).str.strip()

    cache_path = PROCESSED / "lemmas_cache.pkl"
    cache: dict[tuple[str, str], str] = pickle.loads(cache_path.read_bytes()) if cache_path.exists() else {}
    todo = [acn for acn in pool.index if (acn, text_source) not in cache]
    if todo:
        corrections = _corrections(slim, log)
        _cache_pos_tagger()
        log(f"Lemmatizing {len(todo):,} new reports ({len(pool) - len(todo):,} already cached)...")
        for i, acn in enumerate(todo, 1):
            cache[(acn, text_source)] = " ".join(preprocess_narrative(texts[acn], corrections))
            if i % 200 == 0:
                progress(i / len(todo))
        cache_path.write_bytes(pickle.dumps(cache))
    progress(1.0)

    data = pd.DataFrame(
        {
            LABEL: pool[target],
            "narrative": texts,
            "cleaned": [clean_text(t) for t in texts],
            "lemmas": [cache[(acn, text_source)] for acn in pool.index],
        },
        index=pool.index,
    )
    return data[data["lemmas"].str.len() > 0]


# --- Transformer embedding ----------------------------------------------------------------


@lru_cache(maxsize=2)
def _load_sentence_model(name: str, max_seq_length: int):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name)
    model.max_seq_length = max_seq_length
    return model


class SentenceTransformerVectorizer(BaseEstimator, TransformerMixin):
    """Frozen pretrained transformer -> one normalized vector per report (no fitting)."""

    def __init__(self, model_name: str = TRANSFORMER_MODELS["Transformer: MiniLM-L6 (fast)"],
                 max_seq_length: int = 256, batch_size: int = 64):
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size

    def fit(self, texts, y=None):
        return self

    def transform(self, texts) -> np.ndarray:
        model = _load_sentence_model(self.model_name, self.max_seq_length)
        return model.encode(list(texts), batch_size=self.batch_size, show_progress_bar=False,
                            convert_to_numpy=True, normalize_embeddings=True)


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


# --- Experiment ---------------------------------------------------------------------------


@dataclass
class Run:
    row: dict[str, Any]
    evaluation: Any
    scores: np.ndarray


class Experiment:
    """One corpus + split; accumulates (embedding, classifier) runs without recomputing."""

    def __init__(self, data: pd.DataFrame, classes: list[str], test_share: float, train_size: int,
                 vector_size: int, epochs: int, seed: int):
        self.classes = classes
        self.seed = seed
        rest, self.test = stratified_holdout(data, LABEL, test_size=test_share, random_state=seed)
        self.train = balanced_sample(rest, LABEL, n=min(train_size, len(rest)), random_state=seed)
        specs = make_embedding_specs(vector_size=vector_size, epochs=epochs, seed=seed)
        self.specs: dict[str, EmbeddingSpec] = {s.name: s for s in specs}
        for label, model in TRANSFORMER_MODELS.items():
            self.specs[label] = EmbeddingSpec(label, "Transformer", SentenceTransformerVectorizer(model))
        self.classifiers = {c.name: c for c in make_classifier_specs(seed=seed)}
        self.embeddings: dict[str, Any] = {}
        self.runs: dict[tuple[str, str], Run] = {}
        self.seq_runs: dict[tuple[str, str], Any] = {}

    # -- helpers
    def _text_col(self, emb_name: str) -> str:
        return "cleaned" if self.specs[emb_name].family == "Transformer" else "lemmas"

    def ensure_embedding(self, name: str, log: Callable[[str], None] = lambda _: None):
        if name not in self.embeddings:
            col = self._text_col(name)
            log(f"Fitting representation: {name}")
            t0 = time.perf_counter()
            fitted = fit_embeddings([self.specs[name]], self.train[col], self.test[col], verbose=False)
            self.embeddings[name] = fitted[name]
            log(f"  {name}: {fitted[name].n_features} dims in {time.perf_counter() - t0:.0f}s")
        return self.embeddings[name]

    # -- classical grid
    def run_vector_models(self, emb_names: list[str], clf_names: list[str],
                          log: Callable[[str], None] = lambda _: None) -> None:
        y_tr, y_te = self.train[LABEL], self.test[LABEL]
        for emb in emb_names:
            missing = [c for c in clf_names if (emb, c) not in self.runs]
            if not missing:
                continue
            fitted = {emb: self.ensure_embedding(emb, log)}
            log(f"Training {', '.join(missing)} on {emb}")
            df, evals, _, scores = run_classification_grid(
                fitted, [self.classifiers[c] for c in missing], y_tr, y_te, labels=self.classes, verbose=False
            )
            for _, row in df.iterrows():
                key = (row["embedding"], row["classifier"])
                row = row.to_dict()
                _, lo, hi = bootstrap_macro_f1_ci(y_te, evals[key].y_pred, self.classes, n_boot=500)
                row.update(f1_ci_low=lo, f1_ci_high=hi)
                self.runs[key] = Run(row, evals[key], scores[key])
                log(f"  {emb} + {key[1]}: macro F1 {row['macro_f1']:.3f}")

    # -- deep sequence models
    def run_sequence_models(self, sources: list[str], archs: list[str], max_len: int, epochs: int,
                            log: Callable[[str], None] = lambda _: None) -> None:
        from sequence_models import ARCH_DISPLAY, run_sequence_grid

        for src in sources:
            todo = [a for a in archs if (src, ARCH_DISPLAY[a]) not in self.seq_runs]
            if not todo:
                continue
            w2v = None if src.startswith("Scratch") else self.ensure_embedding(src, log).transformer
            log(f"Training {', '.join(ARCH_DISPLAY[a] for a in todo)} on {src} tokens")
            df, runs = run_sequence_grid(
                self.train["lemmas"], self.train[LABEL], self.test["lemmas"], self.test[LABEL],
                self.classes, {src: w2v}, architectures=tuple(todo), max_len=max_len, epochs=epochs,
                seed=self.seed, verbose=False,
            )
            for _, row in df.iterrows():
                key = (row["embedding"], row["classifier"])
                res = runs[key]
                row = row.to_dict()
                _, lo, hi = bootstrap_macro_f1_ci(self.test[LABEL], res.evaluation.y_pred, self.classes, n_boot=500)
                row.update(f1_ci_low=lo, f1_ci_high=hi)
                self.runs[key] = Run(row, res.evaluation, res.y_scores)
                self.seq_runs[key] = res
                log(f"  {src} + {key[1]}: macro F1 {row['macro_f1']:.3f}")

    # -- results
    def results(self) -> pd.DataFrame:
        if not self.runs:
            return pd.DataFrame()
        df = pd.DataFrame([r.row for r in self.runs.values()])
        return df.sort_values("macro_f1", ascending=False).reset_index(drop=True)
