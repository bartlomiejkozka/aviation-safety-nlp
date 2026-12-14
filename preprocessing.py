#!/usr/bin/env python3
"""ASRS dataset loading and aviation-aware narrative preprocessing.

Extracts the exact preprocessing pipeline developed in Milestone 2
(`notebooks/2026-11-15-primary-problem.ipynb`) into a reusable module so
`notebooks/final-experiments.ipynb` can load or prepare the 20,000-report
corpus for the 4 target `Primary Problem` classes cleanly.
"""

from __future__ import annotations

import json
import re
import string
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pandas as pd

COLUMN = "Primary Problem"
CLASSES = ["Human Factors", "Aircraft", "Procedure", "Weather"]
START_DATE = pd.Timestamp("2009-06-01")

# Aviation-critical negations and spatial prepositions kept intentionally.
KEEP_WORDS = {
    "no", "nor", "not", "against", "above", "below", "up", "down",
    "on", "off", "over", "under", "before", "after", "out",
}

ABBREVIATIONS = {
    "acft": "aircraft", "rwy": "runway", "twy": "taxiway", "wx": "weather",
    "hdg": "heading", "kts": "knots", "kt": "knots", "ft": "feet",
    "fpm": "feet per minute", "nm": "nautical miles", "approx": "approximately",
    "inop": "inoperative", "thru": "through", "nav": "navigation",
    "comm": "communication", "eng": "engine", "hyd": "hydraulic",
    "mx": "maintenance", "maint": "maintenance", "pax": "passengers",
    "freq": "frequency", "info": "information", "pnf": "pilot not flying",
    "capt": "captain", "f/o": "first officer",
}

# Expanded only when capitalized to avoid corrupting "3 pm" or "can't".
UPPERCASE_ABBREVIATIONS = {
    "FO": "first officer", "CA": "captain", "PF": "pilot flying",
    "PM": "pilot monitoring", "FA": "flight attendant",
    "FAs": "flight attendants", "AP": "autopilot", "ALT": "altitude",
}

# De-identification placeholders: times (XA:50), airports/fixes (ZZZ, ZZZ1),
# runways (XX, XXL, YYR) and codes (XXXX).
PLACEHOLDER_RE = re.compile(
    r"\b(?:X[A-Z]:\d\d(?:hr)?|Z{2,}\d*|X[A-Z][LRC]?|X{3,}|Y{2,}[LRC]?)\b"
)
# ASRS CSV exports replace commas with semicolons, including inside numbers ("24;000").
DIGIT_GROUP_RE = re.compile(r"(?<=\d);(?=\d{3}\b)")


def ensure_nltk_resources() -> None:
    """Download required NLTK corpora/taggers quietly if not already present."""
    import nltk

    resources = [
        "stopwords",
        "wordnet",
        "omw-1.4",
        "averaged_perceptron_tagger_eng",
        "punkt_tab",
    ]
    for resource in resources:
        nltk.download(resource, quiet=True)


@lru_cache(maxsize=1)
def _nlp_tools():
    """Lazy-load NLTK stop words, lemmatizer, and stemmer once."""
    ensure_nltk_resources()
    from nltk.corpus import stopwords, wordnet
    from nltk.stem import SnowballStemmer, WordNetLemmatizer

    stop_words = (set(stopwords.words("english")) - KEEP_WORDS) | {"would", "could", "also"}
    wordnet_pos = {
        "J": wordnet.ADJ,
        "V": wordnet.VERB,
        "N": wordnet.NOUN,
        "R": wordnet.ADV,
    }
    lemmatizer = WordNetLemmatizer()
    stemmer = SnowballStemmer("english")
    return stop_words, wordnet, wordnet_pos, lemmatizer, stemmer


def clean_text(text: str) -> str:
    """ASRS-specific clean-up before tokenizing (keeps sentence context intact)."""
    text = DIGIT_GROUP_RE.sub("", str(text)).replace(";", ",")
    text = re.sub(r"\b([Cc]a)n't\b", r"\1n not", text)
    text = re.sub(r"\b([Ww])on't\b", r"\1ill not", text)
    text = re.sub(r"n't\b", " not", text)
    text = PLACEHOLDER_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    """Split into words and punctuation, expanding common aviation abbreviations."""
    ensure_nltk_resources()
    from nltk import word_tokenize

    tokens: list[str] = []
    for token in word_tokenize(text):
        full = UPPERCASE_ABBREVIATIONS.get(token) or ABBREVIATIONS.get(token.lower())
        tokens.extend(full.split() if full else [token])
    return tokens


def edits1(word: str) -> set[str]:
    """All strings one deletion, transposition, replacement, or insertion away."""
    letters = string.ascii_lowercase
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = {a + b[1:] for a, b in splits if b}
    transposes = {a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1}
    replaces = {a + c + b[1:] for a, b in splits if b for c in letters}
    inserts = {a + c + b for a, b in splits for c in letters}
    return deletes | transposes | replaces | inserts


def build_spelling_corrections(
    counts: Counter, max_rare: int = 2, min_common: int = 50
) -> dict[str, str]:
    """Map rare non-dictionary words to the most frequent word one edit away."""
    _, wordnet, _, _, _ = _nlp_tools()
    corrections: dict[str, str] = {}
    for word, n in counts.items():
        if n > max_rare or len(word) < 5 or not word.isalpha() or wordnet.synsets(word):
            continue
        candidates = [(counts[c], c) for c in edits1(word) if counts.get(c, 0) >= min_common]
        if candidates:
            corrections[word] = max(candidates)[1]
    return corrections


def correct_spelling(tokens: list[str], corrections: dict[str, str]) -> list[str]:
    """Apply corpus-learned corrections to lowercase tokens only."""
    return [corrections.get(t, t) if t.islower() else t for t in tokens]


@lru_cache(maxsize=65536)
def _lemma_cached(word: str, tag_prefix: str) -> str:
    _, wordnet, wordnet_pos, lemmatizer, _ = _nlp_tools()
    return lemmatizer.lemmatize(word, wordnet_pos.get(tag_prefix, wordnet.NOUN))


@lru_cache(maxsize=65536)
def stem_word(word: str) -> str:
    _, _, _, _, stemmer = _nlp_tools()
    return stemmer.stem(word)


def lemmatize_tokens(tokens: list[str]) -> list[str]:
    """Lowercased lemmas using POS tags from the full sentence."""
    from nltk import pos_tag

    return [_lemma_cached(token.lower(), tag[:1]) for token, tag in pos_tag(tokens)]


def remove_noise(words: list[str]) -> list[str]:
    """Drop punctuation, standalone numbers, 1-char words, and non-critical stop words."""
    stop_words, _, _, _, _ = _nlp_tools()
    kept: list[str] = []
    for word in words:
        for part in re.split(r"[^a-z0-9]+", word):
            if len(part) > 1 and not part.isdigit() and part not in stop_words:
                kept.append(part)
    return kept


def preprocess_narrative(text: str, corrections: dict[str, str]) -> list[str]:
    """Full aviation NLP pipeline: raw narrative -> cleaned list of lemmas."""
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    corrected = correct_spelling(tokens, corrections)
    lemmas = lemmatize_tokens(corrected)
    return remove_noise(lemmas)


def _prepare_dataframe(
    pool: pd.DataFrame,
    texts: pd.Series,
    corrections_path: Path | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run cleaning, spelling correction, lemmatization, and stemming on `texts`."""
    if corrections_path is not None and corrections_path.exists():
        corrections = json.loads(corrections_path.read_text(encoding="utf-8"))
    else:
        if verbose:
            print("Building domain spelling dictionary from corpus...")
        counts = Counter(t.lower() for txt in texts for t in tokenize(clean_text(txt)))
        corrections = build_spelling_corrections(counts)
        if corrections_path is not None:
            corrections_path.parent.mkdir(parents=True, exist_ok=True)
            corrections_path.write_text(
                json.dumps(corrections, indent=0, sort_keys=True), encoding="utf-8"
            )

    lemma_lists: list[list[str]] = []
    cleaned_texts: list[str] = []
    total = len(texts)
    for i, narrative in enumerate(texts, 1):
        cleaned_texts.append(clean_text(narrative))
        lemma_lists.append(preprocess_narrative(narrative, corrections))
        if verbose and i % 2500 == 0:
            print(f"  Preprocessed {i:,} / {total:,} narratives...")

    result = pd.DataFrame(
        {
            "Date": pool["Date"] if "Date" in pool.columns else "",
            COLUMN: pool[COLUMN].str.strip(),
            "narrative": texts.values,
            "cleaned": cleaned_texts,
            "lemmas": [" ".join(words) for words in lemma_lists],
            "stems": [" ".join(stem_word(w) for w in words) for words in lemma_lists],
        },
        index=pool.index,
    )
    # Remove any rows that became empty after stop-word removal.
    result = result[result["lemmas"].str.len() > 0].copy()
    return result


def load_or_prepare_dataset(
    root: Path,
    max_reports: int = 20_000,
    classes: list[str] | None = None,
    start_date: pd.Timestamp = START_DATE,
    allow_temp_fallback: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """Load or build the preprocessed ASRS dataset (up to `max_reports` latest reports).

    Resolution order:
    1. `data/processed/narratives_preprocessed_20k.csv` (fast cached file for final experiments).
    2. `data/processed/narratives_preprocessed.csv` (cache from Milestone 2 notebook, joined with
       `data/merged.csv` if raw/cleaned narratives are needed).
    3. `data/merged.csv` (raw merged ASRS exports from `download_asrs.py` + `merge_csv.py`):
       filters to the 4 target `Primary Problem` classes since `start_date`, keeps the latest
       `max_reports` reports, preprocesses them, and caches the result.
    4. Optional smoke-test fallback (`temp/asrs_selected_features.pkl`) when `allow_temp_fallback=True`.
    """
    classes = classes or CLASSES
    processed_dir = root / "data" / "processed"
    cache_20k = processed_dir / f"narratives_preprocessed_{max_reports // 1000}k.csv"
    milestone2_cache = processed_dir / "narratives_preprocessed.csv"
    merged_csv = root / "data" / "merged.csv"
    corrections_path = processed_dir / "spelling_corrections.json"

    # 1. Dedicated final-experiments cache
    if cache_20k.exists():
        if verbose:
            print(f"Loading cached preprocessed dataset from {cache_20k}")
        df = pd.read_csv(cache_20k, dtype=str).set_index("ACN")
        df = df[df[COLUMN].isin(classes)].dropna(subset=["lemmas", COLUMN])
        return df.head(max_reports)

    # 2. Milestone 2 cache
    if milestone2_cache.exists():
        if verbose:
            print(f"Loading Milestone 2 preprocessed cache from {milestone2_cache}")
        df = pd.read_csv(milestone2_cache, dtype=str).set_index("ACN")
        df = df[df[COLUMN].isin(classes)].dropna(subset=["lemmas", COLUMN])
        if "Date" in df.columns:
            df["_dt"] = pd.to_datetime(df["Date"], format="%Y%m", errors="coerce")
            df["_acn"] = df.index.astype(int)
            df = df.sort_values(["_dt", "_acn"], ascending=False).drop(columns=["_dt", "_acn"])
        df = df.head(max_reports).copy()

        if "narrative" not in df.columns and merged_csv.exists():
            raw = pd.read_csv(
                merged_csv, header=1, usecols=["ACN", "Narrative", "Narrative.1"], dtype=str
            ).drop_duplicates(subset="ACN").set_index("ACN")
            combined = (raw["Narrative"].fillna("") + " " + raw["Narrative.1"].fillna("")).str.strip()
            df["narrative"] = combined.reindex(df.index).fillna(df["lemmas"])
            df["cleaned"] = [clean_text(t) for t in df["narrative"]]
        elif "narrative" not in df.columns:
            df["narrative"] = df["lemmas"]
            df["cleaned"] = df["lemmas"]

        processed_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_20k)
        return df

    # 3. Build from raw merged ASRS CSV (`download_asrs.py` + `merge_csv.py`)
    if merged_csv.exists():
        if verbose:
            print(f"Reading raw ASRS exports from {merged_csv}...")
        raw = pd.read_csv(
            merged_csv,
            header=1,
            usecols=["ACN", "Date", COLUMN, "Narrative", "Narrative.1"],
            dtype=str,
        )
        raw = raw.dropna(how="all").drop_duplicates(subset="ACN")
        raw["date"] = pd.to_datetime(raw["Date"], format="%Y%m", errors="coerce")
        raw["acn"] = pd.to_numeric(raw["ACN"], errors="coerce")
        raw = raw.dropna(subset=["date", "acn"])
        raw["acn"] = raw["acn"].astype(int)

        pool = raw[
            (raw["date"] >= start_date)
            & raw[COLUMN].fillna("").str.strip().isin(classes)
            & (raw["Narrative"].fillna("").str.len() > 50)
        ].copy()

        # Keep the latest `max_reports` valid reports (ordered by incident month & ACN).
        pool = pool.sort_values(["date", "acn"], ascending=False).head(max_reports)
        pool = pool.set_index("ACN")
        texts = (pool["Narrative"].fillna("") + " " + pool["Narrative.1"].fillna("")).str.strip()

        if verbose:
            print(
                f"Selected {len(pool):,} latest 4-class reports "
                f"({pool['date'].min():%b %Y} – {pool['date'].max():%b %Y}). Starting preprocessing..."
            )
        prepared = _prepare_dataframe(pool, texts, corrections_path=corrections_path, verbose=verbose)
        processed_dir.mkdir(parents=True, exist_ok=True)
        prepared.to_csv(cache_20k)
        if verbose:
            print(f"Saved preprocessed dataset ({len(prepared):,} rows) to {cache_20k}")
        return prepared

    # 4. Optional fallback to `temp/asrs_selected_features.pkl` for quick testing before downloading
    temp_pkl = root / "temp" / "asrs_selected_features.pkl"
    if allow_temp_fallback and temp_pkl.exists():
        if verbose:
            print(
                f"[FALLBACK MODE] {merged_csv} not found. "
                f"Running on repository sample {temp_pkl} (not cached to data/processed/)."
            )
        sample = pd.read_pickle(temp_pkl)
        sample = sample.dropna(subset=["Combined_Narrative", COLUMN]).copy()
        sample[COLUMN] = sample[COLUMN].astype(str).str.strip()
        sample = sample[sample[COLUMN].isin(classes)]
        sample = sample[sample["Combined_Narrative"].astype(str).str.len() > 50]
        if "ACN" in sample.columns:
            sample["ACN"] = sample["ACN"].astype(str)
            sample = sample.drop_duplicates(subset="ACN").set_index("ACN")
        sample = sample.head(max_reports)
        texts = sample["Combined_Narrative"].astype(str).str.strip()
        return _prepare_dataframe(sample, texts, corrections_path=None, verbose=verbose)

    raise FileNotFoundError(
        f"Could not find ASRS data at {merged_csv} or {milestone2_cache}.\n"
        "Download ~20k recent reports using the repository helper scripts first:\n"
        "    python download_asrs.py --start 2021-01 --end 2026-12\n"
        "    python merge_csv.py\n"
        "Or set `ALLOW_TEMP_FALLBACK = True` in the notebook to test on `temp/asrs_selected_features.pkl`."
    )
