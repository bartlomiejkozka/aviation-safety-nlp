"""Extra statistics for the report that are not in notebooks/final-experiments.ipynb.

Uses the same 20,000 reports, the same split (seed 42) and the same modules as the notebook.
    python report/scripts/extra_experiments.py models       # baselines, paired tests, error analysis
    python report/scripts/extra_experiments.py curve        # learning curve (also with older reports)
    python report/scripts/extra_experiments.py transformer  # frozen sentence-transformer vectors
    python report/scripts/extra_experiments.py text         # raw text / stems / lemmas, Naive Bayes, cross-validation
Output: report/data/*.csv and report/data/*.json
"""
import functools, json, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import nltk.tag
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

import preprocessing as P
from classification import balanced_sample, stratified_holdout
from experiments import (EmbeddingSpec, FittedEmbedding, fit_embeddings, make_classifier_specs,
                         make_embedding_specs, run_classification_grid)

OUT, CACHE = ROOT / "report" / "data", ROOT / "data" / "processed"
CSV = next(p for p in (ROOT / "data" / "merged.csv", ROOT / "merged.csv") if p.exists())
CLASSES, COL = P.CLASSES, P.COLUMN
CORR = CACHE / "report_spelling_corrections.json"
nltk.tag._get_tagger = functools.lru_cache(None)(nltk.tag._get_tagger)  # load the tagger once


def macro(y, p):
    return f1_score(y, p, labels=CLASSES, average="macro")


def _lemmas(texts):
    P.ensure_nltk_resources = lambda: None
    corr = json.loads(CORR.read_text())
    return [" ".join(P.preprocess_narrative(t, corr)) for t in texts]


def load_pool():
    """All 70,869 four-class reports since June 2009, newest first."""
    cache = CACHE / "report_pool.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    CACHE.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(CSV, header=1, usecols=["ACN", "Date", COL, "Narrative", "Narrative.1"], dtype=str)
    raw = raw.dropna(how="all").drop_duplicates("ACN")
    raw["date"] = pd.to_datetime(raw["Date"], format="%Y%m", errors="coerce")
    raw["acn"] = pd.to_numeric(raw["ACN"], errors="coerce")
    raw = raw.dropna(subset=["date", "acn"])
    pool = raw[(raw["date"] >= P.START_DATE) & raw[COL].fillna("").str.strip().isin(CLASSES)
               & (raw["Narrative"].fillna("").str.len() > 50)]
    pool = pool.sort_values(["date", "acn"], ascending=False).set_index("ACN")
    text = (pool["Narrative"].fillna("") + " " + pool["Narrative.1"].fillna("")).str.strip()
    P.ensure_nltk_resources()
    if not CORR.exists():
        counts = Counter(t.lower() for x in text.head(20_000) for t in P.tokenize(P.clean_text(x)))
        CORR.write_text(json.dumps(P.build_spelling_corrections(counts)))
    chunks = [text.iloc[i:i + 500].tolist() for i in range(0, len(text), 500)]
    with ProcessPoolExecutor(8) as ex:
        lemmas = [x for part in ex.map(_lemmas, chunks) for x in part]
    out = pd.DataFrame({"Date": pool["Date"], COL: pool[COL].str.strip(), "narrative": text,
                        "cleaned": [P.clean_text(t) for t in text], "lemmas": lemmas}, index=pool.index)
    out.to_pickle(cache)
    return out


def split(pool):
    data = pool.head(20_000)
    data = data[data["lemmas"].str.len() > 0]
    rest, test = stratified_holdout(data, COL, test_size=0.2, random_state=42)
    return balanced_sample(rest, COL, n=min(16_000, len(rest)), random_state=42), test


def models(pool):
    train, test = split(pool)
    ytr, yte = train[COL], test[COL]
    y, out = yte.to_numpy(), {}
    for s in ("most_frequent", "stratified"):
        p = DummyClassifier(strategy=s, random_state=42).fit(ytr, ytr).predict(yte)
        out[f"baseline {s}"] = {"macro_f1": macro(y, p), "accuracy": accuracy_score(y, p)}

    names = ("BoW", "TF-IDF", "Word2Vec (Skip-gram + TF-IDF)")
    emb = fit_embeddings([s for s in make_embedding_specs() if s.name in names], train["lemmas"], test["lemmas"])
    clf = {c.name: c for c in make_classifier_specs()}

    def run(e, c):
        _, ev, _, sc = run_classification_grid({e: emb[e]}, [clf[c]], ytr, yte, labels=CLASSES, verbose=False)
        return f"{e} + {c}", ev[(e, c)].y_pred.to_numpy(), sc[(e, c)]

    runs = Parallel(6)(delayed(run)(e, c) for e in names for c in ("Linear SVM", "Logistic Regression", "RBF SVM"))
    pred, score = {k: p for k, p, _ in runs}, {k: s for k, _, s in runs}

    # Paired bootstrap on the test set: best model minus each other model.
    best, rng = "BoW + RBF SVM", np.random.default_rng(0)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
    for k, p in pred.items():
        row = {"macro_f1": macro(y, p), "accuracy": accuracy_score(y, p)}
        if k != best:
            diff = [macro(y[i], pred[best][i]) - macro(y[i], p[i]) for i in idx]
            row["best_minus_this"], row["ci95"] = macro(y, pred[best]) - macro(y, p), np.percentile(diff, [2.5, 97.5]).tolist()
        order = np.argsort(-score[k], axis=1)[:, :2]
        row["top2_accuracy"] = float((np.array(CLASSES)[order] == y[:, None]).any(1).mean())
        out[k] = row

    # Accuracy when only the most confident predictions are accepted.
    s = score["TF-IDF + Logistic Regression"]
    ok, order = np.array(CLASSES)[s.argmax(1)] == y, np.argsort(-s.max(1))
    n = np.arange(1, len(y) + 1)
    pd.DataFrame({"coverage": n / len(y), "accuracy": np.cumsum(ok[order]) / n}).to_csv(OUT / "coverage.csv", index=False)

    # Do the "wrong" answers appear among the contributing factors coded by the ASRS analysts?
    cf = "Contributing Factors / Situations"
    raw = pd.read_csv(CSV, header=1, usecols=["ACN", cf], dtype=str).drop_duplicates("ACN").set_index("ACN")
    factors = [{v.strip() for v in str(x).split(";")} for x in raw[cf].reindex(test.index)]
    p = pred["TF-IDF + RBF SVM"]
    listed, wrong = np.array([a in f for a, f in zip(p, factors)]), p != y
    proc = (y == "Procedure") & (p == "Human Factors")
    out["errors (TF-IDF + RBF SVM)"] = {
        "reports with 2+ contributing factors": float(np.mean([len(f) > 1 for f in factors])),
        "errors": int(wrong.sum()), "predicted class is a listed factor": float(listed[wrong].mean()),
        "same for a random wrong class": float(np.mean([np.mean([c in f for c in CLASSES if c != t])
                                                        for t, f, w in zip(y, factors, wrong) if w])),
        "Procedure->Human Factors errors": int(proc.sum()), "with Human Factors listed": float(listed[proc].mean()),
        "accuracy, 1 of the 4 classes listed": float((~wrong)[[len(f & set(CLASSES)) == 1 for f in factors]].mean()),
        "accuracy, 2+ of the 4 classes listed": float((~wrong)[[len(f & set(CLASSES)) > 1 for f in factors]].mean()),
    }
    (OUT / "models.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def curve(pool):
    train, test = split(pool)
    pool = pool[(pool["lemmas"].str.len() > 0) & ~pool.index.isin(test.index)]
    older = pool[~pool.index.isin(train.index)]

    def go(n, seed):
        if n < 16_000:
            tr = train.groupby(COL, group_keys=False).sample(frac=n / 16_000, random_state=seed)
        else:
            tr = pd.concat([train, older.head(n - 16_000)])
        vec = TfidfVectorizer(sublinear_tf=True, max_features=3000, ngram_range=(1, 2))
        X = vec.fit_transform(tr["lemmas"])
        svm = LinearSVC(class_weight="balanced", max_iter=2500, random_state=42, dual="auto").fit(X, tr[COL])
        p = svm.predict(vec.transform(test["lemmas"]))
        return [n, seed, macro(test[COL], p), *f1_score(test[COL], p, labels=CLASSES, average=None)]

    jobs = [(n, s) for n in (250, 500, 1000, 2000, 4000, 8000) for s in range(5)] + [(16_000, 0), (32_000, 0), (len(pool), 0)]
    df = pd.DataFrame(Parallel(6)(delayed(go)(*j) for j in jobs), columns=["n", "seed", "macro_f1", *CLASSES])
    df.to_csv(OUT / "learning_curve.csv", index=False)
    print(df.groupby("n").mean().round(3))


def transformer(pool):
    from sentence_transformers import SentenceTransformer
    train, test = split(pool)
    rows = []
    for tag, name in (("MiniLM-L6", "sentence-transformers/all-MiniLM-L6-v2"), ("MPNet-base", "sentence-transformers/all-mpnet-base-v2")):
        m = SentenceTransformer(name)
        m.max_seq_length = 256
        A, B = (m.encode(d["cleaned"].tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False) for d in (train, test))
        fe = FittedEmbedding(EmbeddingSpec(tag, "Transformer", None), None, A, B, 0, 0)
        specs = [c for c in make_classifier_specs() if c.name != "Random Forest"]
        rows.append(run_classification_grid({tag: fe}, specs, train[COL], test[COL], labels=CLASSES, verbose=False)[0])
    pd.concat(rows).to_csv(OUT / "transformer_grid.csv", index=False)
    print(pd.concat(rows)[["embedding", "classifier", "accuracy", "macro_f1", "macro_auroc"]].round(3))


def _stem(texts):
    from nltk.stem import SnowballStemmer
    st = SnowballStemmer("english")
    return [" ".join(st.stem(w) for w in t.split()) for t in texts]


def text(pool):
    """Simple checks around the sparse vectors: text form, Naive Bayes, 5-fold cross-validation."""
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import Normalizer

    train, test = (d.copy() for d in split(pool))
    for d in (train, test):
        parts = [d["lemmas"].iloc[i:i + 1000].tolist() for i in range(0, len(d), 1000)]
        d["stems"] = [x for part in Parallel(6)(delayed(_stem)(t) for t in parts) for x in part]
        d["raw"] = d["narrative"].str.lower()
    kw = {"max_features": 3000, "ngram_range": (1, 2)}
    vec = {"BBoW": lambda: CountVectorizer(binary=True, **kw), "BoW": lambda: CountVectorizer(**kw),
           "TF-IDF": lambda: TfidfVectorizer(sublinear_tf=True, **kw)}
    clf = {"Linear SVM": lambda: LinearSVC(class_weight="balanced", max_iter=2500, random_state=42, dual="auto"),
           "Logistic Regression": lambda: LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
           "Naive Bayes": MultinomialNB}

    def make(v, c):
        # Naive Bayes works on the counts themselves, the linear models on rows of length 1.
        return make_pipeline(vec[v](), clf[c]()) if c == "Naive Bayes" else make_pipeline(vec[v](), Normalizer(), clf[c]())

    def holdout(form, v, c):
        p = make(v, c).fit(train[form], train[COL]).predict(test[form])
        return {"text": form, "vectors": v, "classifier": c, "macro_f1": macro(test[COL], p), "accuracy": accuracy_score(test[COL], p)}

    def cv(v, c):
        s = cross_val_score(make(v, c), train["lemmas"], train[COL], scoring="f1_macro", cv=StratifiedKFold(5, shuffle=True, random_state=42))
        return {"text": "lemmas", "vectors": v, "classifier": c, "cv_mean": s.mean(), "cv_std": s.std(ddof=1)}

    size = {f: len(CountVectorizer().fit(train[f]).vocabulary_) for f in ("raw", "lemmas", "stems")}
    print("vocabulary of the training corpus:", size)
    (OUT / "vocabulary.json").write_text(json.dumps(size))
    a = Parallel(6)(delayed(holdout)(f, v, c) for f in ("raw", "lemmas", "stems") for v in vec for c in clf)
    b = Parallel(6)(delayed(cv)(v, c) for v in vec for c in clf)
    df = pd.DataFrame(a).merge(pd.DataFrame(b), how="left", on=["text", "vectors", "classifier"])
    df.to_csv(OUT / "text_forms.csv", index=False)
    print(df.round(4).to_string())


if __name__ == "__main__":
    {"models": models, "curve": curve, "transformer": transformer, "text": text}[sys.argv[1]](load_pool())
