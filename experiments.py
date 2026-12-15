#!/usr/bin/env python3
"""Feature extractors, classification grid, clustering suite, and visualizations.

Builds on `classification.py` (keeping 100% backward compatibility with Milestone 2)
to support `notebooks/final-experiments.ipynb`:
- 10 text representations across 4 families:
  * Sparse: BBoW, BoW, TF-IDF (must-have baseline)
  * SVD / LSA: BoW + SVD, TF-IDF + SVD (TruncatedSVD + L2 normalization)
  * Word2Vec: CBOW, Skip-gram, Skip-gram + TF-IDF weighted pooling
  * Doc2Vec: PV-DBOW (dm=0), PV-DM (dm=1)
- 5 classification model families:
  * Logistic Regression, Linear SVM, RBF SVM, Random Forest, MLP
- 3 clustering model families + diagnostics:
  * K-Means, Agglomerative Clustering (+ O(n^2) scaling benchmark),
    DBSCAN (+ k-distance knee optimal eps finder & BoW cosine vs euclidean analysis)
"""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    f1_score,
    homogeneity_completeness_v_measure,
    normalized_mutual_info_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.utils.class_weight import compute_sample_weight

from classification import (
    BASELINE,
    DEFAULT_TFIDF,
    Doc2VecVectorizer,
    Evaluation,
    GRID,
    SEQUENTIAL,
    SURFACE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    _ink_on,
    _style,
    simple_tokens,
)

# Harmonious editorial palette extending `classification.SERIES_COLORS` for 4+ families.
PALETTE = [
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#1baf7a",  # aqua/green
    "#8b5cf6",  # violet
    "#d9468f",  # magenta
    "#ca8a04",  # amber
]


class SafeTruncatedSVD(BaseEstimator, TransformerMixin):
    """TruncatedSVD wrapper that clamps `n_components` safely on smaller vocabularies."""

    def __init__(self, n_components: int = 100, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X, y=None):
        max_valid = max(2, min(X.shape[0] - 1, X.shape[1] - 1))
        actual = min(self.n_components, max_valid)
        self.svd_ = TruncatedSVD(n_components=actual, random_state=self.random_state)
        self.svd_.fit(X)
        return self

    def transform(self, X) -> np.ndarray:
        return self.svd_.transform(X)

    @property
    def explained_variance_ratio_(self) -> np.ndarray:
        return self.svd_.explained_variance_ratio_

    @property
    def components_(self) -> np.ndarray:
        return self.svd_.components_


class Word2VecVectorizer(BaseEstimator, TransformerMixin):
    """Document embeddings learned via Gensim Word2Vec (CBOW `sg=0` or Skip-gram `sg=1`).

    Aggregates word embeddings into a single fixed-length document vector using either:
    - `pooling="mean"`: unweighted mean of in-vocabulary token vectors, or
    - `pooling="tfidf"`: IDF-weighted sum/mean learned strictly on training texts (zero leakage).
    """

    def __init__(
        self,
        vector_size: int = 100,
        sg: int = 0,
        pooling: str = "mean",
        window: int = 5,
        min_count: int = 2,
        epochs: int = 20,
        workers: int = 4,
        seed: int = 42,
        tokenizer=None,
    ):
        self.vector_size = vector_size
        self.sg = sg
        self.pooling = pooling
        self.window = window
        self.min_count = min_count
        self.epochs = epochs
        self.workers = workers
        self.seed = seed
        self.tokenizer = tokenizer

    def _tokens(self, text: str) -> list[str]:
        return (self.tokenizer or simple_tokens)(str(text))

    def fit(self, texts, y=None):
        from gensim.models import Word2Vec

        tokenized = [self._tokens(t) for t in texts]
        self.model_ = Word2Vec(
            sentences=tokenized,
            vector_size=self.vector_size,
            sg=self.sg,
            window=self.window,
            min_count=self.min_count,
            epochs=self.epochs,
            workers=self.workers,
            seed=self.seed,
        )
        self.idf_: dict[str, float] | None = None
        if self.pooling == "tfidf":
            tfidf = TfidfVectorizer(
                tokenizer=self._tokens,
                lowercase=False,
                token_pattern=None,
                min_df=self.min_count,
            )
            tfidf.fit(texts)
            self.idf_ = dict(zip(tfidf.get_feature_names_out(), tfidf.idf_))
        elif self.pooling != "mean":
            raise ValueError(f"Unsupported pooling={self.pooling!r}; use 'mean' or 'tfidf'")
        return self

    def _doc_vector(self, tokens: list[str]) -> np.ndarray:
        wv = self.model_.wv
        valid = [w for w in tokens if w in wv]
        if not valid:
            return np.zeros(self.vector_size, dtype=np.float32)
        vectors = np.asarray([wv[w] for w in valid], dtype=np.float32)
        if self.pooling == "tfidf" and self.idf_ is not None:
            weights = np.asarray([self.idf_.get(w, 1.0) for w in valid], dtype=np.float32)
            weight_sum = float(weights.sum())
            if weight_sum > 0:
                return (vectors * weights[:, None]).sum(axis=0) / weight_sum
        return vectors.mean(axis=0)

    def transform(self, texts) -> np.ndarray:
        return np.vstack([self._doc_vector(self._tokens(t)) for t in texts])


def compare_word2vec_neighbors(
    cbow_vec: Word2VecVectorizer,
    skipgram_vec: Word2VecVectorizer,
    query_words: list[str],
    topn: int = 5,
) -> pd.DataFrame:
    """Compare nearest semantic neighbors in CBOW vs Skip-gram for domain aviation words."""
    rows = []
    for word in query_words:
        cbow_neighbors = (
            ", ".join(f"{w} ({sim:.2f})" for w, sim in cbow_vec.model_.wv.most_similar(word, topn=topn))
            if word in cbow_vec.model_.wv
            else "(out of vocab)"
        )
        sg_neighbors = (
            ", ".join(f"{w} ({sim:.2f})" for w, sim in skipgram_vec.model_.wv.most_similar(word, topn=topn))
            if word in skipgram_vec.model_.wv
            else "(out of vocab)"
        )
        rows.append({"Term": word, "Word2Vec CBOW": cbow_neighbors, "Word2Vec Skip-gram": sg_neighbors})
    return pd.DataFrame(rows).set_index("Term")


def top_svd_topics(svd_pipeline: Pipeline, n_topics: int = 6, n_words: int = 8) -> pd.DataFrame:
    """Extract highest-loading positive words for the leading LSA / TruncatedSVD components."""
    vec_step = svd_pipeline.named_steps.get("tfidf") or svd_pipeline.named_steps.get("bow")
    svd_step = svd_pipeline.named_steps["svd"]
    vocab = vec_step.get_feature_names_out()
    comps = svd_step.components_
    ratios = svd_step.explained_variance_ratio_
    rows = []
    for idx in range(min(n_topics, comps.shape[0])):
        top_idx = comps[idx].argsort()[::-1][:n_words]
        rows.append(
            {
                "Component": f"SVD-{idx + 1}",
                "Var. share": f"{ratios[idx]:.2%}",
                "Top positive terms": ", ".join(vocab[top_idx]),
            }
        )
    return pd.DataFrame(rows).set_index("Component")


# --- Registries for Embeddings & Classifiers ------------------------------------


@dataclass(frozen=True)
class EmbeddingSpec:
    name: str
    family: str
    transformer: BaseEstimator


@dataclass(frozen=True)
class ClassifierSpec:
    name: str
    estimator: BaseEstimator
    scale_dense: bool = True
    uses_sample_weight: bool = False


def make_embedding_specs(
    max_features: int = DEFAULT_TFIDF["max_features"],
    svd_features: int = 5000,
    svd_components: int = 100,
    vector_size: int = 100,
    epochs: int = 20,
    workers: int = 4,
    seed: int = 42,
) -> list[EmbeddingSpec]:
    """Build the 10 text representation pipelines across 4 distinct families."""
    ngram = DEFAULT_TFIDF["ngram_range"]
    return [
        EmbeddingSpec(
            "BBoW",
            "Sparse",
            CountVectorizer(binary=True, max_features=max_features, ngram_range=ngram),
        ),
        EmbeddingSpec(
            "BoW",
            "Sparse",
            CountVectorizer(binary=False, max_features=max_features, ngram_range=ngram),
        ),
        EmbeddingSpec(
            "TF-IDF",
            "Sparse",
            TfidfVectorizer(sublinear_tf=True, max_features=max_features, ngram_range=ngram),
        ),
        EmbeddingSpec(
            f"BoW + SVD ({svd_components}D)",
            "SVD / LSA",
            Pipeline(
                [
                    ("bow", CountVectorizer(binary=False, max_features=svd_features, ngram_range=ngram)),
                    ("svd", SafeTruncatedSVD(n_components=svd_components, random_state=seed)),
                    ("norm", Normalizer(copy=False)),
                ]
            ),
        ),
        EmbeddingSpec(
            f"TF-IDF + SVD ({svd_components}D)",
            "SVD / LSA",
            Pipeline(
                [
                    ("tfidf", TfidfVectorizer(sublinear_tf=True, max_features=svd_features, ngram_range=ngram)),
                    ("svd", SafeTruncatedSVD(n_components=svd_components, random_state=seed)),
                    ("norm", Normalizer(copy=False)),
                ]
            ),
        ),
        EmbeddingSpec(
            "Word2Vec (CBOW)",
            "Word2Vec",
            Word2VecVectorizer(
                vector_size=vector_size, sg=0, pooling="mean", epochs=epochs, workers=workers, seed=seed
            ),
        ),
        EmbeddingSpec(
            "Word2Vec (Skip-gram)",
            "Word2Vec",
            Word2VecVectorizer(
                vector_size=vector_size, sg=1, pooling="mean", epochs=epochs, workers=workers, seed=seed
            ),
        ),
        EmbeddingSpec(
            "Word2Vec (Skip-gram + TF-IDF)",
            "Word2Vec",
            Word2VecVectorizer(
                vector_size=vector_size, sg=1, pooling="tfidf", epochs=epochs, workers=workers, seed=seed
            ),
        ),
        EmbeddingSpec(
            "Doc2Vec (PV-DBOW)",
            "Doc2Vec",
            Doc2VecVectorizer(
                vector_size=vector_size, dm=0, epochs=epochs, workers=workers, seed=seed
            ),
        ),
        EmbeddingSpec(
            "Doc2Vec (PV-DM)",
            "Doc2Vec",
            Doc2VecVectorizer(
                vector_size=vector_size, dm=1, epochs=epochs, workers=workers, seed=seed
            ),
        ),
    ]


def make_classifier_specs(seed: int = 42) -> list[ClassifierSpec]:
    """Build 5 classifiers representing distinct algorithmic families."""
    lsvc_kwargs: dict[str, Any] = {
        "class_weight": "balanced",
        "max_iter": 2500,
        "random_state": seed,
    }
    if "dual" in inspect.signature(LinearSVC).parameters:
        lsvc_kwargs["dual"] = "auto"

    mlp_supports_sw = "sample_weight" in inspect.signature(MLPClassifier.fit).parameters

    return [
        ClassifierSpec(
            "Logistic Regression",
            LogisticRegression(max_iter=1500, class_weight="balanced", random_state=seed),
            scale_dense=True,
        ),
        ClassifierSpec(
            "Linear SVM",
            LinearSVC(**lsvc_kwargs),
            scale_dense=True,
        ),
        ClassifierSpec(
            "RBF SVM",
            SVC(kernel="rbf", class_weight="balanced", cache_size=500, random_state=seed),
            scale_dense=True,
        ),
        ClassifierSpec(
            "Random Forest",
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=seed,
            ),
            scale_dense=False,
        ),
        ClassifierSpec(
            "MLP",
            MLPClassifier(
                hidden_layer_sizes=(128, 64),
                early_stopping=True,
                max_iter=100,
                random_state=seed,
            ),
            scale_dense=True,
            uses_sample_weight=mlp_supports_sw,
        ),
    ]


# --- Classification Experiment Runner -------------------------------------------


@dataclass
class FittedEmbedding:
    spec: EmbeddingSpec
    transformer: BaseEstimator
    Z_train: Any
    Z_test: Any
    fit_seconds: float
    transform_seconds: float

    @property
    def n_features(self) -> int:
        return int(self.Z_train.shape[1])

    @property
    def is_sparse(self) -> bool:
        return sp.issparse(self.Z_train)


def fit_embeddings(
    specs: list[EmbeddingSpec],
    train_texts: pd.Series,
    test_texts: pd.Series,
    verbose: bool = True,
) -> dict[str, FittedEmbedding]:
    """Fit every feature extractor strictly on `train_texts` once, then transform train & test."""
    fitted: dict[str, FittedEmbedding] = {}
    for spec in specs:
        transformer = clone(spec.transformer)
        t0 = time.perf_counter()
        Z_train = transformer.fit_transform(train_texts)
        fit_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        Z_test = transformer.transform(test_texts)
        trans_sec = time.perf_counter() - t1

        entry = FittedEmbedding(spec, transformer, Z_train, Z_test, fit_sec, trans_sec)
        fitted[spec.name] = entry
        if verbose:
            kind = "sparse" if entry.is_sparse else "dense"
            print(
                f"  {spec.name:<30} -> {entry.n_features:>4} {kind:<6} dims "
                f"(fit {fit_sec:5.1f}s, test {trans_sec:4.1f}s)"
            )
    return fitted


def extract_class_scores(clf: BaseEstimator, X, labels: list[str]) -> np.ndarray:
    """Extract continuous class scores `(N, len(labels))` aligned strictly to `labels` order.

    Uses `predict_proba` when available (LogReg, Random Forest, MLP) and `decision_function`
    otherwise (LinearSVC, RBF SVC), reordering columns from `clf.classes_` to `labels`.
    """
    if hasattr(clf, "predict_proba"):
        raw = np.asarray(clf.predict_proba(X), dtype=np.float64)
    elif hasattr(clf, "decision_function"):
        raw = np.asarray(clf.decision_function(X), dtype=np.float64)
        if raw.ndim == 1:
            raw = np.column_stack([-raw, raw])
    else:
        # Fallback to one-hot hard predictions if an estimator exposes neither.
        preds = clf.predict(X)
        return np.column_stack([(preds == c).astype(np.float64) for c in labels])

    clf_classes = list(clf.classes_)
    col_map = {cls: idx for idx, cls in enumerate(clf_classes)}
    aligned = np.zeros((raw.shape[0], len(labels)), dtype=np.float64)
    for j, cls in enumerate(labels):
        if cls in col_map:
            aligned[:, j] = raw[:, col_map[cls]]
    return aligned


def bootstrap_macro_f1_ci(
    y_true: pd.Series,
    y_pred: pd.Series,
    labels: list[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute non-parametric bootstrap standard error and 95% CI for Macro F1 on the test set."""
    label_to_id = {c: i for i, c in enumerate(labels)}
    yt = y_true.map(label_to_id).to_numpy(dtype=np.int64)
    yp = y_pred.map(label_to_id).to_numpy(dtype=np.int64)
    n = len(yt)
    k_cls = len(labels)
    rng = np.random.default_rng(seed)

    # Vectorized confusion-cell encoding: cell = yt * K + yp in [0, K^2 - 1]
    cells = yt * k_cls + yp
    boot_scores = np.empty(n_boot, dtype=np.float64)
    diag_idx = np.arange(k_cls)
    for b in range(n_boot):
        sample_cells = cells[rng.integers(0, n, size=n)]
        cm = np.bincount(sample_cells, minlength=k_cls * k_cls).reshape(k_cls, k_cls)
        tp = cm[diag_idx, diag_idx].astype(np.float64)
        denom = cm.sum(axis=1) + cm.sum(axis=0)
        f1s = np.divide(2.0 * tp, denom, out=np.zeros(k_cls, dtype=np.float64), where=denom > 0)
        boot_scores[b] = f1s.mean()

    se = float(np.std(boot_scores, ddof=1))
    ci_low, ci_high = (float(v) for v in np.percentile(boot_scores, [2.5, 97.5]))
    return se, ci_low, ci_high


def compute_ovr_roc_metrics(
    y_true: pd.Series,
    y_scores: np.ndarray,
    labels: list[str],
) -> tuple[float, dict[str, float], dict[str, tuple[np.ndarray, np.ndarray]], tuple[np.ndarray, np.ndarray]]:
    """Compute One-vs-Rest (OvR) Macro AUROC, per-class AUROC, per-class ROC curves, and macro ROC curve."""
    y_arr = y_true.to_numpy()
    per_class_auroc: dict[str, float] = {}
    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    mean_fpr = np.linspace(0.0, 1.0, 250)
    interp_tprs: list[np.ndarray] = []

    for k, cls in enumerate(labels):
        y_bin = (y_arr == cls).astype(np.int32)
        if y_bin.min() == y_bin.max():
            per_class_auroc[cls] = np.nan
            curves[cls] = (np.array([0.0, 1.0]), np.array([0.0, 1.0]))
            continue
        scores_k = np.asarray(y_scores[:, k], dtype=np.float64)
        fpr, tpr, _ = roc_curve(y_bin, scores_k)
        auc_k = float(roc_auc_score(y_bin, scores_k))
        per_class_auroc[cls] = auc_k
        curves[cls] = (fpr, tpr)

        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        interp_tprs.append(interp_tpr)

    valid_aucs = [v for v in per_class_auroc.values() if not np.isnan(v)]
    macro_auroc = float(np.mean(valid_aucs)) if valid_aucs else np.nan
    if interp_tprs:
        mean_tpr = np.mean(interp_tprs, axis=0)
        mean_tpr[-1] = 1.0
    else:
        mean_tpr = mean_fpr.copy()
    return macro_auroc, per_class_auroc, curves, (mean_fpr, mean_tpr)


def run_classification_grid(
    embeddings: dict[str, FittedEmbedding],
    classifiers: list[ClassifierSpec],
    y_train: pd.Series,
    y_test: pd.Series,
    labels: list[str] | None = None,
    verbose: bool = True,
) -> tuple[
    pd.DataFrame,
    dict[tuple[str, str], Evaluation],
    dict[tuple[str, str], BaseEstimator],
    dict[tuple[str, str], np.ndarray],
]:
    """Evaluate all `(Embedding, Classifier)` pairs (including OvR Macro & per-class AUROC)."""
    labels = labels or y_test.value_counts().index.tolist()
    sample_weights = compute_sample_weight("balanced", y_train)

    rows: list[dict[str, Any]] = []
    evaluations: dict[tuple[str, str], Evaluation] = {}
    fitted_models: dict[tuple[str, str], BaseEstimator] = {}
    score_matrices: dict[tuple[str, str], np.ndarray] = {}

    for emb_name, emb in embeddings.items():
        # Pre-compute scaled features once per embedding (fit strictly on Z_train):
        # - Dense vectors (SVD, Word2Vec, Doc2Vec): feature-wise StandardScaler.
        # - Sparse term matrices (BBoW, BoW, TF-IDF): row-wise L2 Normalizer so margin/gradient
        #   classifiers (LogReg, Linear/RBF SVM, MLP) are not distorted by document length
        #   (idempotent on TF-IDF; leaves raw counts intact for tree ensembles where scale_dense=False).
        if not emb.is_sparse:
            scaler = StandardScaler()
            Z_train_scaled = scaler.fit_transform(emb.Z_train)
            Z_test_scaled = scaler.transform(emb.Z_test)
        else:
            norm = Normalizer(norm="l2")
            Z_train_scaled = norm.fit_transform(emb.Z_train)
            Z_test_scaled = norm.transform(emb.Z_test)

        for clf_spec in classifiers:
            clf = clone(clf_spec.estimator)
            X_tr = Z_train_scaled if clf_spec.scale_dense else emb.Z_train
            X_te = Z_test_scaled if clf_spec.scale_dense else emb.Z_test

            t0 = time.perf_counter()
            if clf_spec.uses_sample_weight:
                clf.fit(X_tr, y_train, sample_weight=sample_weights)
            else:
                clf.fit(X_tr, y_train)
            clf_fit_sec = time.perf_counter() - t0

            t1 = time.perf_counter()
            preds = pd.Series(clf.predict(X_te), index=y_test.index, name="predicted")
            y_scores = extract_class_scores(clf, X_te, labels)
            pred_sec = time.perf_counter() - t1

            ev = Evaluation(labels=labels, y_true=y_test, y_pred=preds)
            per_cls = ev.per_class()
            macro_auroc, per_cls_auroc, _, _ = compute_ovr_roc_metrics(y_test, y_scores, labels)

            key = (emb_name, clf_spec.name)
            evaluations[key] = ev
            fitted_models[key] = clf
            score_matrices[key] = y_scores

            row = {
                "embedding": emb_name,
                "family": emb.spec.family,
                "classifier": clf_spec.name,
                "dims": emb.n_features,
                "accuracy": ev.accuracy,
                "macro_f1": ev.macro_f1,
                "macro_auroc": macro_auroc,
                "macro_precision": float(per_cls["precision"].mean()),
                "macro_recall": float(per_cls["recall"].mean()),
                "embed_fit_s": emb.fit_seconds,
                "clf_fit_s": clf_fit_sec,
                "total_fit_s": emb.fit_seconds + clf_fit_sec,
                "predict_s": emb.transform_seconds + pred_sec,
            }
            for cls_name in labels:
                row[f"F1 ({cls_name})"] = float(per_cls.loc[cls_name, "f1"])
                row[f"AUROC ({cls_name})"] = float(per_cls_auroc[cls_name])
                row[f"Prec ({cls_name})"] = float(per_cls.loc[cls_name, "precision"])
                row[f"Rec ({cls_name})"] = float(per_cls.loc[cls_name, "recall"])
            rows.append(row)

        if verbose:
            best_row = max(
                (r for r in rows if r["embedding"] == emb_name), key=lambda r: r["macro_f1"]
            )
            print(
                f"  {emb_name:<30} | best: {best_row['classifier']:<19} "
                f"macro F1 = {best_row['macro_f1']:.3f}, AUROC = {best_row['macro_auroc']:.3f}"
            )

    return pd.DataFrame(rows), evaluations, fitted_models, score_matrices


# --- Clustering Suite & Diagnostics ---------------------------------------------


def _to_dense(Z) -> np.ndarray:
    return Z.toarray() if sp.issparse(Z) else np.asarray(Z, dtype=np.float64)


def _l2_normalize_rows(Z) -> np.ndarray:
    arr = _to_dense(Z).astype(np.float64, copy=True)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    np.divide(arr, norms, out=arr, where=norms > 1e-12)
    return arr


def find_optimal_eps(
    Z,
    min_samples: int = 10,
    metric: str = "cosine",
    trim_top_fraction: float = 0.02,
) -> tuple[float, np.ndarray, int]:
    """Compute sorted k-NN distances and detect the geometric knee/elbow `eps*` for DBSCAN.

    Trims the extreme `trim_top_fraction` outlier tail when drawing the reference chord
    so isolated anomalies do not distort the knee location.
    """
    X = _to_dense(Z) if metric != "cosine" else Z
    nn = NearestNeighbors(n_neighbors=min_samples, metric=metric, n_jobs=-1)
    nn.fit(X)
    distances, _ = nn.kneighbors(X)
    k_dist = np.sort(distances[:, -1])

    n = len(k_dist)
    end_idx = max(10, int(n * (1.0 - trim_top_fraction))) - 1
    xs = np.arange(end_idx + 1, dtype=np.float64)
    ys = k_dist[: end_idx + 1]

    # Normalize curve to unit square [0, 1]^2 and find max perpendicular distance from diagonal.
    x_norm = xs / max(xs[-1], 1.0)
    y_span = max(float(ys[-1] - ys[0]), 1e-12)
    y_norm = (ys - ys[0]) / y_span
    perp_gap = x_norm - y_norm
    knee_idx = int(np.argmax(perp_gap))
    eps_star = float(k_dist[knee_idx])
    if eps_star <= 0:
        positive = k_dist[k_dist > 0]
        eps_star = float(np.median(positive)) if len(positive) else 0.5
    return eps_star, k_dist, knee_idx


def evaluate_clustering(
    Z_dense: np.ndarray,
    cluster_labels: np.ndarray,
    y_true: pd.Series,
    sil_metric: str = "cosine",
) -> dict[str, Any]:
    """Compute internal (unsupervised) and external (vs 4 ASRS classes) cluster metrics."""
    labels = np.asarray(cluster_labels)
    non_noise = labels != -1
    n_noise = int((~non_noise).sum())
    noise_share = n_noise / len(labels)
    unique_clusters = sorted(c for c in set(labels) if c != -1)
    n_clusters = len(unique_clusters)

    # Internal metrics require >= 2 non-noise clusters and < N_valid clusters.
    sil = np.nan
    dbi = np.nan
    if n_clusters >= 2 and non_noise.sum() > n_clusters:
        try:
            sil = float(silhouette_score(Z_dense[non_noise], labels[non_noise], metric=sil_metric))
        except Exception:
            sil = np.nan
        try:
            dbi = float(davies_bouldin_score(Z_dense[non_noise], labels[non_noise]))
        except Exception:
            dbi = np.nan

    # External alignment against true ASRS `Primary Problem` labels:
    # reported both across all samples and across non-noise clustered points.
    # Note: arithmetic NMI equals V-measure (beta=1.0), so we report Homogeneity and Completeness
    # separately instead of duplicating NMI as V-measure.
    ari_all = float(adjusted_rand_score(y_true, labels))
    nmi_all = float(normalized_mutual_info_score(y_true, labels))
    hom_all, comp_all, _ = homogeneity_completeness_v_measure(y_true, labels)

    if non_noise.sum() >= 10 and n_clusters >= 2:
        ari_clean = float(adjusted_rand_score(y_true.iloc[non_noise], labels[non_noise]))
        nmi_clean = float(normalized_mutual_info_score(y_true.iloc[non_noise], labels[non_noise]))
    else:
        ari_clean, nmi_clean = np.nan, np.nan

    return {
        "n_clusters": n_clusters,
        "noise_share": noise_share,
        "silhouette": sil,
        "davies_bouldin": dbi,
        "ARI": ari_all,
        "NMI": nmi_all,
        "homogeneity": float(hom_all),
        "completeness": float(comp_all),
        "ARI_non_noise": ari_clean,
        "NMI_non_noise": nmi_clean,
    }


def run_clustering_grid(
    specs: list[EmbeddingSpec],
    texts: pd.Series,
    y_true: pd.Series,
    n_clusters: int = 4,
    dbscan_min_samples: int = 10,
    seed: int = 42,
    fitted_embeddings: dict[str, FittedEmbedding] | None = None,
    sample_indices: np.ndarray | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict[tuple[str, str], np.ndarray], dict[str, np.ndarray]]:
    """Run K-Means, Agglomerative, and DBSCAN across multiple text representations.

    When `fitted_embeddings` is provided (recommended), reuses the feature spaces learned on
    the full `train` corpus (slicing `Z_train[sample_indices]` when clustering a stratified
    subset of `train`, or transforming `texts` via the fitted transformer) rather than
    re-fitting Word2Vec/Doc2Vec/SVD on a small clustering subsample.

    L2-normalizes vectors for K-Means and Ward Agglomerative (so Euclidean distance is
    monotonically equivalent to Cosine distance on the unit hypersphere, except where
    testing raw unnormalized BoW explicitly).
    """
    rows: list[dict[str, Any]] = []
    assignments: dict[tuple[str, str], np.ndarray] = {}
    feature_matrices: dict[str, np.ndarray] = {}

    for spec in specs:
        if fitted_embeddings is not None and spec.name in fitted_embeddings:
            f_emb = fitted_embeddings[spec.name]
            if sample_indices is not None:
                Z_raw = f_emb.Z_train[sample_indices]
                emb_sec = f_emb.fit_seconds
            else:
                t0 = time.perf_counter()
                Z_raw = f_emb.transformer.transform(texts)
                emb_sec = time.perf_counter() - t0
        else:
            transformer = clone(spec.transformer)
            t0 = time.perf_counter()
            Z_raw = transformer.fit_transform(texts)
            emb_sec = time.perf_counter() - t0

        # Keep L2-normalized dense representation for unit-sphere spherical K-Means / Ward / Cosine.
        Z_unit = _l2_normalize_rows(Z_raw)
        feature_matrices[spec.name] = Z_unit

        eps_star, _, _ = find_optimal_eps(Z_unit, min_samples=dbscan_min_samples, metric="cosine")

        algos: list[tuple[str, BaseEstimator, np.ndarray]] = [
            (
                "K-Means (k=4)",
                KMeans(n_clusters=n_clusters, n_init=10, random_state=seed),
                Z_unit,
            ),
            (
                "Agglomerative (Ward, k=4)",
                AgglomerativeClustering(n_clusters=n_clusters, linkage="ward"),
                Z_unit,
            ),
            (
                f"DBSCAN (min={dbscan_min_samples})",
                DBSCAN(eps=eps_star, min_samples=dbscan_min_samples, metric="cosine", n_jobs=-1),
                Z_unit,
            ),
        ]

        for algo_name, clusterer, X_in in algos:
            t1 = time.perf_counter()
            pred_clusters = clusterer.fit_predict(X_in)
            fit_sec = time.perf_counter() - t1

            key_algo = algo_name.split(" (")[0]
            assignments[(spec.name, key_algo)] = pred_clusters
            metrics = evaluate_clustering(Z_unit, pred_clusters, y_true, sil_metric="cosine")
            rows.append(
                {
                    "embedding": spec.name,
                    "family": spec.family,
                    "algorithm": key_algo,
                    "eps": eps_star if key_algo == "DBSCAN" else np.nan,
                    "fit_s": fit_sec,
                    "embed_s": emb_sec,
                    **metrics,
                }
            )

        if verbose:
            sub = [r for r in rows if r["embedding"] == spec.name]
            best = max(sub, key=lambda r: r["NMI"])
            print(
                f"  {spec.name:<30} | best NMI: {best['algorithm']:<14} "
                f"NMI = {best['NMI']:.3f}, ARI = {best['ARI']:.3f}, Sil = {best['silhouette']:.3f}"
            )

    return pd.DataFrame(rows), assignments, feature_matrices


def compare_bow_similarity_effects(
    texts: pd.Series,
    y_true: pd.Series,
    n_clusters: int = 4,
    seed: int = 42,
    train_texts: pd.Series | None = None,
) -> pd.DataFrame:
    """Empirical check of why raw BoW struggles with Euclidean & Cosine vs TF-IDF & SVD (LSA).

    1. Raw BoW + Euclidean K-Means clusters by document length instead of incident cause.
    2. Raw BoW + Cosine Agglomerative / K-Means suffers from high-frequency generic aviation terms
       ('aircraft', 'flight', 'on', 'not') dominating dot products without IDF down-weighting.
    3. TF-IDF and TF-IDF + SVD (LSA) suppress common corpus words and denoise sparse dimensions.

    When `train_texts` is provided, fits vocabulary, IDF weights, and SVD axes on the full
    training corpus before transforming `texts`.
    """
    fit_corpus = train_texts if train_texts is not None else texts
    bow_vec = CountVectorizer(max_features=3000, ngram_range=(1, 2)).fit(fit_corpus)
    bbow_vec = CountVectorizer(binary=True, max_features=3000, ngram_range=(1, 2)).fit(fit_corpus)
    tfidf_vec = TfidfVectorizer(sublinear_tf=True, max_features=3000, ngram_range=(1, 2)).fit(fit_corpus)
    svd_vec = SafeTruncatedSVD(n_components=100, random_state=seed).fit(tfidf_vec.transform(fit_corpus))

    bow = bow_vec.transform(texts)
    bbow = bbow_vec.transform(texts)
    tfidf = tfidf_vec.transform(texts)
    lsa = Normalizer(copy=False).fit_transform(svd_vec.transform(tfidf))

    doc_lengths = np.asarray(bow.sum(axis=1)).ravel()
    configs = [
        ("BoW (raw counts, Euclidean)", _to_dense(bow), "euclidean"),
        ("BoW (L2-normalized / Cosine)", _l2_normalize_rows(bow), "cosine"),
        ("BBoW (L2-normalized / Cosine)", _l2_normalize_rows(bbow), "cosine"),
        ("TF-IDF (L2-normalized / Cosine)", _l2_normalize_rows(tfidf), "cosine"),
        ("TF-IDF + SVD 100D (LSA / Cosine)", lsa, "cosine"),
    ]

    rows = []
    for label, mat, metric in configs:
        km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit_predict(mat)
        # Measure how strongly clusters correlate with mere narrative length (ANOVA R^2 on doc length)
        grand_mean = doc_lengths.mean()
        ss_tot = float(((doc_lengths - grand_mean) ** 2).sum()) + 1e-12
        ss_btw = sum(
            int((km == c).sum()) * float((doc_lengths[km == c].mean() - grand_mean) ** 2)
            for c in set(km)
        )
        length_bias_r2 = ss_btw / ss_tot

        m = evaluate_clustering(mat, km, y_true, sil_metric=metric)
        rows.append(
            {
                "Representation & Geometry": label,
                "ARI": m["ARI"],
                "NMI": m["NMI"],
                "Silhouette": m["silhouette"],
                "Length bias (R²)": length_bias_r2,
            }
        )
    return pd.DataFrame(rows).set_index("Representation & Geometry")


def benchmark_agglomerative_scaling(
    Z_pool: np.ndarray,
    sizes: tuple[int, ...] = (500, 1000, 2000, 3500, 5000),
    n_clusters: int = 4,
    seed: int = 42,
) -> pd.DataFrame:
    """Measure runtime & pairwise distance matrix memory of Agglomerative vs K-Means."""
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        if n > len(Z_pool):
            continue
        idx = rng.choice(len(Z_pool), size=n, replace=False)
        sub = Z_pool[idx]

        t0 = time.perf_counter()
        KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(sub)
        km_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        AgglomerativeClustering(n_clusters=n_clusters, linkage="ward").fit(sub)
        agg_sec = time.perf_counter() - t1

        pairwise_mb = (n * (n - 1) / 2) * 8 / (1024 ** 2)
        rows.append(
            {
                "Samples (N)": n,
                "K-Means time (s)": km_sec,
                "Agglomerative time (s)": agg_sec,
                "Slowdown (×)": agg_sec / max(km_sec, 1e-6),
                "Pairwise matrix (MB)": pairwise_mb,
            }
        )
    return pd.DataFrame(rows)


def sweep_dbscan_eps(
    Z_unit: np.ndarray,
    y_true: pd.Series,
    eps_star: float,
    min_samples: int = 10,
    multipliers: tuple[float, ...] = (0.6, 0.8, 0.9, 1.0, 1.1, 1.25),
) -> pd.DataFrame:
    """Evaluate DBSCAN around the detected knee `eps*` to verify cluster count, noise, and NMI."""
    rows = []
    for mult in multipliers:
        eps_val = float(np.clip(eps_star * mult, 1e-4, 1.99))
        labels = DBSCAN(eps=eps_val, min_samples=min_samples, metric="cosine", n_jobs=-1).fit_predict(Z_unit)
        m = evaluate_clustering(Z_unit, labels, y_true, sil_metric="cosine")
        rows.append(
            {
                "eps multiplier": f"{mult:.2f}×" + (" (knee)" if abs(mult - 1.0) < 1e-6 else ""),
                "eps": round(eps_val, 4),
                "Clusters": m["n_clusters"],
                "Noise (%)": m["noise_share"] * 100.0,
                "Silhouette": m["silhouette"],
                "ARI": m["ARI"],
                "NMI": m["NMI"],
            }
        )
    return pd.DataFrame(rows).set_index("eps multiplier")


def top_cluster_terms(
    texts: pd.Series,
    cluster_labels: np.ndarray,
    n_terms: int = 10,
    max_features: int = 3000,
) -> pd.DataFrame:
    """Identify the most characteristic TF-IDF terms of each discovered cluster."""
    vec = TfidfVectorizer(sublinear_tf=True, max_features=max_features, ngram_range=(1, 2))
    X = vec.fit_transform(texts)
    vocab = vec.get_feature_names_out()
    overall_mean = np.asarray(X.mean(axis=0)).ravel()

    cols: dict[str, list[str]] = {}
    for c in sorted(set(cluster_labels)):
        if c == -1:
            continue
        mask = cluster_labels == c
        if mask.sum() == 0:
            continue
        cluster_mean = np.asarray(X[mask].mean(axis=0)).ravel()
        # Rank by positive lift over corpus average so generic words don't dominate every cluster.
        lift = cluster_mean - 0.5 * overall_mean
        top_idx = lift.argsort()[::-1][:n_terms]
        cols[f"Cluster {c} (n={mask.sum():,})"] = list(vocab[top_idx])
    return pd.DataFrame(cols, index=range(1, n_terms + 1))


# --- Visualizations (matching `classification.py` editorial theme) --------------


def plot_grid_heatmap(
    grid_df: pd.DataFrame,
    row_col: str = "embedding",
    col_col: str = "classifier",
    value_col: str = "macro_f1",
    row_order: list[str] | None = None,
    col_order: list[str] | None = None,
    fmt: str = "{:.3f}",
    title: str = "Macro F1 across embeddings and classifiers",
    subtitle: str | None = None,
):
    """Editorial heatmap for an `Embedding × Model` score matrix."""
    pivot = grid_df.pivot(index=row_col, columns=col_col, values=value_col)
    if row_order:
        pivot = pivot.reindex([r for r in row_order if r in pivot.index])
    if col_order:
        pivot = pivot.reindex(columns=[c for c in col_order if c in pivot.columns])

    vals = pivot.to_numpy(dtype=float)
    n_rows, n_cols = vals.shape
    vmin = float(np.nanmin(vals))
    vmax = float(np.nanmax(vals))
    span = max(vmax - vmin, 1e-6)

    fig, ax = plt.subplots(figsize=(1.45 * n_cols + 3.2, 0.52 * n_rows + 1.8))
    fig.patch.set_facecolor(SURFACE)
    _style(ax, grid_axis=None)

    normed = np.clip((vals - vmin) / span, 0.0, 1.0)
    ax.pcolormesh(normed, cmap=SEQUENTIAL, vmin=0, vmax=1, edgecolors=SURFACE, linewidth=2)
    ax.set_xlim(0, n_cols)
    ax.set_ylim(n_rows, 0)

    best_flat = int(np.nanargmax(vals)) if not np.all(np.isnan(vals)) else -1
    for i in range(n_rows):
        for j in range(n_cols):
            val = vals[i, j]
            if np.isnan(val):
                ax.text(j + 0.5, i + 0.5, "—", ha="center", va="center", fontsize=10, color=TEXT_MUTED)
                continue
            ink = _ink_on(SEQUENTIAL(normed[i, j]))
            weight = "bold" if (i * n_cols + j == best_flat) else "normal"
            ax.text(
                j + 0.5, i + 0.5, fmt.format(val), ha="center", va="center",
                fontsize=10, fontweight=weight, color=ink,
            )

    ax.set_xticks(np.arange(n_cols) + 0.5, list(pivot.columns))
    ax.set_yticks(np.arange(n_rows) + 0.5, list(pivot.index))
    ax.tick_params(labelcolor=TEXT_SECONDARY, labelsize=9.5)
    ax.xaxis.tick_top()

    ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", color=TEXT_PRIMARY, pad=28)
    if subtitle:
        ax.text(0, 1.09, subtitle, transform=ax.transAxes, fontsize=9, color=TEXT_SECONDARY, va="bottom")
    fig.tight_layout()
    return fig



def plot_family_scores(
    df: pd.DataFrame,
    label_col: str = "embedding",
    group_col: str | None = None,
    score_col: str = "macro_f1",
    xlabel: str = "Macro F1 on the test set",
    title: str = "Best Macro F1 by text representation",
):
    """Ranked horizontal dot chart of scores per representation."""
    ordered = df.sort_values(score_col, ascending=False).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8.8, 0.42 * len(ordered) + 2.05))
    fig.patch.set_facecolor(SURFACE)
    _style(ax, grid_axis="x")

    y = np.arange(len(ordered))
    scores = ordered[score_col].to_numpy(dtype=float)

    if group_col and group_col in ordered.columns:
        groups = list(dict.fromkeys(ordered[group_col]))
        color_map = {g: PALETTE[i % len(PALETTE)] for i, g in enumerate(groups)}
        colors = [color_map[g] for g in ordered[group_col]]
    else:
        groups = []
        colors = [PALETTE[1] if name == "TF-IDF" else PALETTE[0] for name in ordered[label_col]]

    ax.hlines(y, xmin=max(0.0, scores.min() - 0.03), xmax=scores, color=BASELINE, linewidth=1.5, zorder=1)
    ax.scatter(scores, y, s=85, color=colors, edgecolors=SURFACE, linewidths=2, zorder=3)
    ax.annotate(
        f"{scores[0]:.3f}", xy=(scores[0], 0), xytext=(8, 0),
        textcoords="offset points", va="center", fontsize=9, fontweight="bold", color=TEXT_PRIMARY,
    )

    ax.set_yticks(y, ordered[label_col])
    ax.set_ylim(len(ordered) - 0.5, -0.5)
    ax.tick_params(axis="y", labelcolor=TEXT_SECONDARY, labelsize=9.5)
    ax.set_xlim(max(0.0, scores.min() - 0.03), min(1.0, scores.max() + 0.05))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    ax.set_xlabel(xlabel, color=TEXT_MUTED, fontsize=9, labelpad=8)

    if groups:
        legend = [
            Line2D(
                [], [], marker="o", linestyle="", markersize=8.5,
                markerfacecolor=color_map[g], markeredgecolor=SURFACE, markeredgewidth=1.5, label=g,
            )
            for g in groups
        ]
        ncol = len(groups)
    else:
        legend = [
            Line2D([], [], marker="o", linestyle="", markersize=8.5, markerfacecolor=PALETTE[1],
                   markeredgecolor=SURFACE, markeredgewidth=1.5, label="TF-IDF (baseline)"),
            Line2D([], [], marker="o", linestyle="", markersize=8.5, markerfacecolor=PALETTE[0],
                   markeredgecolor=SURFACE, markeredgewidth=1.5, label="Compared representations"),
        ]
        ncol = 2

    fig.suptitle(title, x=0.01, y=0.97, ha="left", fontsize=12.5, fontweight="bold", color=TEXT_PRIMARY)
    fig.legend(
        handles=legend, loc="upper left", bbox_to_anchor=(0.005, 0.915),
        ncol=ncol, frameon=False, fontsize=9.5, labelcolor=TEXT_SECONDARY,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    return fig



def plot_svd_curve(
    X_sparse,
    X_test_sparse,
    y_train: pd.Series,
    y_test: pd.Series,
    components_grid: tuple[int, ...] = (25, 50, 100, 200, 300),
    seed: int = 42,
):
    """Plot cumulative explained variance and downstream Macro F1 across SVD dimensions."""
    max_k = min(max(components_grid), X_sparse.shape[1] - 1, X_sparse.shape[0] - 1)
    svd_full = SafeTruncatedSVD(n_components=max_k, random_state=seed).fit(X_sparse)
    Z_tr_full = svd_full.transform(X_sparse)
    Z_te_full = svd_full.transform(X_test_sparse)
    cum_var = np.cumsum(svd_full.explained_variance_ratio_)

    ks, lr_f1s, rf_f1s, var_shares = [], [], [], []
    labels = y_test.value_counts().index.tolist()
    for k in components_grid:
        if k > Z_tr_full.shape[1]:
            continue
        norm = Normalizer()
        Z_tr = norm.fit_transform(Z_tr_full[:, :k].copy())
        Z_te = norm.transform(Z_te_full[:, :k].copy())

        scaler = StandardScaler()
        lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        lr.fit(scaler.fit_transform(Z_tr), y_train)
        lr_ev = Evaluation(labels, y_test, pd.Series(lr.predict(scaler.transform(Z_te)), index=y_test.index))

        rf = RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, class_weight="balanced_subsample",
            n_jobs=-1, random_state=seed,
        )
        rf.fit(Z_tr, y_train)
        rf_ev = Evaluation(labels, y_test, pd.Series(rf.predict(Z_te), index=y_test.index))

        ks.append(k)
        lr_f1s.append(lr_ev.macro_f1)
        rf_f1s.append(rf_ev.macro_f1)
        var_shares.append(float(cum_var[k - 1]))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    fig.patch.set_facecolor(SURFACE)

    _style(axes[0], grid_axis="y")
    axes[0].plot(np.arange(1, len(cum_var) + 1), cum_var, color=PALETTE[0], linewidth=2.2)
    axes[0].scatter(ks, var_shares, color=PALETTE[0], s=45, zorder=3)
    axes[0].set_title("Cumulative explained variance (TF-IDF + SVD)", loc="left", fontsize=11, color=TEXT_PRIMARY)
    axes[0].set_xlabel("SVD components (k)", color=TEXT_MUTED, fontsize=9)
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))

    _style(axes[1], grid_axis="y")
    axes[1].plot(ks, lr_f1s, marker="o", color=PALETTE[0], linewidth=2, label="Logistic Regression")
    axes[1].plot(ks, rf_f1s, marker="o", color=PALETTE[1], linewidth=2, label="Random Forest")
    axes[1].set_title("Downstream Macro F1 vs SVD components", loc="left", fontsize=11, color=TEXT_PRIMARY)
    axes[1].set_xlabel("SVD components (k)", color=TEXT_MUTED, fontsize=9)
    axes[1].legend(frameon=False, fontsize=9, labelcolor=TEXT_SECONDARY)

    fig.tight_layout()
    return fig, pd.DataFrame(
        {"SVD dims": ks, "Explained variance": var_shares, "Macro F1 (LogReg)": lr_f1s, "Macro F1 (RF)": rf_f1s}
    )


def plot_k_distance_eps(
    k_dist: np.ndarray,
    eps_star: float,
    knee_idx: int,
    min_samples: int = 10,
    title: str = "DBSCAN k-distance curve and optimal eps selection",
):
    """Plot sorted distance to the k-th nearest neighbor and mark the detected knee `eps*`."""
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    fig.patch.set_facecolor(SURFACE)
    _style(ax, grid_axis="y")

    xs = np.arange(len(k_dist))
    ax.plot(xs, k_dist, color=PALETTE[0], linewidth=2, label=f"{min_samples}-NN cosine distance")
    ax.axhline(eps_star, color=PALETTE[1], linestyle="--", linewidth=1.5, label=f"Optimal eps* = {eps_star:.3f}")
    ax.scatter([knee_idx], [eps_star], color=PALETTE[1], s=70, zorder=4)
    ax.annotate(
        f"knee: eps* = {eps_star:.3f}",
        xy=(knee_idx, eps_star),
        xytext=(-110, 18),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color=PALETTE[1],
        arrowprops={"arrowstyle": "->", "color": PALETTE[1], "lw": 1.2},
    )

    ax.set_xlabel("Reports sorted by k-NN distance", color=TEXT_MUTED, fontsize=9)
    ax.set_ylabel(f"Cosine distance to {min_samples}-th neighbor", color=TEXT_MUTED, fontsize=9)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=TEXT_PRIMARY, pad=12)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=TEXT_SECONDARY, loc="upper left")
    fig.tight_layout()
    return fig



def plot_clusters_2d(
    Z_dense: np.ndarray,
    y_true: pd.Series,
    cluster_labels: np.ndarray,
    classes: list[str],
    title: str = "2D PCA projection: true ASRS classes vs discovered clusters",
    seed: int = 42,
):
    """Side-by-side centered 2D PCA projection comparing true `Primary Problem` labels with clusters."""
    pca = PCA(n_components=2, random_state=seed)
    proj = pca.fit_transform(_to_dense(Z_dense))
    v1, v2 = float(pca.explained_variance_ratio_[0]), float(pca.explained_variance_ratio_[1])
    xlab = f"PC 1 ({v1:.1%} var.)"
    ylab = f"PC 2 ({v2:.1%} var.)"

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)

    # Panel 1: Ground-truth ASRS classes
    _style(axes[0], grid_axis=None)
    for i, cls in enumerate(classes):
        mask = (y_true == cls).to_numpy()
        axes[0].scatter(
            proj[mask, 0], proj[mask, 1], s=12, alpha=0.55,
            color=PALETTE[i % len(PALETTE)], label=f"{cls} ({mask.sum():,})",
        )
    axes[0].set_title("Ground-truth ASRS Primary Problem", loc="left", fontsize=11, color=TEXT_PRIMARY)
    axes[0].set_xlabel(xlab, color=TEXT_MUTED, fontsize=9)
    axes[0].set_ylabel(ylab, color=TEXT_MUTED, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8.5, markerscale=1.8, labelcolor=TEXT_SECONDARY)

    # Panel 2: Unsupervised clusters
    _style(axes[1], grid_axis=None)
    unique_c = sorted(set(cluster_labels))
    for c in unique_c:
        mask = cluster_labels == c
        color = "#bdbcb3" if c == -1 else PALETTE[int(c) % len(PALETTE)]
        lbl = f"Noise ({mask.sum():,})" if c == -1 else f"Cluster {c} ({mask.sum():,})"
        axes[1].scatter(proj[mask, 0], proj[mask, 1], s=12, alpha=0.55, color=color, label=lbl)
    axes[1].set_title("Discovered unsupervised clusters", loc="left", fontsize=11, color=TEXT_PRIMARY)
    axes[1].set_xlabel(xlab, color=TEXT_MUTED, fontsize=9)
    axes[1].legend(frameon=False, fontsize=8.5, markerscale=1.8, labelcolor=TEXT_SECONDARY)

    fig.suptitle(title, x=0.01, y=1.01, ha="left", fontsize=12.5, fontweight="bold", color=TEXT_PRIMARY)
    fig.tight_layout()
    return fig



def plot_cluster_contingency(
    y_true: pd.Series,
    cluster_labels: np.ndarray,
    classes: list[str],
    title: str = "Cluster composition by true ASRS Primary Problem",
):
    """Row-normalized contingency heatmap showing how each true class maps across clusters."""
    ct = pd.crosstab(
        pd.Series(y_true.values, name="True class"),
        pd.Series(cluster_labels, name="Cluster"),
    ).reindex(classes, fill_value=0)
    col_names = ["Noise" if c == -1 else f"Cluster {c}" for c in ct.columns]
    counts = ct.to_numpy()
    totals = counts.sum(axis=1, keepdims=True)
    shares = np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals > 0)

    n_rows, n_cols = shares.shape
    fig, ax = plt.subplots(figsize=(1.35 * n_cols + 2.6, 0.9 * n_rows + 1.6))
    fig.patch.set_facecolor(SURFACE)
    _style(ax, grid_axis=None)

    ax.pcolormesh(shares, cmap=SEQUENTIAL, vmin=0, vmax=1, edgecolors=SURFACE, linewidth=2)
    ax.set_xlim(0, n_cols)
    ax.set_ylim(n_rows, 0)

    for i in range(n_rows):
        for j in range(n_cols):
            ink = _ink_on(SEQUENTIAL(shares[i, j]))
            ax.text(j + 0.5, i + 0.42, f"{shares[i, j]:.0%}", ha="center", va="center", fontsize=10.5, color=ink)
            ax.text(j + 0.5, i + 0.72, f"{counts[i, j]:,}", ha="center", va="center", fontsize=8, color=ink)

    ax.set_xticks(np.arange(n_cols) + 0.5, col_names)
    ax.set_yticks(np.arange(n_rows) + 0.5, classes)
    ax.tick_params(labelcolor=TEXT_SECONDARY, labelsize=9.5)
    ax.set_xlabel("Assigned cluster", color=TEXT_MUTED, fontsize=9, labelpad=8)
    ax.set_ylabel("True Primary Problem", color=TEXT_MUTED, fontsize=9, labelpad=8)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=TEXT_PRIMARY, pad=22)
    ax.text(
        0, 1.02, "Share of each true class landing in each cluster (rows sum to 100%)",
        transform=ax.transAxes, fontsize=8.8, color=TEXT_SECONDARY, va="bottom",
    )
    fig.tight_layout()
    return fig



def plot_macro_roc_curves(
    score_bundles: dict[str, np.ndarray],
    y_true: pd.Series,
    labels: list[str],
    title: str = "Macro-average One-vs-Rest ROC curves across model paradigms",
):
    """Plot Macro-average OvR ROC curves with Macro AUROC values in the legend."""
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    fig.patch.set_facecolor(SURFACE)
    _style(ax, grid_axis="y")
    ax.grid(axis="x", color=GRID, linewidth=0.8)

    ax.plot([0, 1], [0, 1], linestyle=":", linewidth=1.3, color=TEXT_MUTED, label="Random chance (AUROC = 0.500)")

    for i, (model_name, y_scores) in enumerate(score_bundles.items()):
        macro_auroc, _, _, (mean_fpr, mean_tpr) = compute_ovr_roc_metrics(y_true, y_scores, labels)
        style = "--" if "Vanilla RNN" in model_name else "-"
        ax.plot(
            mean_fpr,
            mean_tpr,
            linestyle=style,
            linewidth=2.2,
            color=PALETTE[i % len(PALETTE)],
            label=f"{model_name} (AUROC = {macro_auroc:.3f})",
        )

    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.set_xlabel("False Positive Rate (1 − Specificity)", color=TEXT_MUTED, fontsize=9.5, labelpad=8)
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)", color=TEXT_MUTED, fontsize=9.5, labelpad=8)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=TEXT_PRIMARY, pad=14)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_SECONDARY, loc="lower right")
    fig.tight_layout()
    return fig


def plot_per_class_roc_curves(
    score_bundles: dict[str, np.ndarray],
    y_true: pd.Series,
    labels: list[str],
    title: str = "Per-class One-vs-Rest ROC curves and AUROC by ASRS Primary Problem",
):
    """Plot a 2×2 grid of One-vs-Rest ROC curves (one panel per Primary Problem class)."""
    n_cls = len(labels)
    ncols = 2
    nrows = (n_cls + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(11.4, 4.3 * nrows), sharex=True, sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()
    fig.patch.set_facecolor(SURFACE)

    precomputed = {
        name: compute_ovr_roc_metrics(y_true, scores, labels)
        for name, scores in score_bundles.items()
    }

    for k, cls in enumerate(labels):
        ax = axes_flat[k]
        _style(ax, grid_axis="y")
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.plot([0, 1], [0, 1], linestyle=":", linewidth=1.1, color=TEXT_MUTED)

        pos_count = int((y_true == cls).sum())
        for i, (model_name, (_, per_cls_auc, curves, _)) in enumerate(precomputed.items()):
            fpr, tpr = curves[cls]
            auc_k = per_cls_auc[cls]
            style = "--" if "Vanilla RNN" in model_name else "-"
            ax.plot(
                fpr,
                tpr,
                linestyle=style,
                linewidth=2.0,
                color=PALETTE[i % len(PALETTE)],
                label=f"{model_name} ({auc_k:.3f})",
            )

        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.02)
        ax.set_title(f"{cls} (n = {pos_count:,} in test)", loc="left", fontsize=11, fontweight="bold", color=TEXT_PRIMARY)
        if k >= (nrows - 1) * ncols:
            ax.set_xlabel("False Positive Rate", color=TEXT_MUTED, fontsize=9)
        if k % ncols == 0:
            ax.set_ylabel("True Positive Rate (Recall)", color=TEXT_MUTED, fontsize=9)
        ax.legend(frameon=False, fontsize=8.3, labelcolor=TEXT_SECONDARY, loc="lower right")

    for extra_ax in axes_flat[n_cls:]:
        extra_ax.set_visible(False)

    fig.suptitle(title, x=0.01, y=1.01, ha="left", fontsize=12.5, fontweight="bold", color=TEXT_PRIMARY)
    fig.tight_layout()
    return fig


# --- Post-hoc Probability Calibration & Decision-Threshold Tuning ---------------


def tune_multiclass_thresholds(
    val_probs: np.ndarray,
    y_val: pd.Series,
    labels: list[str],
    n_starts: int = 16,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Optimize positive per-class probability multipliers `w` maximizing validation Macro F1.

    Given calibrated probabilities `P(y = c | x)` on an out-of-sample validation split, predicts
    `argmax_c (w_c * P(y = c | x))`. With `K = 4` classes, `w` has only `K - 1 = 3` scale-free
    degrees of freedom, preventing validation overfitting while directly correcting decision
    boundaries under severe class imbalance or ensemble probability compression (e.g. Random Forest).
    """
    label_to_id = {c: i for i, c in enumerate(labels)}
    y_ids = y_val.map(label_to_id).to_numpy(dtype=np.int64)
    probs = np.asarray(val_probs, dtype=np.float64)
    n_samples = len(y_ids)
    k_cls = len(labels)
    cls_ids = np.arange(k_cls)
    y_onehot = y_ids[:, None] == cls_ids[None, :]  # (N, K)
    true_totals = y_onehot.sum(axis=0).astype(np.float64)

    def _macro_f1_single(weights: np.ndarray) -> float:
        preds = (probs * weights[None, :]).argmax(axis=1)
        f1_total = 0.0
        for k in range(k_cls):
            pk = preds == k
            tp = float((pk & y_onehot[:, k]).sum())
            denom = float(pk.sum()) + true_totals[k]
            if denom > 0:
                f1_total += (2.0 * tp) / denom
        return f1_total / k_cls

    def _eval_candidates_for_class(w: np.ndarray, c: int, cands: np.ndarray) -> np.ndarray:
        scaled = probs * w[None, :]
        other_cols = [j for j in range(k_cls) if j != c]
        other_vals = scaled[:, other_cols]
        best_other_idx = other_vals.argmax(axis=1)
        best_other_cls = np.asarray(other_cols, dtype=np.int64)[best_other_idx]
        best_other_score = other_vals[np.arange(n_samples), best_other_idx]

        c_scores = probs[:, c : c + 1] * cands[None, :]
        c_wins = np.where(
            c < best_other_cls[:, None],
            c_scores >= best_other_score[:, None],
            c_scores > best_other_score[:, None],
        )
        preds = np.where(c_wins, c, best_other_cls[:, None])

        f1_sum = np.zeros(len(cands), dtype=np.float64)
        for k in range(k_cls):
            pred_k = preds == k
            tp = (pred_k & y_onehot[:, k : k + 1]).sum(axis=0).astype(np.float64)
            denom = pred_k.sum(axis=0).astype(np.float64) + true_totals[k]
            f1_sum += np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
        return f1_sum / k_cls

    # Candidate initializations: uniform argmax, inverse-prior, sqrt-inverse-prior, + random starts.
    counts = np.bincount(y_ids, minlength=k_cls).astype(np.float64).clip(min=1.0)
    priors = counts / counts.sum()
    rng = np.random.default_rng(seed)

    starts = [
        np.ones(k_cls, dtype=np.float64),
        (1.0 / priors) ** 0.5,
        (1.0 / priors),
        priors ** 0.5,
    ]
    for _ in range(max(0, n_starts - len(starts))):
        starts.append(np.exp(rng.normal(0.0, 0.55, size=k_cls)))

    coarse_grid = np.geomspace(0.15, 6.5, 65)
    fine_grid = np.geomspace(0.80, 1.25, 45)

    best_w = np.ones(k_cls, dtype=np.float64)
    best_score = _macro_f1_single(best_w)

    for w0 in starts:
        w = w0 / np.mean(w0)
        cur_score = _macro_f1_single(w)
        for _ in range(3):
            improved = False
            for c in range(k_cls):
                cand_scores = _eval_candidates_for_class(w, c, coarse_grid)
                best_idx = int(np.argmax(cand_scores))
                if cand_scores[best_idx] > cur_score + 1e-6:
                    w[c] = float(coarse_grid[best_idx])
                    cur_score = float(cand_scores[best_idx])
                    improved = True
            w = w / np.mean(w)
            if not improved:
                break

        for _ in range(2):
            for c in range(k_cls):
                local_candidates = w[c] * fine_grid
                cand_scores = _eval_candidates_for_class(w, c, local_candidates)
                best_idx = int(np.argmax(cand_scores))
                if cand_scores[best_idx] > cur_score + 1e-6:
                    w[c] = float(local_candidates[best_idx])
                    cur_score = float(cand_scores[best_idx])
            w = w / np.mean(w)

        if cur_score > best_score + 1e-6:
            best_score = cur_score
            best_w = w.copy()

    best_w = best_w / max(best_w[0], 1e-8)
    return best_w, best_score


def calibrate_and_tune_oof(
    oof_scores: np.ndarray,
    y_train: pd.Series,
    test_scores: np.ndarray,
    labels: list[str],
    is_proba: bool,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calibrate out-of-fold scores into probabilities (Platt scaling for margins) and tune thresholds.

    Strictly fits both any margin-to-probability logistic calibrator and the threshold multipliers
    on out-of-sample `train` folds (`oof_scores`, `y_train`), then applies them once to `test_scores`.
    """
    if is_proba:
        val_probs = np.asarray(oof_scores, dtype=np.float64)
        te_probs = np.asarray(test_scores, dtype=np.float64)
    else:
        # Multiclass Platt / softmax calibration mapping K-dim SVM decision margins -> [0, 1]^K.
        cal = LogisticRegression(max_iter=1000, random_state=seed)
        cal.fit(oof_scores, y_train)
        val_probs = extract_class_scores(cal, oof_scores, labels)
        te_probs = extract_class_scores(cal, test_scores, labels)

    weights, _ = tune_multiclass_thresholds(val_probs, y_train, labels, seed=seed)
    return weights, val_probs, te_probs


def run_threshold_tuning_benchmark(
    vector_pairs: list[tuple[str, str]],
    embeddings: dict[str, FittedEmbedding],
    classifiers: list[ClassifierSpec],
    default_evals: dict[tuple[str, str], Evaluation],
    default_test_scores: dict[tuple[str, str], np.ndarray],
    y_train: pd.Series,
    y_test: pd.Series,
    labels: list[str],
    sequence_runs: dict[str, Any] | None = None,
    cv_folds: int = 3,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict[str, Evaluation]]:
    """Benchmark Default `argmax` vs Zero-Leakage Validation-Tuned Thresholds / Calibration on `test`.

    - For vector models: computes `cv_folds`-fold StratifiedKFold out-of-fold validation predictions
      strictly inside `train` (`Z_train`, `y_train`), fits Platt calibration (for SVM margins) +
      class multipliers `w`, and evaluates once on held-out `test`.
    - For PyTorch sequence models: uses the held-out internal `train` validation split (`val_probs`,
      `y_val`) recorded at the best early-stopping checkpoint (zero retraining, zero test leakage).
    """
    clf_lookup = {c.name: c for c in classifiers}
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    # Pre-scale embeddings once (matching `run_classification_grid` strictly on `Z_train`).
    scaled_train_cache: dict[str, Any] = {}
    for emb_name, _ in vector_pairs:
        if emb_name in scaled_train_cache:
            continue
        emb = embeddings[emb_name]
        if not emb.is_sparse:
            scaled_train_cache[emb_name] = StandardScaler().fit_transform(emb.Z_train)
        else:
            scaled_train_cache[emb_name] = Normalizer(norm="l2").fit_transform(emb.Z_train)

    rows: list[dict[str, Any]] = []
    tuned_evals: dict[str, Evaluation] = {}

    def _record_entry(
        display_name: str,
        paradigm: str,
        ev_def: Evaluation,
        te_probs: np.ndarray,
        weights: np.ndarray,
        tune_sec: float,
    ) -> None:
        pred_ids = (te_probs * weights[None, :]).argmax(axis=1)
        tuned_preds = pd.Series([labels[int(i)] for i in pred_ids], index=y_test.index, name="predicted")
        ev_tuned = Evaluation(labels=labels, y_true=y_test, y_pred=tuned_preds)
        tuned_evals[display_name] = ev_tuned

        pc_def = ev_def.per_class()
        pc_tun = ev_tuned.per_class()
        w_str = ", ".join(f"{c.split()[0]}:{w:.2f}" for c, w in zip(labels, weights))

        row: dict[str, Any] = {
            "Model": display_name,
            "Paradigm": paradigm,
            "Macro F1 (default)": ev_def.macro_f1,
            "Macro F1 (tuned)": ev_tuned.macro_f1,
            "Δ Macro F1": ev_tuned.macro_f1 - ev_def.macro_f1,
            "Accuracy (default)": ev_def.accuracy,
            "Accuracy (tuned)": ev_tuned.accuracy,
            "Δ Accuracy": ev_tuned.accuracy - ev_def.accuracy,
            "Multipliers (w)": w_str,
            "tune_s": tune_sec,
        }
        for cls_name in labels:
            row[f"F1 {cls_name} (default)"] = float(pc_def.loc[cls_name, "f1"])
            row[f"F1 {cls_name} (tuned)"] = float(pc_tun.loc[cls_name, "f1"])
        rows.append(row)
        if verbose:
            print(
                f"  {display_name:<42} | F1: {ev_def.macro_f1:.3f} -> {ev_tuned.macro_f1:.3f} "
                f"({ev_tuned.macro_f1 - ev_def.macro_f1:+.3f}) | "
                f"Proc F1: {pc_def.loc['Procedure', 'f1']:.3f} -> {pc_tun.loc['Procedure', 'f1']:.3f}"
            )

    for emb_name, clf_name in vector_pairs:
        t0 = time.perf_counter()
        emb = embeddings[emb_name]
        clf_spec = clf_lookup[clf_name]
        X_full = scaled_train_cache[emb_name] if clf_spec.scale_dense else emb.Z_train
        is_proba = hasattr(clf_spec.estimator, "predict_proba")

        oof_scores = np.zeros((len(y_train), len(labels)), dtype=np.float64)
        for tr_idx, va_idx in skf.split(np.zeros(len(y_train)), y_train):
            fold_clf = clone(clf_spec.estimator)
            X_f_tr, y_f_tr = X_full[tr_idx], y_train.iloc[tr_idx]
            X_f_va = X_full[va_idx]
            if clf_spec.uses_sample_weight:
                sw = compute_sample_weight("balanced", y_f_tr)
                fold_clf.fit(X_f_tr, y_f_tr, sample_weight=sw)
            else:
                fold_clf.fit(X_f_tr, y_f_tr)
            oof_scores[va_idx] = extract_class_scores(fold_clf, X_f_va, labels)

        weights, _, te_probs = calibrate_and_tune_oof(
            oof_scores,
            y_train,
            default_test_scores[(emb_name, clf_name)],
            labels=labels,
            is_proba=is_proba,
            seed=seed,
        )
        tune_sec = time.perf_counter() - t0
        _record_entry(
            display_name=f"{emb_name} + {clf_name}",
            paradigm=emb.spec.family,
            ev_def=default_evals[(emb_name, clf_name)],
            te_probs=te_probs,
            weights=weights,
            tune_sec=tune_sec,
        )

    if sequence_runs:
        for seq_label, seq_res in sequence_runs.items():
            t0 = time.perf_counter()
            val_probs = seq_res.extra.get("val_probs")
            y_val = seq_res.extra.get("y_val")
            if val_probs is None or y_val is None:
                continue
            weights, _ = tune_multiclass_thresholds(val_probs, y_val, labels, seed=seed)
            tune_sec = time.perf_counter() - t0
            _record_entry(
                display_name=seq_label,
                paradigm="Deep Sequence",
                ev_def=seq_res.evaluation,
                te_probs=seq_res.y_scores,
                weights=weights,
                tune_sec=tune_sec,
            )

    return pd.DataFrame(rows), tuned_evals


def plot_threshold_tuning_comparison(
    tuning_df: pd.DataFrame,
    title: str = "Effect of validation-tuned decision thresholds & calibration on test F1",
):
    """Two-panel dumbbell chart comparing Default `argmax` vs Tuned Thresholds (Macro F1 & Procedure F1)."""
    df = tuning_df.copy().reset_index(drop=True)
    n = len(df)
    y = np.arange(n)

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 0.48 * n + 2.15), sharey=True)
    fig.patch.set_facecolor(SURFACE)

    panels = [
        ("Macro F1 (default)", "Macro F1 (tuned)", "Overall Test Macro F1"),
        ("F1 Procedure (default)", "F1 Procedure (tuned)", "Minority Class: Procedure Test F1"),
    ]

    for ax, (col_def, col_tun, panel_title) in zip(axes, panels):
        _style(ax, grid_axis="x")
        v_def = df[col_def].to_numpy(dtype=float)
        v_tun = df[col_tun].to_numpy(dtype=float)

        for k in y:
            ax.plot(
                [v_def[k], v_tun[k]], [k, k],
                color=BASELINE, linewidth=2.2, solid_capstyle="round", zorder=1,
            )
        ax.scatter(
            v_def, y, s=72, color=PALETTE[0], edgecolors=SURFACE, linewidths=1.8,
            zorder=3, label="Default threshold (argmax)",
        )
        ax.scatter(
            v_tun, y, s=78, color=PALETTE[2], edgecolors=SURFACE, linewidths=1.8,
            zorder=4, label="Validation-tuned thresholds",
        )

        span = max(float(max(v_def.max(), v_tun.max()) - min(v_def.min(), v_tun.min())), 0.1)
        lo = max(0.0, float(min(v_def.min(), v_tun.min())) - 0.04)
        hi = min(1.0, float(max(v_def.max(), v_tun.max())) + 0.12 * span + 0.05)
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
        ax.set_title(panel_title, loc="left", fontsize=11, fontweight="bold", color=TEXT_PRIMARY, pad=10)

        for k in y:
            delta = v_tun[k] - v_def[k]
            x_anchor = max(v_def[k], v_tun[k])
            ax.annotate(
                f"{v_tun[k]:.3f} ({delta:+.3f})",
                xy=(x_anchor, k),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.3,
                color=TEXT_PRIMARY if delta >= 0.005 else TEXT_SECONDARY,
                fontweight="bold" if delta >= 0.02 else "normal",
            )

    axes[0].set_yticks(y, df["Model"])
    axes[0].set_ylim(n - 0.5, -0.5)
    axes[0].tick_params(axis="y", labelcolor=TEXT_SECONDARY, labelsize=9.5)

    legend_handles = [
        Line2D([], [], marker="o", linestyle="", markersize=8.5, markerfacecolor=PALETTE[0],
               markeredgecolor=SURFACE, markeredgewidth=1.5, label="Default decision rule (argmax)"),
        Line2D([], [], marker="o", linestyle="", markersize=8.5, markerfacecolor=PALETTE[2],
               markeredgecolor=SURFACE, markeredgewidth=1.5, label="Calibrated + validation-tuned thresholds"),
    ]
    fig.suptitle(title, x=0.01, y=0.98, ha="left", fontsize=12.5, fontweight="bold", color=TEXT_PRIMARY)
    fig.legend(
        handles=legend_handles, loc="upper left", bbox_to_anchor=(0.005, 0.91),
        ncol=2, frameon=False, fontsize=9.5, labelcolor=TEXT_SECONDARY,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    return fig
