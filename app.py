"""ASRS text-classification explorer.  Run with:  streamlit run app.py

Pick a target column and classes from `merged.csv`, choose text representations (TF-IDF, SVD,
Word2Vec, Doc2Vec, pretrained transformers) and classifiers (classical + PyTorch sequence models),
then compare them with the same metrics and figures as `notebooks/final-experiments.ipynb`.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import app_core as core
from classification import plot_confusion_matrix, plot_model_comparison
from experiments import (
    PALETTE,
    plot_family_scores,
    plot_grid_heatmap,
    plot_macro_roc_curves,
    plot_per_class_roc_curves,
)

st.set_page_config(page_title="ASRS NLP Explorer", page_icon="✈️", layout="wide")


@st.cache_data(show_spinner="Loading merged.csv (first run builds a parquet cache)...")
def get_slim() -> pd.DataFrame:
    return core.load_slim()


slim = get_slim()
VECTOR_EMBEDDINGS = [
    "BBoW", "BoW", "TF-IDF", "BoW + SVD (100D)", "TF-IDF + SVD (100D)",
    "Word2Vec (CBOW)", "Word2Vec (Skip-gram)", "Word2Vec (Skip-gram + TF-IDF)",
    "Doc2Vec (PV-DBOW)", "Doc2Vec (PV-DM)", *core.TRANSFORMER_MODELS,
]
CLASSIFIERS = ["Logistic Regression", "Linear SVM", "RBF SVM", "Random Forest", "MLP"]
SEQ_ARCHS = {"Vanilla RNN": "rnn", "LSTM": "lstm", "BiLSTM": "bilstm", "TextCNN (1D-CNN)": "textcnn"}
SEQ_SOURCES = ["Scratch Embedding (100D)", "Word2Vec (CBOW)", "Word2Vec (Skip-gram)"]

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("✈️ ASRS NLP Explorer")
    st.caption(f"{len(slim):,} reports in merged.csv · {int(slim.year.min())}–{int(slim.year.max())}")

    st.subheader("1 · Task")
    target = st.selectbox("Column to classify", core.TARGET_COLUMNS)
    counts = slim[target].value_counts()
    default = [c for c in core.NOTEBOOK_CLASSES if c in counts.index] if target == "Primary Problem" else list(counts.index[:4])
    classes = st.multiselect(
        "Classes", list(counts.index[:40]), default=default, key=f"classes-{target}",
        format_func=lambda c: f"{c}  ({counts[c]:,})",
        help="Top 40 values of the column; cells with several `;` separated values use the first one.",
    )
    text_source = st.radio("Text", list(core.TEXT_SOURCES), horizontal=True)
    y_min, y_max = int(slim.year.min()), int(slim.year.max())
    years = st.slider("Report years", y_min, y_max, (2015, y_max))
    n_docs = st.slider("Max reports (sampled)", 1_000, 30_000, 6_000, 500)
    c1, c2 = st.columns(2)
    test_share = c1.slider("Test share", 0.1, 0.4, 0.2, 0.05)
    train_cap = c2.number_input("Train cap", 500, 30_000, 4_000, 500, help="Balanced training sample size.")

    st.subheader("2 · Representations")
    embs = st.multiselect(
        "Text → vector", VECTOR_EMBEDDINGS,
        default=["TF-IDF", "TF-IDF + SVD (100D)", "Word2Vec (Skip-gram)", "Transformer: MiniLM-L6 (fast)"],
        help="Transformers use the cleaned raw text (downloaded from Hugging Face on first use); all others use lemmas.",
    )
    st.subheader("3 · Classifiers")
    clfs = st.multiselect("Vector classifiers", CLASSIFIERS, default=["Logistic Regression", "Linear SVM"])

    seq_on = False
    if core.torch_available():
        with st.expander("Deep sequence models (PyTorch, slower)"):
            seq_on = st.checkbox("Also train sequence models")
            seq_archs = st.multiselect("Architectures", list(SEQ_ARCHS), default=["LSTM", "TextCNN (1D-CNN)"])
            seq_srcs = st.multiselect("Token embeddings", SEQ_SOURCES, default=["Word2Vec (Skip-gram)"])
            seq_epochs = st.slider("Max epochs", 2, 20, 8)
            seq_len = st.slider("Max tokens", 60, 300, 180, 20)
    with st.expander("Advanced"):
        vec_size = st.select_slider("Vector size", [50, 100, 200, 300], 100)
        emb_epochs = st.slider("Word2Vec / Doc2Vec epochs", 5, 40, 20)
        seed = st.number_input("Seed", 0, 9999, 42)

    run = st.button("▶ Run experiment", type="primary", width="stretch", disabled=len(classes) < 2)
    if st.session_state.get("exp") is not None and st.button("Clear results", width="stretch"):
        st.session_state.exp = None
        st.rerun()

# ---------------------------------------------------------------- run
config = (target, tuple(sorted(classes)), text_source, years, n_docs, test_share, train_cap, vec_size, emb_epochs, seed)
if run:
    with st.status("Running...", expanded=True) as status:
        if st.session_state.get("config") != config or st.session_state.get("exp") is None:
            bar = st.progress(0.0, "Preparing corpus")
            data = core.prepare_corpus(
                slim, target, classes, text_source, years, n_docs, int(seed),
                log=st.write, progress=lambda p: bar.progress(p, "Lemmatizing"),
            )
            bar.empty()
            st.session_state.exp = core.Experiment(
                data, classes, test_share, int(train_cap), vec_size, emb_epochs, int(seed)
            )
            st.session_state.config = config
            st.session_state.corpus = data
        exp: core.Experiment = st.session_state.exp
        exp.run_vector_models(embs, clfs, log=st.write)
        if seq_on and seq_archs and seq_srcs:
            exp.run_sequence_models(seq_srcs, [SEQ_ARCHS[a] for a in seq_archs], seq_len, seq_epochs, log=st.write)
        status.update(label=f"Done · {len(exp.runs)} model runs", state="complete", expanded=False)

exp: core.Experiment | None = st.session_state.get("exp")
if exp is None:
    st.info("Choose a task, representations and classifiers in the sidebar, then press **Run experiment**.")
    st.stop()
if st.session_state.get("config") != config:
    st.warning("Sidebar settings changed since the last run — results below still show the previous corpus. "
               "Press **Run experiment** to rebuild.")

results = exp.results()
labels = exp.classes
y_test = exp.test[core.LABEL]
tab_data, tab_res, tab_cmp, tab_emb = st.tabs(["Data", "Results", "Compare models", "Embedding space"])

# ---------------------------------------------------------------- data tab
with tab_data:
    corpus = st.session_state.corpus
    split = pd.DataFrame({
        "corpus": corpus[core.LABEL].value_counts(),
        "train (balanced)": exp.train[core.LABEL].value_counts(),
        "test": y_test.value_counts(),
    }).reindex(labels).fillna(0).astype(int)
    left, right = st.columns([1, 1])
    left.subheader("Class distribution")
    left.dataframe(split, width="stretch")
    left.bar_chart(split[["train (balanced)", "test"]], color=PALETTE[:2])
    right.subheader("Report length")
    lengths = pd.DataFrame({"words (raw)": corpus["narrative"].str.split().str.len(),
                            "lemmas": corpus["lemmas"].str.split().str.len()})
    right.dataframe(lengths.describe(percentiles=[.25, .5, .75, .95]).round(1), width="stretch")
    right.bar_chart(np.histogram(lengths["words (raw)"].clip(upper=1000), bins=25)[0], color=PALETTE[0])
    st.subheader("Sample reports")
    show = corpus.sample(min(5, len(corpus)), random_state=int(seed))
    for acn, r in show.iterrows():
        with st.expander(f"ACN {acn} · {r[core.LABEL]}"):
            st.write(r["narrative"])
            st.caption("Lemmas: " + r["lemmas"][:400])

# ---------------------------------------------------------------- results tab
with tab_res:
    if results.empty:
        st.info("No runs yet.")
    else:
        metric = st.selectbox("Metric", ["macro_f1", "macro_auroc", "accuracy", "macro_precision", "macro_recall"])
        best = results.iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Best macro F1", f"{best['macro_f1']:.3f}", f"{best['embedding']} + {best['classifier']}", delta_color="off")
        m2.metric("Runs", len(results))
        m3.metric("Test reports", f"{len(exp.test):,}")

        cols = ["embedding", "classifier", "family", "macro_f1", "f1_ci_low", "f1_ci_high", "macro_auroc",
                "accuracy", "macro_precision", "macro_recall", *[f"F1 ({c})" for c in labels], "clf_fit_s"]
        table = results[[c for c in cols if c in results.columns]].rename(columns={"clf_fit_s": "fit_s"})
        st.dataframe(table.style.format({c: "{:.3f}" for c in table.columns if table[c].dtype == float}).background_gradient(
            subset=[metric], cmap="Blues"), width="stretch", hide_index=True)
        st.download_button("Download CSV", table.to_csv(index=False), "asrs_app_results.csv", "text/csv")

        fig = plot_grid_heatmap(
            results, value_col=metric, title=f"{metric} by representation and classifier",
        )
        st.pyplot(fig)
        top = results.sort_values(metric, ascending=False).groupby("embedding", as_index=False).first()
        if len(top) > 1:
            st.pyplot(plot_family_scores(top, score_col=metric, xlabel=f"Best {metric} per representation",
                                         title="Representation ranking"))
        sc = results.copy()
        fig, ax = plt.subplots(figsize=(7, 4))
        for i, (fam, g) in enumerate(sc.groupby("family")):
            ax.scatter(g["clf_fit_s"], g[metric], s=60, label=fam, color=PALETTE[i % len(PALETTE)])
        ax.set_xscale("log")
        ax.set_xlabel("Classifier fit time (s, log)")
        ax.set_ylabel(metric)
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)

# ---------------------------------------------------------------- compare tab
with tab_cmp:
    if results.empty:
        st.info("No runs yet.")
    else:
        names = [f"{k[0]} + {k[1]}" for k in exp.runs]
        by_name = dict(zip(names, exp.runs))
        default_pick = [f"{r.embedding} + {r.classifier}" for r in results.head(3).itertuples()]
        pick = st.multiselect("Models to compare (up to 3)", names, default=default_pick, max_selections=3)
        if pick:
            chosen = {n: exp.runs[by_name[n]] for n in pick}
            st.pyplot(plot_model_comparison({n: r.evaluation for n, r in chosen.items()},
                                            title="Per-class precision, recall and F1"))
            bundles = {n: r.scores for n, r in chosen.items()}
            c1, c2 = st.columns(2)
            c1.pyplot(plot_macro_roc_curves(bundles, y_test, labels))
            c2.pyplot(plot_per_class_roc_curves(bundles, y_test, labels))

            st.subheader("Confusion matrices")
            for col, (n, r) in zip(st.columns(len(chosen)), chosen.items()):
                fig, ax = plt.subplots(figsize=(4.2, 3.6))
                plot_confusion_matrix(r.evaluation, ax=ax, title=n if len(n) < 34 else n[:32] + "…")
                col.pyplot(fig)

            st.subheader("Misclassified reports")
            which = st.selectbox("Model", pick)
            ev = chosen[which].evaluation
            wrong = exp.test.assign(predicted=ev.y_pred.reindex(exp.test.index))
            wrong = wrong[wrong["predicted"] != wrong[core.LABEL]]
            pair = st.columns(2)
            t_cls = pair[0].selectbox("True class", ["(any)", *labels])
            p_cls = pair[1].selectbox("Predicted as", ["(any)", *labels])
            if t_cls != "(any)":
                wrong = wrong[wrong[core.LABEL] == t_cls]
            if p_cls != "(any)":
                wrong = wrong[wrong["predicted"] == p_cls]
            st.caption(f"{len(wrong):,} misclassified reports ({len(wrong) / len(exp.test):.1%} of the test set)")
            st.dataframe(wrong[[core.LABEL, "predicted", "narrative"]].head(100), width="stretch")

# ---------------------------------------------------------------- embedding space tab
with tab_emb:
    if not exp.embeddings:
        st.info("No fitted representations yet.")
    else:
        name = st.selectbox("Representation", list(exp.embeddings))
        fe = exp.embeddings[name]
        n = min(2000, fe.Z_test.shape[0])
        idx = np.random.default_rng(0).choice(fe.Z_test.shape[0], n, replace=False)
        Z = fe.Z_test[idx]
        Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)
        from sklearn.decomposition import PCA

        proj = PCA(2, random_state=0).fit_transform(Z)
        y = y_test.to_numpy()[idx]
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        for i, c in enumerate(labels):
            m = y == c
            ax.scatter(proj[m, 0], proj[m, 1], s=9, alpha=0.55, color=PALETTE[i % len(PALETTE)], label=c)
        ax.set_title(f"{name} · 2D PCA of {n:,} test reports ({fe.n_features} dims)", loc="left", fontsize=11)
        ax.legend(frameon=False, markerscale=2)
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)
