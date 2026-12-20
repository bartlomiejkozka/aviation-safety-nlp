"""Draw the report figures from merged.csv, results/*.csv and report/data/*."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
OUT, DATA, RES = ROOT / "report" / "figures", ROOT / "report" / "data", ROOT / "results"
CSV = next(p for p in (ROOT / "data" / "merged.csv", ROOT / "merged.csv") if p.exists())
BLUE, ORANGE, GREEN, VIOLET, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#8b5cf6", "#c3c2b7", "#222222", "#666666"
CLASSES = ["Human Factors", "Aircraft", "Procedure", "Weather"]
CMAP = LinearSegmentedColormap.from_list("b", ["#eaf2fc", "#86b6ef", "#2a78d6", "#0d366b"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "xtick.color": MUTED, "ytick.color": INK, "axes.labelcolor": MUTED,
                     "axes.titlesize": 10, "axes.titlelocation": "left", "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def hbar(ax, s, color, fmt="{:.1f}%"):
    s = s[::-1]
    ax.barh(s.index, s.values, color=color[::-1] if isinstance(color, list) else color, height=0.7)
    for i, v in enumerate(s.values):
        ax.text(v + s.max() * 0.015, i, fmt.format(v), va="center", fontsize=8, color=INK)
    ax.set_xlim(0, s.max() * 1.15)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(left=False)


def heat(ax, t, best=True, vmin=None, vmax=None, fmt="{:.3f}"):
    v = t.to_numpy(float)
    vmin, vmax = np.nanmin(v) if vmin is None else vmin, np.nanmax(v) if vmax is None else vmax
    ax.pcolormesh(v, cmap=CMAP, vmin=vmin, vmax=vmax, edgecolors="white", linewidth=1.5)
    for (i, j), x in np.ndenumerate(v):
        ax.text(j + .5, i + .5, fmt.format(x), ha="center", va="center", fontsize=8,
                color="white" if (x - vmin) / (vmax - vmin) > .5 else INK, weight="bold" if best and x == np.nanmax(v) else "normal")
    ax.set_yticks(np.arange(len(t)) + .5, t.index)
    ax.set_xticks(np.arange(t.shape[1]) + .5, t.columns)
    ax.invert_yaxis()
    ax.xaxis.tick_top()
    ax.tick_params(length=0, labelcolor=INK, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)


def data_figures():
    cols = ["ACN", "Date", "Primary Problem", "Human Factors", "Flight Phase", "Narrative", "Narrative.1"]
    d = pd.read_csv(CSV, header=1, usecols=cols, dtype=str).drop_duplicates("ACN")
    d = d[d["Date"].str.fullmatch(r"\d{6}", na=False) & (d["Date"] >= "200906")].copy()   # 91,861 reports
    d["year"] = d["Date"].str[:4].astype(int)

    def share(c):
        e = d[c].dropna().str.split(";").explode().str.strip()
        e = e[e != ""].reset_index().drop_duplicates()
        return e[c].value_counts() / d[c].notna().sum() * 100

    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.3), gridspec_kw={"wspace": .75})
    s = share("Primary Problem").head(9).rename({"ATC Equipment / Nav Facility / Buildings": "ATC equipment / buildings",
                                                "Environment - Non Weather Related": "Environment (not weather)"})
    hbar(ax[0], s, [BLUE if i in CLASSES else GREY for i in s.index])
    ax[0].set_title("(a) Main cause of the event")
    h = share("Human Factors").drop("Other / Unknown").head(9).rename({"Human-Machine Interface": "Human-machine interface"})
    hbar(ax[1], h, ORANGE)
    ax[1].set_title("(b) Which human factors?")
    save(fig, "causes")

    low = (d["Narrative"].fillna("") + " " + d["Narrative.1"].fillna("")).str.lower()
    topics = [("COVID-19", r"\b(?:covid|coronavirus|pandemic)", VIOLET), ("5G and aircraft instruments", r"\b5g\b", GREEN),
              ("GPS jamming or spoofing", r"\b(?:jamming|spoof\w*)\b", ORANGE), ("Drones", r"\b(?:drone|uas|uav)s?\b", BLUE)]
    fig, ax = plt.subplots(1, 4, figsize=(9.4, 2.2), gridspec_kw={"wspace": .32})
    for a, (name, rx, c) in zip(ax, topics):
        y = low.str.contains(rx, regex=True).groupby(d["year"]).mean() * 100
        y = y[y.index >= 2012]
        a.fill_between(y.index, y.values, color=c, alpha=.18, lw=0)
        a.plot(y.index, y.values, color=c, lw=2)
        a.annotate(f"{y.max():.1f}%", (y.idxmax(), y.max()), xytext=(-5, 1), textcoords="offset points", ha="right", fontsize=8, color=INK)
        a.set_title(name, fontsize=9)
        a.set_ylim(0, y.max() * 1.15)
        a.set_xticks([2012, 2019, 2026])
        a.yaxis.set_major_formatter(lambda v, _: f"{v:g}%")
        a.tick_params(labelsize=7.5, labelcolor=MUTED)
        a.yaxis.set_major_locator(plt.MaxNLocator(4))
    save(fig, "new_dangers")

    ph = ["Parked", "Taxi", "Takeoff / Launch", "Initial Climb", "Climb", "Cruise", "Descent", "Initial Approach", "Final Approach", "Landing"]
    x = pd.crosstab(d["Flight Phase"].str.split(";").str[0].str.strip(), d["Primary Problem"].str.strip(), normalize="index").loc[ph, CLASSES] * 100
    fig, ax = plt.subplots(figsize=(8.8, 2.9))
    for c, col in zip(CLASSES, (BLUE, ORANGE, GREEN, VIOLET)):
        ax.plot(range(10), x[c], color=col, lw=2, marker="o", ms=4)
        ax.text(9.2, x[c].iloc[-1] + {"Procedure": 1.6, "Weather": -1.6}.get(c, 0), c, color=col, va="center", fontsize=8.5, weight="bold")
    ax.set_xticks(range(10), [p.replace(" / Launch", "").replace(" ", "\n") for p in ph], fontsize=8)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}%")
    ax.grid(axis="y", color="#e8e8e4", lw=.8)
    ax.set_axisbelow(True)
    ax.set_xlim(-.3, 10.9)
    ax.set_ylim(0, 56)
    ax.set_ylabel("Share of reports")
    save(fig, "phases")


def result_figures():
    g, q = pd.read_csv(RES / "classification_grid.csv"), pd.read_csv(RES / "sequence_models_grid.csv")
    emb, clf = list(dict.fromkeys(g["embedding"])), ["Logistic Regression", "Linear SVM", "RBF SVM", "Random Forest", "MLP"]
    t = g.pivot(index="embedding", columns="classifier", values="macro_f1").loc[emb, clf]
    fig, ax = plt.subplots(figsize=(7, 4))
    heat(ax, t, vmin=.45, vmax=.71)
    save(fig, "heatmap_vector")
    arch = ["Vanilla RNN", "LSTM", "BiLSTM", "TextCNN (1D-CNN)"]
    t = q.pivot(index="embedding", columns="classifier", values="macro_f1").loc[list(dict.fromkeys(q["embedding"])), arch]
    fig, ax = plt.subplots(figsize=(5.8, 1.35))
    heat(ax, t.rename({"Scratch Embedding (100D)": "Random start"}).rename(columns={arch[3]: "TextCNN"}), vmin=.45, vmax=.71)
    save(fig, "heatmap_sequence")

    fig, ax = plt.subplots(figsize=(7, 3.5))
    a = g.assign(group=g["classifier"])
    for c, col, m in zip(clf, (GREEN, ORANGE, BLUE, GREY, VIOLET), "osD^v"):
        z = a[a["classifier"] == c]
        ax.scatter(z["clf_fit_s"], z["macro_f1"], color=col, marker=m, s=30, label=c, edgecolor="white", lw=.5)
    ax.scatter(q["clf_fit_s"], q["macro_f1"], color=INK, marker="x", s=28, label="Sequence networks (GPU)")
    for e, c, txt, off in (("BoW", "RBF SVM", "BoW + RBF SVM", (-4, 7)), ("TF-IDF", "Linear SVM", "TF-IDF + Linear SVM", (-25, 8)),
                           ("Word2Vec (Skip-gram + TF-IDF)", "RBF SVM", "Skip-gram + TF-IDF + RBF SVM", (-40, 8))):
        r = g[(g["embedding"] == e) & (g["classifier"] == c)].iloc[0]
        ax.annotate(txt, (r["clf_fit_s"], r["macro_f1"]), xytext=off, textcoords="offset points", fontsize=7.5,
                    ha="right" if c == "RBF SVM" and e == "BoW" else "left")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
    ax.set(xlabel="Training time of the classifier in seconds (log scale)", ylabel="Macro F1", ylim=(.44, .735))
    ax.grid(color="#eeeeea", lw=.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right", ncol=2)
    save(fig, "time_vs_f1")

    t = pd.read_csv(RES / "threshold_tuning_comparison.csv")[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True, gridspec_kw={"wspace": .08})
    for a, k, title in zip(ax, ("Macro F1", "F1 Procedure"), ("(a) Macro F1", "(b) F1 of the class Procedure")):
        b, c = t[f"{k} (default)"], t[f"{k} (tuned)"]
        a.hlines(t.index, b, c, color=GREY, lw=2)
        a.scatter(b, t.index, color=BLUE, s=28, zorder=3, label="default decision rule")
        a.scatter(c, t.index, color=GREEN, s=28, zorder=3, label="tuned decision rule")
        a.set_title(title)
        a.xaxis.set_major_locator(plt.MaxNLocator(5))
        a.grid(axis="x", color="#e8e8e4", lw=.8)
        a.set_axisbelow(True)
        a.spines["left"].set_visible(False)
        a.tick_params(left=False)
    ax[0].set_yticks(t.index, t["Model"].str.replace("Word2Vec (Skip-gram + TF-IDF)", "Skip-gram + TF-IDF").str.replace("Word2Vec (Skip-gram)", "Skip-gram").str.replace(" (1D-CNN)", ""))
    ax[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(1.03, -.1), ncol=2)
    save(fig, "thresholds")

    c = pd.read_csv(RES / "clustering_grid.csv").pivot(index="embedding", columns="algorithm", values="NMI")
    c = c.loc[[e for e in emb if e in c.index], ["K-Means", "Agglomerative", "DBSCAN"]]
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    heat(ax, c, vmin=0)
    save(fig, "heatmap_clustering")

    # Counts copied from the confusion matrices in notebooks/final-experiments.ipynb (cell 25).
    m = {"(a) TF-IDF + RBF SVM": [[1331, 120, 180, 29], [110, 1590, 22, 6], [243, 45, 133, 8], [36, 8, 4, 135]],
         "(b) Skip-gram + BiLSTM": [[1275, 129, 184, 72], [97, 1581, 26, 24], [237, 39, 135, 18], [13, 5, 1, 164]]}
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 2.9), gridspec_kw={"wspace": .12})
    for a, (k, v) in zip(ax, m.items()):
        v = np.array(v)
        heat(a, pd.DataFrame(v / v.sum(1, keepdims=True) * 100, CLASSES, ["Human\nFactors", *CLASSES[1:]]), best=False, vmin=0, vmax=100, fmt="{:.0f}%")
        a.set_title(k, pad=10)
        a.set_xlabel("Predicted class")
    ax[0].set_ylabel("True class")
    ax[1].set_yticks([])
    save(fig, "confusion")

    l, v = pd.read_csv(DATA / "learning_curve.csv"), pd.read_csv(DATA / "coverage.csv")
    s = l.groupby("n")["macro_f1"].agg(["mean", "std"]).fillna(0)
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    r, o = s[s.index <= 16000], s[s.index >= 16000]
    ax.errorbar(r.index, r["mean"], r["std"], color=BLUE, marker="o", ms=4, lw=2, capsize=2, label="recent reports only")
    ax.plot(o.index, o["mean"], color=ORANGE, marker="s", ms=4, lw=2, ls="--", label="recent + older reports (back to 2009)")
    ax.plot([16000], [s.loc[16000, "mean"]], color=BLUE, marker="o", ms=6)
    ax.set_xscale("log")
    ax.set_xticks([250, 1000, 4000, 16000, 66869], ["250", "1,000", "4,000", "16,000", "66,869"])
    ax.minorticks_off()
    ax.set(xlabel="Number of training reports (log scale)", ylabel="Macro F1", ylim=(.5, .72))
    ax.grid(axis="y", color="#e8e8e4", lw=.8)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "learning_curve")
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    v = v[v["coverage"] >= .03]
    ax.plot(v["coverage"] * 100, v["accuracy"] * 100, color=BLUE, lw=2)
    for p in (25, 50, 75, 100):
        y = float(v.loc[(v["coverage"] * 100 - p).abs().idxmin(), "accuracy"] * 100)
        ax.scatter([p], [y], color=ORANGE, zorder=3, s=28)
        ax.annotate(f"{y:.0f}%", (p, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.5)
    ax.set(xlabel="Share of reports labelled automatically (most confident first)", ylabel="Accuracy", ylim=(70, 102), xlim=(0, 104))
    for x in (ax.xaxis, ax.yaxis):
        x.set_major_formatter(lambda z, _: f"{z:g}%")
    ax.grid(axis="y", color="#e8e8e4", lw=.8)
    save(fig, "coverage")


if __name__ == "__main__":
    data_figures()
    result_figures()
