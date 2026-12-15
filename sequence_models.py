#!/usr/bin/env python3
"""Deep sequence classifiers (Vanilla RNN, LSTM, BiLSTM, TextCNN) in PyTorch.

Designed to connect directly with the project's `Word2VecVectorizer` (CBOW and Skip-gram)
and `Evaluation` protocol from `classification.py`, with strict zero data leakage:
- Vocabulary and pretrained weights come exclusively from the `train` split.
- Early-stopping validation set is stratified and carved exclusively out of `train`.
- Supports four architectures for rigorous empirical comparison in the final report:
  1. `rnn`     : Vanilla Elman RNN (`nn.RNN`, final valid hidden state h_T)
  2. `lstm`    : Unidirectional LSTM (`nn.LSTM`, final valid hidden state h_T) — direct
                 gated counterpart isolating the effect of memory cells vs Vanilla RNN
  3. `bilstm`  : Bidirectional LSTM + masked global mean & max pooling over all tokens
  4. `textcnn` : Multi-scale 1D-CNN (Kim 2014, filter widths 3, 4, 5 + global max pooling)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from classification import (
    Evaluation,
    SURFACE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    _style,
    simple_tokens,
)
from experiments import PALETTE, Word2VecVectorizer, compute_ovr_roc_metrics

PAD_IDX = 0
UNK_IDX = 1


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        return torch, nn
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for the CNN / RNN / LSTM sequence experiments.\n"
            "Install it in your environment with:\n"
            "    pip install torch\n"
            "or (with uv):\n"
            "    uv pip install torch"
        ) from exc


def detect_torch_device() -> str:
    """Select CUDA GPU if available, then Apple MPS, otherwise CPU."""
    torch, _ = _require_torch()
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_vocab_and_weights(
    train_texts: pd.Series,
    w2v: Word2VecVectorizer | None = None,
    vector_size: int = 100,
    min_count: int = 2,
    max_vocab: int = 30_000,
    seed: int = 42,
) -> tuple[dict[str, int], np.ndarray]:
    """Build `<PAD>=0, <UNK>=1` token index and initial embedding matrix strictly from `train`."""
    rng = np.random.default_rng(seed)

    if w2v is not None and hasattr(w2v, "model_"):
        wv = w2v.model_.wv
        dim = int(wv.vector_size)
        words = list(wv.index_to_key[:max_vocab])
        vocab = {w: i + 2 for i, w in enumerate(words)}
        weights = np.zeros((len(words) + 2, dim), dtype=np.float32)
        # Mean vector for <UNK> so unknown words land near the center of the semantic space.
        if len(words) > 0:
            mat = np.asarray([wv[w] for w in words], dtype=np.float32)
            weights[2:] = mat
            weights[UNK_IDX] = mat.mean(axis=0)
        return vocab, weights

    counts = Counter(tok for txt in train_texts for tok in simple_tokens(str(txt)))
    kept = [w for w, c in counts.most_common(max_vocab) if c >= min_count]
    vocab = {w: i + 2 for i, w in enumerate(kept)}
    weights = rng.normal(loc=0.0, scale=0.1, size=(len(kept) + 2, vector_size)).astype(np.float32)
    weights[PAD_IDX] = 0.0
    return vocab, weights


def encode_sequences(
    texts: pd.Series,
    vocab: dict[str, int],
    max_len: int = 180,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert texts into padded token-ID matrix `(N, max_len)` and valid lengths `(N,)`.

    Guarantees `1 <= length <= max_len` for every row (empty texts receive `[UNK_IDX]`)
    so PyTorch `pack_padded_sequence` never encounters zero-length sequences.
    """
    min_width = max(max_len, 5)
    n = len(texts)
    arr = np.full((n, min_width), PAD_IDX, dtype=np.int64)
    lengths = np.ones(n, dtype=np.int64)

    for i, txt in enumerate(texts):
        ids = [vocab.get(tok, UNK_IDX) for tok in simple_tokens(str(txt))[:min_width]]
        if not ids:
            ids = [UNK_IDX]
        L = len(ids)
        arr[i, :L] = ids
        lengths[i] = L
    return arr, lengths


def _build_pytorch_module(
    arch: str,
    embedding_weights: np.ndarray,
    num_classes: int,
    hidden_size: int = 96,
    cnn_filters: int = 64,
    kernel_sizes: tuple[int, ...] = (3, 4, 5),
    dropout: float = 0.3,
    freeze_embeddings: bool = False,
):
    """Construct `rnn`, `lstm`, `bilstm`, or `textcnn` PyTorch `nn.Module`."""
    torch, nn = _require_torch()
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

    arch = arch.lower()
    vocab_size, embed_dim = embedding_weights.shape
    init_tensor = torch.tensor(embedding_weights, dtype=torch.float32)

    class SequenceNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.arch = arch
            self.embedding = nn.Embedding.from_pretrained(
                init_tensor.clone(), freeze=freeze_embeddings, padding_idx=PAD_IDX
            )
            self.emb_drop = nn.Dropout(dropout * 0.5)
            self.out_drop = nn.Dropout(dropout)

            if arch == "rnn":
                self.rnn = nn.RNN(
                    embed_dim, hidden_size, num_layers=1, batch_first=True, nonlinearity="tanh"
                )
                self.fc = nn.Linear(hidden_size, num_classes)
            elif arch == "lstm":
                self.rnn = nn.LSTM(
                    embed_dim, hidden_size, num_layers=1, batch_first=True, bidirectional=False
                )
                self.fc = nn.Linear(hidden_size, num_classes)
            elif arch == "bilstm":
                bi_hidden = max(32, hidden_size // 2)
                self.rnn = nn.LSTM(
                    embed_dim, bi_hidden, num_layers=1, batch_first=True, bidirectional=True
                )
                # Concatenates masked Mean Pool (2*bi_hidden) + masked Max Pool (2*bi_hidden).
                self.fc = nn.Linear(bi_hidden * 4, num_classes)
            elif arch == "textcnn":
                self.convs = nn.ModuleList(
                    [nn.Conv1d(embed_dim, cnn_filters, kernel_size=k) for k in kernel_sizes]
                )
                self.fc = nn.Linear(cnn_filters * len(kernel_sizes), num_classes)
            else:
                raise ValueError(
                    f"Unknown arch={arch!r}; expected 'rnn', 'lstm', 'bilstm', or 'textcnn'"
                )

        def forward(self, x, lengths):
            # x: (B, L), lengths: (B,) — trim trailing batch-wide padding dynamically
            batch_max = max(5, int(lengths.max().item()))
            x = x[:, :batch_max]
            emb = self.emb_drop(self.embedding(x))  # (B, L_b, D)

            if self.arch == "rnn":
                packed = pack_padded_sequence(
                    emb, lengths.cpu(), batch_first=True, enforce_sorted=False
                )
                _, h_n = self.rnn(packed)
                feat = h_n[-1]  # true final hidden state h_{L_i} for each report
            elif self.arch == "lstm":
                packed = pack_padded_sequence(
                    emb, lengths.cpu(), batch_first=True, enforce_sorted=False
                )
                _, (h_n, _) = self.rnn(packed)
                feat = h_n[-1]  # true final gated hidden state h_{L_i}
            elif self.arch == "bilstm":
                packed = pack_padded_sequence(
                    emb, lengths.cpu(), batch_first=True, enforce_sorted=False
                )
                packed_out, _ = self.rnn(packed)
                out, _ = pad_packed_sequence(packed_out, batch_first=True)  # (B, L_max, 2*H)
                max_t = out.size(1)
                valid_mask = torch.arange(max_t, device=out.device).unsqueeze(0) < lengths.unsqueeze(1)

                # Masked mean over valid tokens only
                denom = lengths.unsqueeze(1).clamp(min=1).to(out.dtype)
                mean_pool = (out * valid_mask.unsqueeze(-1)).sum(dim=1) / denom

                # Masked max over valid tokens only
                masked_out = out.masked_fill(~valid_mask.unsqueeze(-1), -1e9)
                max_pool = masked_out.max(dim=1).values
                feat = torch.cat([mean_pool, max_pool], dim=1)
            else:  # textcnn
                # Transpose to (B, D, L_b) for Conv1d and mask padded positions before max-pool
                emb_t = emb.transpose(1, 2)
                pooled = []
                for conv in self.convs:
                    act = torch.relu(conv(emb_t))  # (B, F, L_out)
                    L_out = act.size(2)
                    k_w = conv.kernel_size[0]
                    valid_out = (lengths.unsqueeze(1) - k_w + 1).clamp(min=1)
                    mask = torch.arange(L_out, device=act.device).unsqueeze(0) < valid_out
                    act = act.masked_fill(~mask.unsqueeze(1), -1e9)
                    pooled.append(act.max(dim=2).values)
                feat = torch.cat(pooled, dim=1)

            return self.fc(self.out_drop(feat))

    return SequenceNet()


@dataclass
class SequenceRunResult:
    arch_label: str
    embedding_label: str
    evaluation: Evaluation
    y_scores: np.ndarray
    macro_auroc: float
    per_class_auroc: dict[str, float]
    history: pd.DataFrame
    fit_seconds: float
    predict_seconds: float
    best_epoch: int
    device: str
    params_count: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


ARCH_DISPLAY = {
    "rnn": "Vanilla RNN",
    "lstm": "LSTM",
    "bilstm": "BiLSTM",
    "textcnn": "TextCNN (1D-CNN)",
}


def train_and_evaluate_sequence_model(
    arch: str,
    train_texts: pd.Series,
    y_train: pd.Series,
    test_texts: pd.Series,
    y_test: pd.Series,
    labels: list[str],
    w2v: Word2VecVectorizer | None = None,
    embedding_label: str = "Word2Vec (Skip-gram)",
    max_len: int = 180,
    vector_size: int = 100,
    hidden_size: int = 96,
    cnn_filters: int = 64,
    batch_size: int = 128,
    epochs: int = 12,
    patience: int = 3,
    lr: float = 1.5e-3,
    freeze_embeddings: bool = False,
    val_share: float = 0.12,
    seed: int = 42,
    device: str | None = None,
) -> SequenceRunResult:
    """Train one PyTorch sequence model (`rnn`, `lstm`, `bilstm`, `textcnn`) and evaluate on `test`."""
    torch, nn = _require_torch()
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dev = torch.device(device or detect_torch_device())

    # 1. Stratified internal train/val split strictly inside `train` for early stopping.
    label_to_id = {cls: i for i, cls in enumerate(labels)}
    y_train_ids = y_train.map(label_to_id).to_numpy(dtype=np.int64)

    vocab, init_weights = build_vocab_and_weights(
        train_texts, w2v=w2v, vector_size=vector_size, seed=seed
    )
    X_all_tr, len_all_tr = encode_sequences(train_texts, vocab, max_len=max_len)
    X_te, len_te = encode_sequences(test_texts, vocab, max_len=max_len)

    idx_tr, idx_val = train_test_split(
        np.arange(len(train_texts)),
        test_size=val_share,
        random_state=seed,
        stratify=y_train_ids,
    )

    # Balanced class weights computed strictly on the training fold.
    present_classes = np.unique(y_train_ids[idx_tr])
    cls_weights_np = np.ones(len(labels), dtype=np.float32)
    computed = compute_class_weight("balanced", classes=present_classes, y=y_train_ids[idx_tr])
    for cls_id, w_val in zip(present_classes, computed):
        cls_weights_np[int(cls_id)] = float(w_val)

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_all_tr[idx_tr]),
            torch.from_numpy(len_all_tr[idx_tr]),
            torch.from_numpy(y_train_ids[idx_tr]),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_all_tr[idx_val]),
            torch.from_numpy(len_all_tr[idx_val]),
            torch.from_numpy(y_train_ids[idx_val]),
        ),
        batch_size=batch_size * 2,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_te), torch.from_numpy(len_te)),
        batch_size=batch_size * 2,
        shuffle=False,
    )

    model = _build_pytorch_module(
        arch=arch,
        embedding_weights=init_weights,
        num_classes=len(labels),
        hidden_size=hidden_size,
        cnn_filters=cnn_filters,
        freeze_embeddings=freeze_embeddings,
    ).to(dev)

    params_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cls_weights_np, device=dev))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
    )

    best_val_f1 = -1.0
    best_epoch = 1
    best_state: dict[str, Any] | None = None
    stale_epochs = 0
    history_rows: list[dict[str, float]] = []

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        grad_norms: list[float] = []

        for bx, blen, by in train_loader:
            bx, blen, by = bx.to(dev), blen.to(dev), by.to(dev)
            optimizer.zero_grad()
            logits = model(bx, blen)
            loss = criterion(logits, by)
            loss.backward()
            # Clip exploding recurrent gradients (essential for fair Vanilla RNN training!).
            total_norm = float(nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0))
            grad_norms.append(total_norm)
            optimizer.step()

            running_loss += float(loss.item()) * len(by)
            n_seen += len(by)

        # Validation evaluation
        model.eval()
        val_loss_sum = 0.0
        val_preds: list[np.ndarray] = []
        val_targets: list[np.ndarray] = []
        with torch.no_grad():
            for vx, vlen, vy in val_loader:
                vx, vlen, vy = vx.to(dev), vlen.to(dev), vy.to(dev)
                vlogits = model(vx, vlen)
                vloss = criterion(vlogits, vy)
                val_loss_sum += float(vloss.item()) * len(vy)
                val_preds.append(vlogits.argmax(dim=1).cpu().numpy())
                val_targets.append(vy.cpu().numpy())

        vp = np.concatenate(val_preds)
        vt = np.concatenate(val_targets)
        val_f1 = float(f1_score(vt, vp, average="macro", zero_division=0))

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / max(n_seen, 1),
                "val_loss": val_loss_sum / max(len(vt), 1),
                "val_macro_f1": val_f1,
                "mean_grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
            }
        )

        if val_f1 > best_val_f1 + 1e-4:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    fit_sec = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    # Compute out-of-sample validation probabilities at the best checkpoint (for zero-leakage threshold tuning)
    model.eval()
    val_prob_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for vx, vlen, _ in val_loader:
            vx, vlen = vx.to(dev), vlen.to(dev)
            val_prob_chunks.append(torch.softmax(model(vx, vlen), dim=1).cpu().numpy())
    val_probs = np.vstack(val_prob_chunks)
    y_val_series = y_train.iloc[idx_val]

    # Predict on held-out test set (both probabilities for ROC/AUROC and hard class labels)
    t1 = time.perf_counter()
    model.eval()
    test_pred_ids: list[np.ndarray] = []
    test_prob_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for tx, tlen in test_loader:
            tx, tlen = tx.to(dev), tlen.to(dev)
            tlogits = model(tx, tlen)
            tprobs = torch.softmax(tlogits, dim=1).cpu().numpy()
            test_prob_chunks.append(tprobs)
            test_pred_ids.append(tprobs.argmax(axis=1))
    pred_sec = time.perf_counter() - t1

    y_scores = np.vstack(test_prob_chunks)
    id_to_label = {i: cls for i, cls in enumerate(labels)}
    pred_series = pd.Series(
        [id_to_label[int(i)] for i in np.concatenate(test_pred_ids)],
        index=y_test.index,
        name="predicted",
    )
    ev = Evaluation(labels=labels, y_true=y_test, y_pred=pred_series)
    macro_auroc, per_cls_auroc, _, _ = compute_ovr_roc_metrics(y_test, y_scores, labels)

    return SequenceRunResult(
        arch_label=ARCH_DISPLAY[arch.lower()],
        embedding_label=embedding_label,
        evaluation=ev,
        y_scores=y_scores,
        macro_auroc=macro_auroc,
        per_class_auroc=per_cls_auroc,
        history=pd.DataFrame(history_rows),
        fit_seconds=fit_sec,
        predict_seconds=pred_sec,
        best_epoch=best_epoch,
        device=str(dev),
        params_count=params_count,
        extra={"val_probs": val_probs, "y_val": y_val_series},
    )


def run_sequence_grid(
    train_texts: pd.Series,
    y_train: pd.Series,
    test_texts: pd.Series,
    y_test: pd.Series,
    labels: list[str],
    embedding_sources: dict[str, Word2VecVectorizer | None],
    architectures: tuple[str, ...] = ("rnn", "lstm", "bilstm", "textcnn"),
    max_len: int = 180,
    epochs: int = 12,
    patience: int = 3,
    batch_size: int = 128,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict[tuple[str, str], SequenceRunResult]]:
    """Run all `(Sequence Embedding × {Vanilla RNN, LSTM, BiLSTM, TextCNN})` experiments."""
    dev = detect_torch_device()
    if verbose:
        print(f"PyTorch sequence benchmark running on device: {dev} (max_len={max_len})")

    rows: list[dict[str, Any]] = []
    runs: dict[tuple[str, str], SequenceRunResult] = {}

    for emb_name, w2v_obj in embedding_sources.items():
        for arch in architectures:
            res = train_and_evaluate_sequence_model(
                arch=arch,
                train_texts=train_texts,
                y_train=y_train,
                test_texts=test_texts,
                y_test=y_test,
                labels=labels,
                w2v=w2v_obj,
                embedding_label=emb_name,
                max_len=max_len,
                epochs=epochs,
                patience=patience,
                batch_size=batch_size,
                seed=seed,
                device=dev,
            )
            runs[(emb_name, res.arch_label)] = res
            ev = res.evaluation
            per_cls = ev.per_class()

            row = {
                "embedding": emb_name,
                "family": "Deep Sequence",
                "classifier": res.arch_label,
                "accuracy": ev.accuracy,
                "macro_f1": ev.macro_f1,
                "macro_auroc": res.macro_auroc,
                "macro_precision": float(per_cls["precision"].mean()),
                "macro_recall": float(per_cls["recall"].mean()),
                "best_epoch": res.best_epoch,
                "clf_fit_s": res.fit_seconds,
                "predict_s": res.predict_seconds,
            }
            for cls_name in labels:
                row[f"F1 ({cls_name})"] = float(per_cls.loc[cls_name, "f1"])
                row[f"AUROC ({cls_name})"] = float(res.per_class_auroc[cls_name])
                row[f"Prec ({cls_name})"] = float(per_cls.loc[cls_name, "precision"])
                row[f"Rec ({cls_name})"] = float(per_cls.loc[cls_name, "recall"])
            rows.append(row)

            if verbose:
                print(
                    f"  [{emb_name:<22}] {res.arch_label:<18} -> "
                    f"macro F1 = {ev.macro_f1:.3f}, AUROC = {res.macro_auroc:.3f} "
                    f"(best ep {res.best_epoch:>2}, {res.fit_seconds:5.1f}s)"
                )

    return pd.DataFrame(rows), runs


def evaluate_by_narrative_length(
    test_texts: pd.Series,
    y_test: pd.Series,
    evaluations: dict[str, Evaluation],
    labels: list[str],
    max_len: int | None = None,
) -> pd.DataFrame:
    """Compare Macro F1 across Short, Medium, and Long ASRS narratives.

    When `max_len` is provided, also reports `Truncated (%)` — the share of test narratives
    in each bucket whose token count exceeds `max_len` (truncated in fixed-length sequence
    models while bag-of-words baselines observe all tokens).
    """
    token_counts = test_texts.apply(lambda s: len(simple_tokens(str(s))))
    q1, q2 = np.quantile(token_counts, [1 / 3, 2 / 3])
    q1_int, q2_int = int(round(q1)), int(round(q2))

    buckets = [
        (f"1. Short (≤ {q1_int} words)", token_counts <= q1_int),
        (f"2. Medium ({q1_int + 1}–{q2_int} words)", (token_counts > q1_int) & (token_counts <= q2_int)),
        (f"3. Long (> {q2_int} words)", token_counts > q2_int),
    ]

    rows = []
    for bucket_name, mask in buckets:
        row: dict[str, Any] = {"Length bucket": bucket_name, "Test reports": int(mask.sum())}
        if max_len is not None:
            row["Truncated (%)"] = float((token_counts[mask] > max_len).mean() * 100.0)
        y_sub = y_test[mask]
        for model_name, ev in evaluations.items():
            p_sub = ev.y_pred[mask]
            row[model_name] = float(
                f1_score(y_sub, p_sub, labels=labels, average="macro", zero_division=0)
            )
        rows.append(row)
    return pd.DataFrame(rows).set_index("Length bucket")


# --- Visualizations for Deep Sequence Analysis ----------------------------------


def plot_sequence_learning_curves(
    runs: dict[tuple[str, str], SequenceRunResult],
    embedding_label: str = "Word2Vec (Skip-gram)",
    title: str = "Sequence model convergence: Vanilla RNN vs LSTM vs BiLSTM vs TextCNN",
):
    """Plot per-epoch training loss and validation Macro F1 across sequence architectures."""
    arch_order = ["Vanilla RNN", "LSTM", "BiLSTM", "TextCNN (1D-CNN)"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9))
    fig.patch.set_facecolor(SURFACE)

    _style(axes[0], grid_axis="y")
    _style(axes[1], grid_axis="y")

    for i, arch_name in enumerate(arch_order):
        key = (embedding_label, arch_name)
        if key not in runs:
            continue
        hist = runs[key].history
        color = PALETTE[i % len(PALETTE)]
        axes[0].plot(
            hist["epoch"], hist["train_loss"], marker="o", markersize=4.5,
            linewidth=2, color=color, label=arch_name,
        )
        axes[1].plot(
            hist["epoch"], hist["val_macro_f1"], marker="o", markersize=4.5,
            linewidth=2, color=color, label=arch_name,
        )

    axes[0].set_title(f"Training Cross-Entropy Loss — {embedding_label}", loc="left", fontsize=10.8, color=TEXT_PRIMARY)
    axes[0].set_xlabel("Epoch", color=TEXT_MUTED, fontsize=9)
    axes[0].set_ylabel("Weighted CE Loss", color=TEXT_MUTED, fontsize=9)

    axes[1].set_title(f"Validation Macro F1 — {embedding_label}", loc="left", fontsize=10.8, color=TEXT_PRIMARY)
    axes[1].set_xlabel("Epoch", color=TEXT_MUTED, fontsize=9)
    axes[1].set_ylabel("Macro F1", color=TEXT_MUTED, fontsize=9)
    axes[1].legend(frameon=False, fontsize=9, labelcolor=TEXT_SECONDARY, loc="lower right")

    fig.suptitle(title, x=0.01, y=1.02, ha="left", fontsize=12.5, fontweight="bold", color=TEXT_PRIMARY)
    fig.tight_layout()
    return fig


def plot_length_bucket_f1(
    length_df: pd.DataFrame,
    title: str = "Test Macro F1 across narrative length buckets",
):
    """Line chart comparing Macro F1 across Short, Medium, and Long narratives."""
    meta_cols = {"Test reports", "Truncated (%)"}
    model_cols = [c for c in length_df.columns if c not in meta_cols]
    x = np.arange(len(length_df))

    fig, ax = plt.subplots(figsize=(8.8, 4.1))
    fig.patch.set_facecolor(SURFACE)
    _style(ax, grid_axis="y")

    for i, col in enumerate(model_cols):
        style = "--" if "Vanilla RNN" in col else "-"
        lw = 2.4 if ("Vanilla RNN" in col or "BiLSTM" in col or "TextCNN" in col) else 1.8
        ax.plot(
            x, length_df[col].to_numpy(dtype=float),
            marker="o", markersize=6.5, linestyle=style, linewidth=lw,
            color=PALETTE[i % len(PALETTE)], label=col,
        )

    labels_x = [
        f"{idx}\n(n={int(length_df.loc[idx, 'Test reports']):,})"
        for idx in length_df.index
    ]
    ax.set_xticks(x, labels_x)
    ax.tick_params(axis="x", labelcolor=TEXT_SECONDARY, labelsize=9.5)
    ax.set_ylabel("Test Macro F1", color=TEXT_MUTED, fontsize=9)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=TEXT_PRIMARY, pad=14)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_SECONDARY, ncol=2)
    fig.tight_layout()
    return fig
