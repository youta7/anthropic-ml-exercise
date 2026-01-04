"""
Evaluation + interpretability utilities.

Outputs:
- metrics.json (accuracy, precision, recall, f1)
- confusion_matrix.png
- attention_heatmap.png (for a chosen example)
- error_analysis.txt (a few misclassified examples with probabilities)
- edge_cases.txt (model behavior on crafted examples)
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

from model import ModelConfig, TransformerEncoderClassifier
from train import Vocab, clean_text, tokenize, pad_truncate, IMDbDataset


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def load_vocab(path: Path) -> Vocab:
    obj = load_json(path)
    itos = obj["itos"]
    stoi = {t: i for i, t in enumerate(itos)}
    return Vocab(stoi=stoi, itos=itos)


@torch.no_grad()
def predict_proba(
    model: TransformerEncoderClassifier,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        y = batch["labels"].cpu().numpy()
        logits, _ = model(input_ids, attention_mask=attention_mask, return_attn=False)
        p = torch.softmax(logits, dim=-1).cpu().numpy()
        probs.append(p)
        labels.append(y)
    return np.concatenate(probs, axis=0), np.concatenate(labels, axis=0)


def save_confusion_matrix(cm: np.ndarray, out_path: Path, class_names: List[str]) -> None:
    fig = plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion matrix")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], "d"),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def visualize_attention(
    model: TransformerEncoderClassifier,
    vocab: Vocab,
    text: str,
    max_len: int,
    out_path: Path,
    device: torch.device,
    layer: int = 0,
    head: int = 0,
) -> None:
    model.eval()
    toks = tokenize(clean_text(text))
    ids = vocab.encode(toks)
    input_ids, attn_mask = pad_truncate(ids, max_len, vocab.pad_id, vocab.cls_id)
    input_ids_t = torch.tensor([input_ids], dtype=torch.long, device=device)
    attn_mask_t = torch.tensor([attn_mask], dtype=torch.long, device=device)

    logits, attn_list = model(input_ids_t, attention_mask=attn_mask_t, return_attn=True)
    if not attn_list:
        raise RuntimeError("Model did not return attention weights.")
    layer = min(max(layer, 0), len(attn_list) - 1)
    attn = attn_list[layer][0, head].detach().cpu().numpy()  # (T, T)

    # use only real tokens (until first pad)
    real_len = int(sum(attn_mask))
    attn = attn[:real_len, :real_len]
    tokens = [vocab.cls_token] + toks
    tokens = tokens[:real_len]

    fig = plt.figure(figsize=(min(12, 0.6 * real_len), min(10, 0.6 * real_len)))
    plt.imshow(attn, interpolation="nearest")
    plt.title(f"Attention heatmap (layer {layer}, head {head})")
    plt.colorbar()
    plt.xticks(range(real_len), tokens, rotation=90)
    plt.yticks(range(real_len), tokens)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to imdb_review.csv")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained checkpoint (.pt)")
    parser.add_argument("--output_dir", type=str, default="eval_outputs", help="Where to write evaluation artifacts")
    parser.add_argument("--max_len", type=int, default=None, help="Override max_len (otherwise from checkpoint config)")
    parser.add_argument("--attention_text", type=str, default=None, help="A text to visualize attention on")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(Path(args.checkpoint), map_location="cpu")
    mcfg = ModelConfig(**ckpt["model_config"])
    if args.max_len is not None:
        mcfg.max_len = int(args.max_len)

    # load vocab saved by train.py (expected next to checkpoint under outputs/)
    # If user points checkpoint elsewhere, allow specifying vocab via sibling file.
    ckpt_path = Path(args.checkpoint)
    vocab_path = ckpt_path.parent.parent / "vocab.json"
    if not vocab_path.exists():
        # fallback: same directory
        vocab_path = ckpt_path.parent / "vocab.json"
    if not vocab_path.exists():
        raise FileNotFoundError("Could not find vocab.json next to checkpoint. "
                                "Expected at outputs/vocab.json or checkpoints/vocab.json.")
    vocab = load_vocab(vocab_path)

    model = TransformerEncoderClassifier(mcfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    df = pd.read_csv(Path(args.data))
    label_map = {"negative": 0, "positive": 1}
    y = df["sentiment"].map(label_map).astype(int).tolist()
    x = df["review"].astype(str).tolist()

    # create a deterministic split for evaluation-only
    # (Use same seed as training default; for exact reproduction use outputs/train_config.json.)
    from sklearn.model_selection import train_test_split
    _, x_test, _, y_test = train_test_split(x, y, test_size=0.1, random_state=1337, stratify=y)

    test_ds = IMDbDataset(x_test, y_test, vocab, mcfg.max_len, aug_word_dropout=0.0, is_train=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    probs, labels = predict_proba(model, test_loader, device)
    preds = probs.argmax(axis=-1)

    metrics = {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, average="binary", zero_division=0)),
        "recall": float(recall_score(labels, preds, average="binary", zero_division=0)),
        "f1": float(f1_score(labels, preds, average="binary", zero_division=0)),
        "n_test": int(len(labels)),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True))

    report = classification_report(labels, preds, target_names=["negative", "positive"], zero_division=0)
    (out_dir / "classification_report.txt").write_text(report)

    cm = confusion_matrix(labels, preds)
    save_confusion_matrix(cm, out_dir / "confusion_matrix.png", ["neg", "pos"])

    # Error analysis: most confident wrong predictions
    wrong = np.where(preds != labels)[0]
    if len(wrong) > 0:
        conf = probs[wrong, preds[wrong]]
        top_idx = wrong[np.argsort(-conf)][:10]
        lines: List[str] = []
        for i in top_idx:
            true_lbl = int(labels[i])
            pred_lbl = int(preds[i])
            p_pos = float(probs[i, 1])
            lines.append(f"[{i}] true={true_lbl} pred={pred_lbl} p_pos={p_pos:.3f}")
            lines.append(clean_text(x_test[i])[:400])
            lines.append("")
        (out_dir / "error_analysis.txt").write_text("\n".join(lines))
    else:
        (out_dir / "error_analysis.txt").write_text("No misclassifications found on the test split.")

    # Edge cases (hand-crafted)
    edge_cases = [
        "I absolutely loved this movie. Brilliant acting and a touching story.",
        "This was the worst film I've ever seen. Total waste of time.",
        "The plot was okay, but the pacing was slow and I got bored.",
        "Not bad at all — I expected it to be terrible but it surprised me.",
        "Yeah, great... if you enjoy watching paint dry. (sarcasm)",
        "I don't hate it.",  # negation
        "I wouldn't say it's good.",  # hedging
        "Amazing visuals, but the story is not good.",
        "Terrible acting, yet I still enjoyed parts of it.",
    ]
    lines = []
    for t in edge_cases:
        toks = tokenize(clean_text(t))
        ids = vocab.encode(toks)
        input_ids, attn_mask = pad_truncate(ids, mcfg.max_len, vocab.pad_id, vocab.cls_id)
        input_ids_t = torch.tensor([input_ids], device=device)
        attn_mask_t = torch.tensor([attn_mask], device=device)
        logits, _ = model(input_ids_t, attention_mask=attn_mask_t, return_attn=False)
        p = torch.softmax(logits, dim=-1)[0, 1].item()
        lines.append(f"p(positive)={p:.3f} | {t}")
    (out_dir / "edge_cases.txt").write_text("\n".join(lines))

    # Attention visualization
    attn_text = args.attention_text or edge_cases[0]
    try:
        visualize_attention(
            model=model,
            vocab=vocab,
            text=attn_text,
            max_len=mcfg.max_len,
            out_path=out_dir / "attention_heatmap.png",
            device=device,
            layer=0,
            head=0,
        )
    except Exception as e:
        (out_dir / "attention_heatmap_error.txt").write_text(str(e))

    print(f"Wrote evaluation artifacts to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
