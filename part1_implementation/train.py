"""
Training script for transformer sentiment classifier.

Features:
- Clean, modular code with type hints
- Config management (YAML)
- Train/val/test split
- Early stopping + checkpointing + resume
- TensorBoard logging
- Regularization (dropout, weight decay) + light data augmentation (word dropout)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover
    SummaryWriter = None  # type: ignore

from tqdm import tqdm
import yaml

from model import ModelConfig, TransformerEncoderClassifier


# ----------------------------
# Repro + utilities
# ----------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def clean_text(text: str) -> str:
    """Basic cleaning for IMDb-style text with HTML breaks."""
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"</?[^>]+>", " ", text)  # other tags
    text = re.sub(r"\s+", " ", text).strip()
    return text


_token_re = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+|[^\sA-Za-z0-9]")


def tokenize(text: str) -> List[str]:
    """Simple, fast tokenizer for English reviews."""
    return _token_re.findall(text.lower())


@dataclass
class Vocab:
    stoi: Dict[str, int]
    itos: List[str]
    pad_token: str = "<pad>"
    unk_token: str = "<unk>"
    cls_token: str = "<cls>"

    @property
    def pad_id(self) -> int:
        return self.stoi[self.pad_token]

    @property
    def unk_id(self) -> int:
        return self.stoi[self.unk_token]

    @property
    def cls_id(self) -> int:
        return self.stoi[self.cls_token]

    def encode(self, tokens: Sequence[str]) -> List[int]:
        return [self.stoi.get(t, self.unk_id) for t in tokens]

    def decode(self, ids: Sequence[int]) -> List[str]:
        return [self.itos[i] if 0 <= i < len(self.itos) else self.unk_token for i in ids]


def build_vocab(token_lists: Iterable[List[str]], min_freq: int, max_size: int) -> Vocab:
    from collections import Counter
    counter: Counter[str] = Counter()
    for toks in token_lists:
        counter.update(toks)

    specials = ["<pad>", "<unk>", "<cls>"]
    itos = specials.copy()
    # most_common already sorted by frequency
    for tok, freq in counter.most_common():
        if freq < min_freq:
            continue
        if tok in specials:
            continue
        itos.append(tok)
        if len(itos) >= max_size:
            break
    stoi = {t: i for i, t in enumerate(itos)}
    return Vocab(stoi=stoi, itos=itos)


def pad_truncate(ids: List[int], max_len: int, pad_id: int, cls_id: int) -> Tuple[List[int], List[int]]:
    """Prepend [CLS], then pad/truncate to max_len. Returns (input_ids, attention_mask)."""
    ids = [cls_id] + ids
    if len(ids) > max_len:
        ids = ids[:max_len]
    attn = [1] * len(ids)
    if len(ids) < max_len:
        pad_n = max_len - len(ids)
        ids = ids + [pad_id] * pad_n
        attn = attn + [0] * pad_n
    return ids, attn


# ----------------------------
# Data augmentation
# ----------------------------

def word_dropout(tokens: List[str], drop_prob: float) -> List[str]:
    """Randomly drop non-punctuation tokens to regularize."""
    if drop_prob <= 0:
        return tokens
    out: List[str] = []
    for t in tokens:
        if re.fullmatch(r"\W+", t):
            out.append(t)
        else:
            if random.random() > drop_prob:
                out.append(t)
    return out if out else tokens[:1]  # keep at least 1 token


class IMDbDataset(Dataset):
    def __init__(
        self,
        texts: Sequence[str],
        labels: Sequence[int],
        vocab: Vocab,
        max_len: int,
        aug_word_dropout: float = 0.0,
        is_train: bool = False,
    ) -> None:
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have same length.")
        self.texts = list(texts)
        self.labels = list(labels)
        self.vocab = vocab
        self.max_len = max_len
        self.aug_word_dropout = aug_word_dropout
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = clean_text(self.texts[idx])
        toks = tokenize(text)
        if self.is_train:
            toks = word_dropout(toks, self.aug_word_dropout)

        ids = self.vocab.encode(toks)
        ids, attn = pad_truncate(ids, self.max_len, self.vocab.pad_id, self.vocab.cls_id)
        label = int(self.labels[idx])
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(label, dtype=torch.long),
        }


# ----------------------------
# Train / eval
# ----------------------------

@dataclass
class TrainConfig:
    data_path: str
    output_dir: str = "outputs"
    seed: int = 1337

    # data
    test_size: float = 0.1
    val_size: float = 0.1  # of remaining after test split
    max_len: int = 192
    vocab_min_freq: int = 2
    vocab_max_size: int = 20000

    # model
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    d_ff: int = 1024
    dropout: float = 0.1

    # training
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 0.01
    epochs: int = 10
    grad_clip: float = 1.0
    label_smoothing: float = 0.0

    # regularization / augmentation
    aug_word_dropout: float = 0.05

    # early stopping
    patience: int = 3
    min_delta: float = 1e-4

    # resume
    resume_from: Optional[str] = None


def load_config(path: str) -> TrainConfig:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    cfg_dict = yaml.safe_load(p.read_text())
    return TrainConfig(**cfg_dict)


def save_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True))


@torch.no_grad()
def run_eval(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        logits, _ = model(input_ids, attention_mask=attention_mask, return_attn=False)
        loss = criterion(logits, labels)
        total_loss += float(loss.item()) * labels.size(0)
        preds = logits.argmax(dim=-1)
        correct += int((preds == labels).sum().item())
        total += int(labels.size(0))
    return total_loss / max(total, 1), correct / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)

    # -------- data --------
    data_path = Path(cfg.data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {cfg.data_path}")

    df = pd.read_csv(data_path)
    if "review" not in df.columns or "sentiment" not in df.columns:
        raise ValueError("Expected columns: 'review' and 'sentiment'.")

    df = df.dropna(subset=["review", "sentiment"]).reset_index(drop=True)
    label_map = {"negative": 0, "positive": 1}
    if not set(df["sentiment"].unique()).issubset(set(label_map.keys())):
        raise ValueError("Sentiment values must be 'positive'/'negative'.")

    labels = df["sentiment"].map(label_map).astype(int).tolist()
    texts = df["review"].astype(str).tolist()

    # stratified splits
    x_trainval, x_test, y_trainval, y_test = train_test_split(
        texts, labels, test_size=cfg.test_size, random_state=cfg.seed, stratify=labels
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_trainval, y_trainval, test_size=cfg.val_size, random_state=cfg.seed, stratify=y_trainval
    )

    # vocab built from *train* only
    train_tokens = [tokenize(clean_text(t)) for t in x_train]
    vocab = build_vocab(train_tokens, min_freq=cfg.vocab_min_freq, max_size=cfg.vocab_max_size)

    # datasets/loaders
    train_ds = IMDbDataset(x_train, y_train, vocab, cfg.max_len, aug_word_dropout=cfg.aug_word_dropout, is_train=True)
    val_ds = IMDbDataset(x_val, y_val, vocab, cfg.max_len, aug_word_dropout=0.0, is_train=False)
    test_ds = IMDbDataset(x_test, y_test, vocab, cfg.max_len, aug_word_dropout=0.0, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    # -------- model --------
    mcfg = ModelConfig(
        vocab_size=len(vocab.itos),
        max_len=cfg.max_len,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        d_ff=cfg.d_ff,
        dropout=cfg.dropout,
        num_classes=2,
        pad_id=vocab.pad_id,
    )
    model = TransformerEncoderClassifier(mcfg).to(device)

    # loss
    if cfg.label_smoothing > 0:
        criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    start_epoch = 0
    best_val_loss = float("inf")
    best_path = out_dir / "checkpoints" / "best.pt"
    last_path = out_dir / "checkpoints" / "last.pt"

    # resume
    if cfg.resume_from:
        ckpt_path = Path(cfg.resume_from)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"resume_from checkpoint not found: {cfg.resume_from}")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optim_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_loss = float(ckpt.get("best_val_loss", best_val_loss))
        print(f"Resumed from {ckpt_path} at epoch {start_epoch} (best_val_loss={best_val_loss:.4f}).")

    # persist config + vocab
    save_json(out_dir / "train_config.json", asdict(cfg))
    save_json(out_dir / "model_config.json", asdict(mcfg))
    save_json(out_dir / "vocab.json", {"itos": vocab.itos, "pad_id": vocab.pad_id, "unk_id": vocab.unk_id, "cls_id": vocab.cls_id})

    if SummaryWriter is None:
        class _NoOpWriter:
            def add_scalar(self, *args, **kwargs):  # noqa: D401
                return None
            def close(self): 
                return None
        writer = _NoOpWriter()
    else:
        writer = SummaryWriter(log_dir=str(out_dir / "runs"))


    # early stopping
    patience_left = cfg.patience

    global_step = 0
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_total = 0
        t0 = time.time()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.epochs}")
        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels_t = batch["labels"].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(input_ids, attention_mask=attention_mask, return_attn=False)
            loss = criterion(logits, labels_t)
            loss.backward()

            if cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

            bs = labels_t.size(0)
            epoch_loss += float(loss.item()) * bs
            preds = logits.argmax(dim=-1)
            epoch_correct += int((preds == labels_t).sum().item())
            epoch_total += int(bs)

            global_step += 1
            pbar.set_postfix(loss=float(loss.item()))
            if global_step % 20 == 0:
                writer.add_scalar("train/loss_step", float(loss.item()), global_step)

        train_loss = epoch_loss / max(epoch_total, 1)
        train_acc = epoch_correct / max(epoch_total, 1)

        val_loss, val_acc = run_eval(model, val_loader, device, criterion)
        elapsed = time.time() - t0

        writer.add_scalar("train/loss_epoch", train_loss, epoch)
        writer.add_scalar("train/acc_epoch", train_acc, epoch)
        writer.add_scalar("val/loss_epoch", val_loss, epoch)
        writer.add_scalar("val/acc_epoch", val_acc, epoch)
        writer.add_scalar("time/epoch_seconds", elapsed, epoch)

        print(f"Epoch {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.3f} time={elapsed:.1f}s")

        # save last
        ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optim_state": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "model_config": asdict(mcfg),
            "train_config": asdict(cfg),
        }
        torch.save(ckpt, last_path)

        # early stopping on val_loss
        if (best_val_loss - val_loss) > cfg.min_delta:
            best_val_loss = val_loss
            patience_left = cfg.patience
            torch.save(ckpt, best_path)
            print(f"  ✓ New best checkpoint saved to {best_path} (val_loss={val_loss:.4f}).")
        else:
            patience_left -= 1
            print(f"  ↳ No improvement. Patience left: {patience_left}.")
            if patience_left <= 0:
                print("Early stopping triggered.")
                break

    # quick test evaluation with best checkpoint
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])

    test_loss, test_acc = run_eval(model, test_loader, device, criterion)
    print(f"Test: loss={test_loss:.4f} acc={test_acc:.3f}")
    save_json(out_dir / "test_summary.json", {"test_loss": test_loss, "test_acc": test_acc})


if __name__ == "__main__":
    main()
