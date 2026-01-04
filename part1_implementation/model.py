"""
Transformer model for sentiment classification with attention weight extraction.

This file intentionally contains *only* model code (no data / training logic)
to keep the project modular and testable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int
    max_len: int
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    d_ff: int = 1024
    dropout: float = 0.1
    num_classes: int = 2
    pad_id: int = 0


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention that can return attention weights."""
    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: (B, T, D)
            attn_mask: optional boolean mask (B, 1, 1, T) where True means "keep"
            return_attn: if True, return attention weights (B, H, T, T)
        """
        b, t, d = x.shape
        qkv = self.qkv(x)  # (B, T, 3D)
        q, k, v = qkv.chunk(3, dim=-1)
        # (B, H, T, Dh)
        q = q.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.d_head).transpose(1, 2)

        # scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_head ** 0.5)  # (B, H, T, T)

        if attn_mask is not None:
            # attn_mask: True keep, False mask out
            scores = scores.masked_fill(~attn_mask, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v)  # (B, H, T, Dh)
        out = out.transpose(1, 2).contiguous().view(b, t, d)  # (B, T, D)
        out = self.proj(out)
        out = self.proj_drop(out)

        return out, attn if return_attn else None


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model=d_model, n_heads=n_heads, dropout=dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model=d_model, d_ff=d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = self.ln1(x)
        attn_out, attn = self.attn(h, attn_mask=attn_mask, return_attn=return_attn)
        x = x + attn_out
        x = x + self.ff(self.ln2(x))
        return x, attn


class TransformerEncoderClassifier(nn.Module):
    """
    Encoder-only transformer for text classification.

    Uses a [CLS] token representation for pooling.
    """
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([
            EncoderBlock(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                d_ff=cfg.d_ff,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.n_layers)
        ])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.classifier = nn.Linear(cfg.d_model, cfg.num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """
        Args:
            input_ids: (B, T) long
            attention_mask: (B, T) with 1 for tokens to keep, 0 for pad
            return_attn: if True, also return per-layer attention weights
        Returns:
            logits: (B, C)
            attn_weights: optional list of (B, H, T, T), one per layer
        """
        if input_ids.dim() != 2:
            raise ValueError("input_ids must have shape (batch, seq_len).")
        b, t = input_ids.shape
        if t > self.cfg.max_len:
            raise ValueError(f"Sequence length {t} exceeds max_len {self.cfg.max_len}.")

        pos = torch.arange(t, device=input_ids.device).unsqueeze(0).expand(b, t)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        x = self.drop(x)

        attn_mask_4d = None
        if attention_mask is not None:
            if attention_mask.shape != (b, t):
                raise ValueError("attention_mask must have shape (batch, seq_len).")
            # (B, 1, 1, T) for broadcasting
            attn_mask_4d = attention_mask[:, None, None, :].bool()

        attn_list: List[torch.Tensor] = []
        for blk in self.blocks:
            x, attn = blk(x, attn_mask=attn_mask_4d, return_attn=return_attn)
            if return_attn and attn is not None:
                attn_list.append(attn)

        x = self.ln_f(x)
        cls_repr = x[:, 0]  # [CLS]
        logits = self.classifier(cls_repr)
        return logits, attn_list if return_attn else None
