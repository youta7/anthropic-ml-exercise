# Part 1 Report — Transformer Sentiment Classifier (IMDb)

## Summary
This project implements a **custom encoder-only Transformer** for **binary sentiment classification** on an IMDb-style dataset (`imdb_review.csv`).  
The implementation includes a full training loop with **validation + early stopping**, **checkpointing + resume**, **TensorBoard-compatible logging (optional)**, and **attention weight extraction + visualization**.

Repository layout (as requested):
```
anthropic-ml-exercise/
├── requirements.txt
├── imdb_review.csv
└── part1_implementation/
   ├── model.py
   ├── train.py
   ├── evaluate.py
   ├── config.yaml
   └── report.md
```

---

## Model design
**Architecture (Encoder-only Transformer):**
- Token embedding + learned positional embedding
- `N` stacked encoder blocks:
  - Pre-norm multi-head self-attention + residual
  - Pre-norm feed-forward MLP (GELU) + residual
- Classification head on the **[CLS] token** representation

**Interpretability:**
- Each encoder block can return attention weights `(B, H, T, T)`.
- `evaluate.py` renders a heatmap for a selected (layer, head) into `attention_heatmap.png`.

---

## Data pipeline
- Input cleaning removes common HTML breaks/tags (IMDb format).
- Tokenization uses a lightweight regex-based tokenizer (fast + deterministic).
- Vocabulary is built **only from the training split** (to avoid leakage) with:
  - `<pad>`, `<unk>`, `<cls>` special tokens
  - min frequency + max vocab size
- Sequence handling:
  - Prepend `<cls>`
  - Pad / truncate to `max_len`
  - `attention_mask` prevents attending to padding tokens

---

## Training infrastructure
Implemented in `train.py`:
- Stratified split into **train / val / test**
- AdamW optimizer (weight decay)
- Gradient clipping
- Early stopping on validation loss (patience + min_delta)
- Checkpointing:
  - `outputs/checkpoints/best.pt` (best validation loss)
  - `outputs/checkpoints/last.pt` (latest epoch)
- Resume training via `resume_from` in `config.yaml`
- Logging:
  - If TensorBoard is installed, scalars are written under `outputs/runs/`
  - If not installed, logging becomes a no-op (code still runs)

---

## Evaluation
Implemented in `evaluate.py`:
- Metrics: accuracy, precision, recall, F1
- Confusion matrix PNG
- Error analysis: top confident mistakes with text snippets
- Edge-case behavior: negations, hedges, sarcasm-style phrasing, mixed sentiment

---

## Ablation study (one training choice)
Ablation suggestion (easy to reproduce):
1. Run baseline with `aug_word_dropout: 0.05`
2. Re-run with `aug_word_dropout: 0.0`

Compare:
- validation loss / accuracy curves
- test F1

Rationale: word dropout acts like textual “noise injection” regularization. On small datasets it can reduce overfitting; on larger datasets it may slightly hurt if too aggressive.

---

## Results (demo checkpoint vs. full training)
This repo includes a **small “demo” checkpoint** saved at:
- `part1_implementation/outputs_demo/checkpoints/best.pt`

It is trained for **1 optimization step on 128 examples** (to keep the included artifact lightweight and fast to generate in constrained environments).  
For real results, run full training locally using `config.yaml` (10 epochs with early stopping).

Expected improvements when running full training:
- Higher accuracy/F1 (demo checkpoint is not meant to be strong)
- More meaningful attention heatmaps and error analysis patterns

---

## Potential improvements
- Use a pretrained encoder (e.g., DistilBERT) and compare against the custom model
- Better tokenizer (BPE/WordPiece) + subword vocab
- Learning rate scheduler + warmup
- Class-balanced sampling if dataset becomes skewed
- Attention rollout / integrated gradients for stronger explanations than raw attention

---

## Reproduction
From repo root:
```bash
pip install -r requirements.txt
cd part1_implementation

# train
python train.py --config config.yaml

# evaluate best checkpoint
python evaluate.py \
  --data ../imdb_review.csv \
  --checkpoint outputs/checkpoints/best.pt \
  --output_dir eval_outputs
```
