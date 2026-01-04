# anthropic-ml-exercise (Part 1)

Transformer-based sentiment classifier with:
- Custom Transformer encoder
- Early stopping + checkpoints + resume
- Optional TensorBoard logging
- Attention visualization + error analysis

## Setup
```bash
pip install -r requirements.txt
```

## Data
Place `imdb_review.csv` at repo root with columns:
- `review` (text)
- `sentiment` (`positive` / `negative`)

## Train
```bash
cd part1_implementation
python train.py --config config.yaml
```

Outputs are written to `part1_implementation/outputs/`.

## Evaluate + Attention Visualization
```bash
python evaluate.py --data ./imdb_review.csv --checkpoint outputs/checkpoints/best.pt --output_dir eval_outputs
```

Artifacts:
- `metrics.json`
- `classification_report.txt`
- `confusion_matrix.png`
- `attention_heatmap.png`
- `error_analysis.txt`
- `edge_cases.txt`

