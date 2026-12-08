# ChessVision

A chess piece classifier (PCA + K-NN) that started as a university assignment and is being extended into a real-photo computer-vision pipeline.

## Origin

This began as the COM2004/3004 "Chessboard Diagram" assignment: given pre-cropped, synthetically rendered images of a chessboard, classify the piece (or empty square) on each of the 64 squares. The original submission is preserved in the git history; everything built on top of it is incremental, real work, not a rewrite.

Baseline performance on the assignment's dev set (see [report.txt](report.txt)):

| Data      | Squares correct | Boards correct |
|-----------|------------------|-----------------|
| Clean     | 97.9%            | 97.9%           |
| Noisy     | 93.6%            | 93.6%           |

## How it works

- `system.py` — PCA-based dimensionality reduction (`reduce_dimensions`) and a K-nearest-neighbours classifier (`classify`).
- `train.py` — trains a model from `data/boards.train.json` and the images in `data/clean/` / `data/noisy/`, saving it as a gzipped JSON model.
- `evaluate.py` — loads a trained model and reports square/board classification accuracy against `data/boards.dev.json`.
- `utils/utils.py` — image loading and slicing of a full board image into 64 individual squares.

## Setup

```bash
pip install -e ".[dev]"
```

## Usage

```bash
python3 train.py
python3 evaluate.py
```

## Status

Currently in progress: adding tests/CI and fixing a couple of correctness/performance issues in the original PCA/K-NN code (Phase 0), followed by a computer-vision pipeline that detects and warps photos of a real, physical chessboard so the classifier can run on them instead of only the synthetic dataset (Phase B).

**Planned but not yet built:** rigorous ML benchmarking (cross-validated hyperparameter search, confusion matrices, comparison against other classifiers) and an interactive demo app.

## License

MIT — see [LICENSE](LICENSE).
