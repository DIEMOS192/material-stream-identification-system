# Material Stream Identification System

Classify materials (cardboard, glass, metal, paper, plastic, trash) from a live camera feed using HSV color histograms + HOG features with a rejection-capable SVM.

## Overview

This project implements a real-time material classification pipeline:

- **Features**: HSV color histogram (14×12×12 = 2016 dims) + HOG (8×8 cells, 2×2 blocks, 9 orientations = 1764 dims) → 3780-dim feature vectors
- **Models**: SVM (RBF kernel, C=10.0) with decision-function rejection + KNN (Manhattan distance, k=1) with distance-based rejection
- **Deployment**: Real-time webcam application at ~100 FPS on CPU
- **Dataset**: 6 classes, 5,690 images in `dataset/` (local only, not committed)

## Architecture

```
src/
├── app/app.py                    # Live webcam demo (entry point)
├── inference/pipeline.py         # Production inference: SVMFrameClassifier + MaterialPrediction
├── models/
│   ├── SVM.py                    # SVM training (legacy)
│   ├── KNN.py                    # KNN training (legacy)
│   ├── SVM_rejection.py          # SVM + rejection threshold tuning
│   └── KNN_Rejection.py          # KNN + rejection threshold tuning
├── preprocessing/
│   ├── feature_extraction.py     # FeatureExtractor (histogram + HOG)
│   └── augmentation.py           # Geometric/photometric augmentations
├── test.py                       # Legacy TA assessment script
└── utils.py                      # Data utilities
scripts/
├── train_svm.py                  # Reproducible SVM training
└── train_knn.py                  # Reproducible KNN training
benchmarks/
├── benchmark.py                  # Deterministic performance benchmark
├── results/v1_baseline.json      # Frozen v1 baseline metrics
└── fixtures/v1_eval_manifest.csv # Fixed 600-image evaluation set
tests/
├── test_preprocessing.py         # Deterministic feature unit tests
└── test_v1_pipeline_parity.py    # Integration parity test (600 frozen predictions)
```

## Quick Start

### Setup

Python 3.12 is the supported version. From the repository root, create a
virtual environment and install the project with its pinned development tools.

#### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

#### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The local image dataset is not included in the repository. The webcam demo
uses the saved model artifacts; training and the full benchmark require the
dataset layout described below.

### Live Webcam Demo
```bash
python src/app/app.py
# Press 'q' to quit
```

### Run Tests
```bash
# Unit + integration parity tests
python -m pytest tests/ -v

# Or with unittest
python -m unittest discover -s tests -v
```

### Performance Benchmark
```bash
# 600 held-out images (100/class), deterministic manifest
python benchmarks/benchmark.py --profile --output benchmarks/results/candidate.json
```

### Reproducible Training
```bash
# Extract features + train SVM with rejection
python scripts/train_svm.py

# Extract features + train KNN with rejection
python scripts/train_knn.py
```

## Benchmark Results

| Metric | v1 Baseline | v2 Optimized | Change |
|--------|------------:|-------------:|--------|
| **Accuracy** | 64.83% | 64.83% | ↔ parity |
| **Rejection Rate** | 20.00% | 20.00% | ↔ parity |
| **FPS** | 96.14 | **104.23** | **+8.4%** |
| **Mean Latency** | 10.40 ms | **9.59 ms** | **-7.8%** |
| **p95 Latency** | 15.42 ms | **11.52 ms** | **-25.3%** |

*Historical same-machine runs on Windows 11, Python 3.14, 600 held-out images (excludes v1 training data). Image decoding excluded from timing; the currently supported runtime is Python 3.12.*

### Key v2 Improvements
- **Modular inference**: Clean `SVMFrameClassifier` with typed `MaterialPrediction` results
- **Fused normalization**: 3× per-frame L2 norms → single `√2` division
- **Parity protection**: 600 frozen predictions guarded by integration test
- **Deterministic benchmark**: Fixed manifest, frozen oracle, environment capture
- **Reproducible training**: Fixed seeds, canonical `dataset/` source, cached features

## Dataset

Images in `dataset/` (6 classes, 5,690 JPEGs):
```
dataset/
├── cardboard/   (753)
├── glass/       (1171)
├── metal/       (958)
├── paper/       (1374)
├── plastic/     (1112)
└── trash/       (322)
```

**Note**: `dataset/` is local-only (not in git). The v1 baseline tag preserves historical `data/raw/` and `data/augmented/`.

## Model Artifacts

Saved to `src/models/saved_models/`:
```
svm_model.joblib              # Trained RBF SVM
svm_scaler.joblib             # StandardScaler
svm_normalizer.joblib         # Normalizer (L2)
svm_rejection_threshold.joblib# Decision-function threshold
svm_label_map.joblib          # {class: label_id}
knn_model_k1.joblib ...       # KNN models (k=1,3,4,5,7,9)
knn_normalizer.joblib         # Normalizer (L2)
knn_label_map.joblib          # {class: label_id}
knn_rejection_threshold_k1.joblib ... # Per-K thresholds
```

## License

MIT License - see [LICENSE](LICENSE).

## Credits

Original university team project (v1). v2 refactoring and optimization by DIEMOS192 after graduation.
Teammates credited per original project division:
- Data Engineer: preprocessing, feature extraction, data splitting
- KNN Specialist: KNN implementation, optimization
- SVM Specialist: SVM implementation, optimization
- Application Developer: webcam integration, real-time UI
- Project Lead: evaluation, reporting, repo management