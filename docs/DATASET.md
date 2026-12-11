# Dataset contract

The image dataset is intentionally local-only and is not committed to Git.
Place it at `dataset/` in the repository root with this layout:

```text
dataset/
├── cardboard/*.jpg
├── glass/*.jpg
├── metal/*.jpg
├── paper/*.jpg
├── plastic/*.jpg
└── trash/*.jpg
```

The v2 baseline expects the six directory names above as the class labels.
`dataset/` is ignored by Git so that image data is not accidentally committed.

## Training and benchmark split

The training scripts group files by canonical source ID before splitting. A
filename such as `aug0_item-123.jpg` is assigned to the source ID
`item-123`; all variants remain in one split. Training may use variants, while
validation and test evaluation use readable original images only. Groups
without a readable original are excluded and reported.

Train a candidate and benchmark the production inference pipeline with:

```powershell
py -3.12 scripts/train_svm.py --output-dir src/models/candidates/svm-run-1
py -3.12 benchmarks/benchmark.py --model-dir src/models/candidates/svm-run-1 --output benchmarks/results/svm-run-1.json
```

The benchmark runs the trained `SVMFrameClassifier` against source-group-held-
out originals. It records grouped accuracy, rejection rate, latency, FPS, and
environment details. Image decoding is excluded from timing. Output paths must
be new unless `--overwrite` is explicitly supplied; the frozen v1 results
cannot be overwritten.

The old 600-image manifest is retained only for reproducing historical v1
predictions. All of its images are augmented variants of v1 training sources,
so its 64.83% result is contaminated and is not an independent test score.
The local corpus itself overlaps v1 training data; a grouped score on it is a
retraining holdout, not an independent evaluation of the existing v1 model.
The dataset is not distributed with this repository, so no replacement score
is versioned here.

## Provenance and licensing status

The original repository did not record a dataset source, download URL, or
license, and the image files contain no source metadata. Do not publish,
redistribute, or state a dataset license until the original source and its
terms have been confirmed by the repository owner.

Once confirmed, replace this section with the dataset name, source URL,
license, version or download date, and any required attribution. If the data
cannot be redistributed, document repeatable download instructions instead of
adding it to Git.

## v1 data history

The `v1.0-before-enhancement` tag preserves the original tracked `data/raw`
and `data/augmented` inputs for historical reproducibility. The active v2
worktree has pre-existing deletions in that old `data/` tree; they are not part
of the v2 refactor unless explicitly staged in a future data-cleanup commit.
