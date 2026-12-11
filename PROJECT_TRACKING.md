# v2 Enhancement Tracking

This file is the persistent handoff log for the portfolio-grade v2 upgrade.
Update it after each completed step and commit it with the related work.

## Project identity

- Repository: `https://github.com/DIEMOS192/material-stream-identification-system`
- Purpose: classify material from a live camera feed using HSV color-histogram
  and HOG features with a rejection-capable SVM model.
- History: this was a university team project completed before graduation; it
  was not a graduation/capstone project. The repository owner created the repo
  and wrote almost all of the code. The v2 README must credit teammates and
  describe v2 as extended and optimized after graduation, without implying the
  original was a graduation project.

## Git state and milestones

- Baseline tag: `v1.0-before-enhancement` at `c1bd7b69f8a43080f0cc4aa16f1347867d3aec0d`
- Active branch: `v2-refactor`
- First v2 commit: `158dda8 add v1 baseline benchmark`
- Do not rewrite history or work directly on `main`.
- The worktree already contained substantial user changes before v2 began:
  2,401 deleted tracked files under `data/`, nine modified files, and an
  untracked prediction workbook. These must not be staged, reverted, or
  committed accidentally. In particular, do not blindly commit the `data/`
  deletions.

## Completed work

### Audit (2026-11-24)

- Audited the source layout, training scripts, webcam application, saved model
  artifacts, requirements, documentation, and Git status.
- Found no test suite, CI workflow, project/package configuration, license, or
  useful README (the current README was empty).
- Confirmed duplicated feature/augmentation logic, tracked editor temporary
  files, `sys.path` manipulation, hard-coded paths/settings, and unpinned
  dependencies.
- Confirmed that `src/test.py` is an original TA final-assessment entry point,
  not arbitrary duplicate code. In v2, preserve its behavior/compatibility and
  extract shared internals rather than deleting it outright.

### Environment discovery

- The current supported runtime is Python 3.12, installed in the local
  `.venv/` environment. Install runtime and development dependencies with
  `python -m pip install -e ".[dev]"`.
- The pinned project dependencies install from wheels under Python 3.12. A
  clean Python 3.14 environment could not build the pinned `scikit-image`
  dependency, so 3.14 is not currently a supported runtime.
- The historical benchmark measurements below were captured under Python 3.14;
  their recorded environment remains part of the reproducibility artifacts.

### Baseline benchmark

- Added [benchmark script](benchmarks/benchmark.py), a fixed evaluation
  [manifest](benchmarks/fixtures/v1_eval_manifest.csv), saved
  [metrics](benchmarks/results/v1_baseline.json), and a per-image prediction
  [oracle](benchmarks/results/v1_baseline_predictions.csv).
- The local `dataset/` directory has the six expected classes and 5,690 JPEGs.
  It is a superset of the v1 raw training set: all 1,960 images tracked under
  `v1.0-before-enhancement:data/raw` are present there.
- The original TA test set (`data/testset-C`) was not committed. To prevent
  training-data leakage, the benchmark deterministically selects 100 images
  per class from the 3,730 images not present in v1 `data/raw`.
- Measurements describe the in-memory webcam-style pipeline; disk decoding is
  explicitly excluded from FPS and per-frame latency.

| Baseline metric | Value |
| --- | ---: |
| Frames | 600 (100/class) |
| Accuracy | 64.83% |
| Rejection rate | 20.00% |
| FPS | 96.14 |
| Mean total latency | 10.40 ms |
| p95 total latency | 15.42 ms |

- These figures are the only accepted v1-v2 comparison baseline. Historical
  report figures are not directly comparable because their TA evaluation split
  was never committed or documented.
- Candidate re-run command:
  `py -3.12 benchmarks/benchmark.py --profile --output benchmarks/results/<candidate>.json`
- The `--profile` switch writes an ignored `.prof` file. The versioned JSON and
  CSV files are the durable benchmark record.

### Dataset consistency documentation

- Added `docs/DATASET.md` to define `dataset/` as the local-only six-class
  layout expected by the v2 baseline, document the benchmark split, and prevent
  accidental data commits.
- No dataset source, provider URL, or license was recoverable from the tracked
  files or JPEG metadata. This is explicitly a provenance gap, not an inferred
  claim; the owner must supply it before public redistribution or licensing.
- The v1 tag preserves the historical raw/augmented data. The current v2
  branch deliberately leaves the pre-existing deletion state unstaged until a
  dedicated data-cleanup decision is made.

### Measured profile findings

`cProfile` on the baseline run recorded 7.051 seconds across 600 frames plus a
warm-up. The largest cumulative costs in the frame pipeline were:

1. SVM `decision_function`: about 2.335 s.
2. SVM `predict` for non-rejected frames: about 1.811 s.
3. HOG extraction: about 0.945 s.
4. Image decoding: about 0.553 s; excluded from the reported in-memory timing.

Therefore, optimize and verify the duplicate SVM scoring/prediction path before
spending time on minor Python-loop cleanup. Every optimization must preserve
the per-image labels in the baseline oracle and re-run the benchmark.

#### Rejected inference experiments

- Selecting `model.classes_[argmax(decision_function)]` instead of calling
  `SVC.predict` was tested across all 600 frozen frames. It changed 2 labels,
  so it is not behavior-preserving and must not be used.
- Replacing the fitted `StandardScaler` and `Normalizer` calls with direct
  NumPy arithmetic produced no label mismatches, but measured 7.603 ms/frame
  against 7.509 ms/frame for the fitted transformers (0.9876x speed). It is
  slower and was rejected.

### Parity guard

- Added deterministic feature tests and a local SVM integration parity test in
  `tests/`, plus `pytest.ini` for future pytest/CI collection.
- The integration test replays every image in the frozen 600-image manifest
  through the v1 webcam decision path and compares it with the saved oracle.
- Verification command run successfully:
  `py -3.12 -m pytest tests/ -v`.
  Result: 4 tests passed, including all 600 output checks.
- The tests use `unittest` so they can run without installing extra global
  tools; pytest will collect the same tests once it is added to the pinned
  development dependencies and CI environment.

### Deployed-pipeline refactor

- Added `src/inference/pipeline.py` with typed `MaterialPrediction` and
  `SVMFrameClassifier` objects. The classifier loads serialized artifacts once,
  constructs the inverse label map once, and owns the single-frame feature,
  rejection, and label-decoding path.
- Refactored `src/app/app.py` to delegate to this pipeline. The original TA
  batch-assessment script remains untouched because it is a separate legacy
  entry point with its own output contract.
- Changed the parity integration test to invoke the production classifier
  rather than a copied test implementation. All 600 frozen labels still match.
- Protected `benchmarks/results/v1_baseline.json` from accidental replacement.
  New candidate runs must supply `--output`; measured candidate timings are not
  committed as v1-v2 gains unless they correspond to an actual change.
- A post-refactor check reported 109.91 FPS but is not a valid improvement
  claim because the benchmark itself still exercises the frozen v1 path and
  Windows timing varied between otherwise identical runs.

## Current constraints and decisions

- Preserve behavior. Before and after every optimization, compare outputs with
  `benchmarks/results/v1_baseline_predictions.csv` and record a fresh
  benchmark. Never claim unmeasured speedups.
- Keep commits small and scoped (for example, `vectorize preprocessing`,
  `batch inference`, or `add benchmark script`).
- Do not add ONNX Runtime, TorchScript, quantization, threaded capture, or
  batching unless the measured profile and latency trade-offs justify it.
- Licensing is important before public release but does not block technical
  baseline work. Choose a license only after confirming the owner has authority
  to license all teammate contributions and the dataset terms permit it.
- Build the polished README after reproducible results exist; its benchmark
  table must use the saved same-machine v1/v2 runs.

## Next work, in order

1. Confirm the local parity tests pass against the frozen 600-image oracle.
2. Implement only the highest-confidence measured inference optimization, then
   compare its output oracle and rerun the benchmark before committing.
3. Continue with package layout, configuration, pinned dependencies, training
   reproducibility, pytest/CI, and README/licensing as planned.

## Resume checklist

1. Run `git branch --show-current` and confirm `v2-refactor`.
2. Review `git status --short` before staging anything; the pre-existing dirty
   changes are intentional user state until explicitly resolved.
3. Run `py -3.12 benchmarks/benchmark.py --profile --output
   benchmarks/results/<candidate>.json` before changing pipeline behavior.
4. Read this file and the latest commit before starting the next task.
