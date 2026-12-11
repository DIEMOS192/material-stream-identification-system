"""Benchmark a trained SVM candidate on source-group-held-out originals.

Run from the repository root after training a candidate:
    py -3.12 scripts/train_svm.py
    py -3.12 benchmarks/benchmark.py --output benchmarks/results/v2_candidate.json
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import sklearn

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from inference import SVMFrameClassifier  # noqa: E402
from training.data import DatasetSample, load_dataset, split_by_source  # noqa: E402


def run_benchmark(
    dataset_root: Path,
    model_directory: Path,
    seed: int,
    repeats: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    samples, unreadable = load_dataset(dataset_root)
    split = split_by_source(samples, random_state=seed)
    frames: list[tuple[DatasetSample, np.ndarray]] = []
    for sample in split.test:
        frame = cv2.imread(str(sample.path))
        if frame is None:
            raise ValueError(f"Could not read held-out image: {sample.path}")
        frames.append((sample, frame))
    if not frames:
        raise ValueError("The source-grouped test split contains no readable originals.")

    classifier = SVMFrameClassifier.from_model_directory(model_directory)
    classifier.predict(frames[0][1])

    latencies_ms: list[float] = []
    predictions: list[dict[str, Any]] = []
    total_start = time.perf_counter_ns()
    for repeat in range(repeats):
        repeat_predictions: list[dict[str, Any]] = []
        for sample, frame in frames:
            frame_start = time.perf_counter_ns()
            result = classifier.predict(frame)
            latencies_ms.append((time.perf_counter_ns() - frame_start) / 1_000_000)
            prediction = "unknown" if result.rejected else result.label
            repeat_predictions.append(
                {
                    "path": sample.path.relative_to(dataset_root).as_posix(),
                    "source_id": sample.source_id,
                    "label": sample.class_name,
                    "prediction": prediction,
                    "rejected": result.rejected,
                    "decision_score": result.decision_score,
                }
            )
        if repeat == 0:
            predictions = repeat_predictions
        elif repeat_predictions != predictions:
            raise RuntimeError("The SVM produced non-deterministic predictions between repeats.")
    elapsed_ms = (time.perf_counter_ns() - total_start) / 1_000_000

    correct = sum(row["label"] == row["prediction"] for row in predictions)
    rejected_count = sum(row["rejected"] for row in predictions)
    accepted = [row for row in predictions if not row["rejected"]]
    metrics: dict[str, Any] = {
        "evaluation_scope": (
            "source-group holdout; original images only; production SVMFrameClassifier; "
            "image decoding excluded; not comparable to the contaminated v1 score"
        ),
        "seed": seed,
        "repeats": repeats,
        "source_groups": {
            "train": len(split.train_groups),
            "validation": len(split.validation_groups),
            "test": len(split.test_groups),
        },
        "frames": len(predictions),
        "unreadable_images_skipped": len(unreadable),
        "source_groups_without_readable_original": len(split.excluded_groups_without_original),
        "images_in_excluded_source_groups": split.excluded_images_without_original,
        "accuracy_rejected_as_incorrect": correct / len(predictions),
        "rejection_rate": rejected_count / len(predictions),
        "accepted_accuracy": (
            sum(row["label"] == row["prediction"] for row in accepted) / len(accepted)
            if accepted
            else None
        ),
        "fps": len(predictions) * repeats * 1_000 / elapsed_ms,
        "latency_ms": {
            "mean": float(np.mean(latencies_ms)),
            "p50": float(np.percentile(latencies_ms, 50)),
            "p95": float(np.percentile(latencies_ms, 95)),
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    return metrics, predictions


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=REPOSITORY_ROOT / "dataset")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=SOURCE_ROOT / "models" / "candidates" / "svm",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def write_results(
    metrics: dict[str, Any], predictions: list[dict[str, Any]], output: Path, overwrite: bool
) -> None:
    predictions_path = output.with_name(f"{output.stem}_predictions.csv")
    protected_paths = {
        REPOSITORY_ROOT / "benchmarks" / "results" / "v1_baseline.json",
        REPOSITORY_ROOT / "benchmarks" / "results" / "v1_baseline_predictions.csv",
    }
    if output.resolve() in protected_paths or predictions_path.resolve() in protected_paths:
        raise ValueError("The frozen v1 benchmark artifacts cannot be overwritten.")
    existing = [path for path in (output, predictions_path) if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Result file already exists; choose a new --output path or pass --overwrite: "
            + ", ".join(str(path) for path in existing)
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with predictions_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=predictions[0].keys())
        writer.writeheader()
        writer.writerows(predictions)


def main() -> None:
    arguments = parse_arguments()
    if arguments.repeats < 1:
        raise SystemExit("--repeats must be at least 1.")
    if not arguments.model_dir.is_dir():
        raise FileNotFoundError(
            f"Model directory not found: {arguments.model_dir}. " "Train an SVM candidate first."
        )

    metrics, predictions = run_benchmark(
        arguments.dataset, arguments.model_dir, arguments.seed, arguments.repeats
    )
    write_results(metrics, predictions, arguments.output, arguments.overwrite)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
