#!/usr/bin/env py -3.12
"""Train KNN models using a deterministic source-group split of dataset/."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import Normalizer

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from training.data import (  # noqa: E402
    CLASS_NAMES,
    DatasetSplit,
    extract_features,
    load_dataset,
    split_by_source,
)


def select_validation_threshold(
    model: KNeighborsClassifier, features: np.ndarray, labels: np.ndarray
) -> tuple[float, float]:
    distances, _ = model.kneighbors(features)
    mean_distances = np.mean(distances, axis=1)
    predictions = model.predict(features)
    best_threshold: float | None = None
    best_score = -1.0

    for percentile in (50, 60, 70, 75, 80, 85, 90, 95):
        threshold = float(np.percentile(mean_distances, percentile))
        rejected = mean_distances > threshold
        kept = ~rejected
        if not np.any(kept):
            continue

        kept_accuracy = float(accuracy_score(labels[kept], predictions[kept]))
        rejection_rate = float(np.mean(rejected))
        score = (
            kept_accuracy if rejection_rate < 0.2 else kept_accuracy * (1.0 - rejection_rate * 0.5)
        )
        if score > best_score:
            best_threshold = threshold
            best_score = score

    if best_threshold is None:
        raise ValueError("Could not select a KNN rejection threshold from validation data.")
    return best_threshold, best_score


def evaluate(
    model: KNeighborsClassifier,
    features: np.ndarray,
    labels: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    distances, _ = model.kneighbors(features)
    rejected = np.mean(distances, axis=1) > threshold
    predictions = model.predict(features)
    predictions_with_rejection = predictions.copy()
    predictions_with_rejection[rejected] = -1
    kept = ~rejected

    return {
        "accuracy_rejected_as_incorrect": float(accuracy_score(labels, predictions_with_rejection)),
        "accepted_accuracy": (
            float(accuracy_score(labels[kept], predictions[kept])) if np.any(kept) else None
        ),
        "rejection_rate": float(np.mean(rejected)),
        "accepted_samples": int(np.count_nonzero(kept)),
        "classification_report_accepted": classification_report(
            labels[kept],
            predictions[kept],
            labels=list(range(len(CLASS_NAMES))),
            target_names=list(CLASS_NAMES),
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix_accepted": confusion_matrix(
            labels[kept],
            predictions[kept],
            labels=list(range(len(CLASS_NAMES))),
        ).tolist(),
    }


def split_summary(split: DatasetSplit) -> dict[str, int | str]:
    return {
        "strategy": "stratified source-group split; held-out evaluation uses originals only",
        "train_source_groups": len(split.train_groups),
        "validation_source_groups": len(split.validation_groups),
        "test_source_groups": len(split.test_groups),
        "source_groups_without_readable_original": len(split.excluded_groups_without_original),
        "images_in_excluded_source_groups": split.excluded_images_without_original,
        "train_images": len(split.train),
        "validation_images": len(split.validation),
        "test_images": len(split.test),
    }


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=REPOSITORY_ROOT / "dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SOURCE_ROOT / "models" / "candidates" / "knn",
        help="New or empty directory; existing model artifacts are never overwritten.",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    output_dir: Path = arguments.output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(
            f"Output directory is not empty: {output_dir}. "
            "Choose a new --output-dir so existing models remain untouched."
        )

    samples, unreadable = load_dataset(arguments.dataset)
    if unreadable:
        print(f"Skipped {len(unreadable)} unreadable image(s); " f"first path: {unreadable[0]}")
    split = split_by_source(samples, random_state=arguments.seed)
    X_train, y_train = extract_features(split.train)
    X_validation, y_validation = extract_features(split.validation)
    X_test, y_test = extract_features(split.test)

    normalizer = Normalizer()
    X_train = normalizer.fit_transform(X_train)
    X_validation = normalizer.transform(X_validation)
    X_test = normalizer.transform(X_test)

    best_model: KNeighborsClassifier | None = None
    best_k: int | None = None
    best_threshold: float | None = None
    best_score = -1.0
    validation_candidates: list[dict[str, float | int]] = []
    for k in (1, 3, 4, 5, 7, 9):
        model = KNeighborsClassifier(n_neighbors=k, metric="manhattan", weights="distance")
        model.fit(X_train, y_train)
        threshold, score = select_validation_threshold(model, X_validation, y_validation)
        validation_candidates.append({"k": k, "score": score, "threshold": threshold})
        if score > best_score:
            best_model = model
            best_k = k
            best_threshold = threshold
            best_score = score

    if best_model is None or best_k is None or best_threshold is None:
        raise ValueError("Could not select a KNN model from validation data.")

    test_metrics = evaluate(best_model, X_test, y_test, best_threshold)
    label_map = {name: index for index, name in enumerate(CLASS_NAMES)}
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, output_dir / "knn_model.joblib")
    joblib.dump(normalizer, output_dir / "knn_normalizer.joblib")
    joblib.dump(best_threshold, output_dir / "knn_rejection_threshold.joblib")
    joblib.dump(label_map, output_dir / "knn_label_map.joblib")

    report: dict[str, Any] = {
        "model": "KNeighborsClassifier, Manhattan distance",
        "seed": arguments.seed,
        "unreadable_images_skipped": len(unreadable),
        "split": split_summary(split),
        "validation_candidates": validation_candidates,
        "selected_k": best_k,
        "validation_score": best_score,
        "rejection_threshold": best_threshold,
        "test": test_metrics,
    }
    (output_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    print(f"Candidate model artifacts saved to {output_dir}")


if __name__ == "__main__":
    main()
