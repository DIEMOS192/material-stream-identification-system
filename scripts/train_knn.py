#!/usr/bin/env py -3.12
"""Reproducible KNN training script.

Trains KNN with Manhattan distance and rejection mechanism using the canonical dataset/
and saves artifacts to src/models/saved_models/.

Usage:
    py -3.12 scripts/train_knn.py

Environment:
    Python 3.12 with dependencies from pyproject.toml
    Random seeds fixed to 42 for reproducibility.
"""

from __future__ import annotations

import datetime
import random
import sys
from pathlib import Path

import joblib as jl
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import Normalizer

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from preprocessing.feature_extraction import FeatureExtractor  # noqa: E402


def extract_features_from_dataset(
    dataset_root: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Extract HSV histogram + HOG features from dataset/ images.

    Returns:
        X: Feature matrix (n_samples, 3780)
        y: Labels (n_samples,)
        label_map: {class_name: label_id}
    """
    extractor = FeatureExtractor()
    CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")

    X_list = []
    y_list = []
    label_map = {name: i for i, name in enumerate(CLASSES)}

    for class_name in CLASSES:
        class_dir = dataset_root / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")

        for img_path in sorted(class_dir.glob("*.jpg")):
            image = cv2.imread(str(img_path))
            if image is None:
                continue

            # Resize to 64x64 (matching inference pipeline)
            image = cv2.resize(image, (64, 64))

            # Extract features matching production pipeline
            histogram = extractor.extract_color_histogram(image)
            histogram = histogram / np.linalg.norm(histogram)
            hog_features = extractor.extract_hog(image)
            hog_features = hog_features / np.linalg.norm(hog_features)
            feature_vector = np.concatenate((histogram, hog_features))
            feature_vector = feature_vector / np.sqrt(2.0)  # fused norm

            X_list.append(feature_vector)
            y_list.append(label_map[class_name])

    return np.array(X_list), np.array(y_list), label_map


def main() -> None:
    # Reproducibility
    random.seed(42)
    np.random.seed(42)

    # Paths
    dataset_root = REPO_ROOT / "dataset"
    cache_dir = SRC_ROOT / "data" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    saved_models_dir = SRC_ROOT / "models" / "saved_models"
    saved_models_dir.mkdir(parents=True, exist_ok=True)

    X_cached = cache_dir / "X_knn.npy"
    y_cached = cache_dir / "y_knn.npy"
    label_map_cached = cache_dir / "knn_label_map.joblib"

    # Load or extract features
    if X_cached.exists() and y_cached.exists() and label_map_cached.exists():
        print("Loading cached features...")
        X = np.load(X_cached)
        y = np.load(y_cached)
        label_map = jl.load(label_map_cached)
    else:
        print("Extracting features from dataset/...")
        X, y, label_map = extract_features_from_dataset(dataset_root)
        np.save(X_cached, X)
        np.save(y_cached, y)
        jl.dump(label_map, label_map_cached)
        print(f"Extracted {len(X)} samples, feature dim: {X.shape[1]}")

    # Split: 64% train, 16% val, 20% test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
    )

    # Preprocessing pipeline (Normalizer only for KNN)
    norm = Normalizer()
    X_train = norm.fit_transform(X_train)
    X_val = norm.transform(X_val)
    X_test = norm.transform(X_test)

    # Save normalizer and label map
    jl.dump(norm, saved_models_dir / "knn_normalizer.joblib")
    jl.dump(label_map, saved_models_dir / "knn_label_map.joblib")

    K_values = [1, 3, 4, 5, 7, 9]
    best_k = 1
    best_accuracy = 0.0

    # Logging
    results_dir = REPO_ROOT / "results"
    accuracy_folder = results_dir / "accuracy-plots"
    confusion_folder = results_dir / "confusion-matrices"
    classification_folder = results_dir / "classification-reports"
    accuracy_folder.mkdir(parents=True, exist_ok=True)
    confusion_folder.mkdir(parents=True, exist_ok=True)
    classification_folder.mkdir(parents=True, exist_ok=True)

    logs_file = results_dir / "logs.txt"
    accuracy_file = accuracy_folder / "knn_accuracies.csv"

    with open(logs_file, "a") as log_file:
        log_file.write("Algorithm: K-Nearest Neighbors (Distance-Based Rejection)\n")
        log_file.write("K-collection: " + str(set(K_values)) + "\n")
        log_file.write(f"\n=== Run at {datetime.datetime.now()} ===\n")
        log_file.write("Changes/Approach: Manhattan distance rejection with validation threshold\n")
        log_file.write(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}\n")
        log_file.write("K collection results:\n")

    with open(classification_folder / "knn_classification_report.txt", "a") as class_file:
        class_file.write(f"\n=== Run at {datetime.datetime.now()} ===\n")
        class_file.write("Distance-based rejection mechanism (for negative class detection)\n")

    with open(accuracy_file, "w", newline="") as f:
        f.write("Timestamp,K,Overall_Acc,Rejection_Rate,Kept_Acc,Threshold\n")

    for k in K_values:
        knn_model = KNeighborsClassifier(n_neighbors=k, metric="manhattan", weights="distance")
        knn_model.fit(X_train, y_train)

        val_distances, _ = knn_model.kneighbors(X_val)
        val_mean_distances = np.array([np.mean(dist) for dist in val_distances])

        thresholds = np.percentile(val_mean_distances, [50, 60, 70, 75, 80, 85, 90, 95])
        best_threshold = None
        best_val_score = 0.0

        y_val_pred = knn_model.predict(X_val)

        for threshold in thresholds:
            is_rejected = np.array([val > threshold for val in val_mean_distances])
            is_kept = ~is_rejected

            if not np.any(is_kept):
                continue

            y_val_kept = y_val[is_kept]
            y_val_pred_kept = y_val_pred[is_kept]

            kept_acc = accuracy_score(y_val_kept, y_val_pred_kept)
            rejection_rate = np.mean(is_rejected)

            if rejection_rate < 0.2:
                score = kept_acc
            else:
                score = kept_acc * (1 - rejection_rate * 0.5)

            if score > best_val_score:
                best_val_score = score
                best_threshold = threshold

        if best_threshold is None:
            best_threshold = np.percentile(val_mean_distances, 90)

        test_distances, _ = knn_model.kneighbors(X_test)
        test_mean_distances = np.array([np.mean(dist) for dist in test_distances])

        test_is_kept = np.array([val <= best_threshold for val in test_mean_distances])

        y_pred = knn_model.predict(X_test)
        overall_accuracy = accuracy_score(y_test, y_pred)
        rejection_rate = 1 - np.mean(test_is_kept)

        if np.any(test_is_kept):
            y_test_kept = y_test[test_is_kept]
            y_pred_kept = y_pred[test_is_kept]
            kept_accuracy = accuracy_score(y_test_kept, y_pred_kept)
        else:
            kept_accuracy = 0.0

        # Save model and rejection threshold
        jl.dump(knn_model, saved_models_dir / f"knn_model_k{k}.joblib")
        jl.dump(best_threshold, saved_models_dir / f"knn_rejection_threshold_k{k}.joblib")

        conf_matrix = confusion_matrix(y_test, y_pred)

        # Save detailed results
        cm_file = confusion_folder / f"confusion_matrix_k{k}.txt"
        with open(cm_file, "w") as f:
            f.write(f"{datetime.datetime.now()} - K={k}\n")
            f.write(f"Confusion Matrix:\n{conf_matrix}\n\n")
            f.write(f"Overall Accuracy: {overall_accuracy:.4f}\n")
            f.write(f"Rejection Rate: {rejection_rate:.2%}\n")
            f.write(f"Accuracy on Kept Samples: {kept_accuracy:.4f}\n")
            f.write(f"Rejection Threshold (mean manhattan distance): {best_threshold:.4f}\n")

        with open(accuracy_file, "a") as f:
            f.write(
                f"{datetime.datetime.now()},{k},{overall_accuracy:.4f},{rejection_rate:.4f},{kept_accuracy:.4f},{best_threshold:.4f}\n"
            )

        with open(logs_file, "a") as log_file:
            log_file.write(
                f"K={k}: Acc={overall_accuracy:.4f}, Reject={rejection_rate:.2%}, Kept_Acc={kept_accuracy:.4f}, Threshold={best_threshold:.4f}\n"
            )

        print(
            f"K={k}: Acc={overall_accuracy:.4f}, Reject={rejection_rate:.2%}, Kept_Acc={kept_accuracy:.4f}, Threshold={best_threshold:.4f}"
        )

        if overall_accuracy > best_accuracy:
            best_k = k
            best_accuracy = overall_accuracy

    print(f"\nBest K: {best_k} with Accuracy: {best_accuracy:.4f}")
    with open(logs_file, "a") as log_file:
        log_file.write(
            f"{datetime.datetime.now()} - Best K={best_k}, Accuracy={best_accuracy:.4f}\n"
        )

    print("Training complete.")


if __name__ == "__main__":
    import cv2  # lazy import for script startup speed

    main()
