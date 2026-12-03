#!/usr/bin/env py -3.14
"""Reproducible SVM training script.

Trains the RBF SVM with rejection mechanism using the canonical dataset/
and saves artifacts to src/models/saved_models/.

Usage:
    py -3.14 scripts/train_svm.py

Environment:
    Python 3.14 with pinned dependencies from pyproject.toml
    Random seeds fixed to 42 for reproducibility.
"""

from __future__ import annotations

import datetime
import os
import random
import sys
from pathlib import Path

import joblib as jl
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from preprocessing.feature_extraction import FeatureExtractor


def extract_features_from_dataset(dataset_root: Path) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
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

    X_cached = cache_dir / "X_svm.npy"
    y_cached = cache_dir / "y_svm.npy"
    label_map_cached = cache_dir / "label_map.joblib"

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

    # Preprocessing pipeline
    scaler = StandardScaler()
    norm = Normalizer()

    X_train = scaler.fit_transform(X_train)
    X_train = norm.fit_transform(X_train)

    X_val = scaler.transform(X_val)
    X_val = norm.transform(X_val)

    X_test = scaler.transform(X_test)
    X_test = norm.transform(X_test)

    # Train SVM
    svm_model = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42)
    print("Training SVM (RBF, C=10.0)...")
    svm_model.fit(X_train, y_train)

    # Find best rejection threshold on validation set
    val_decision_values = svm_model.decision_function(X_val)
    val_max_decisions = np.max(val_decision_values, axis=1)

    thresholds = np.percentile(val_max_decisions, [10, 15, 20, 25, 30, 35, 40, 45])
    best_threshold = None
    best_score = -1.0

    print("\n--- Choosing best threshold ---")
    for thresh_pct in [10, 15, 20, 25, 30, 35, 40, 45]:
        threshold = np.percentile(val_max_decisions, thresh_pct)
        is_rejected = np.array([v < threshold for v in val_max_decisions])
        is_kept = ~is_rejected

        if not np.any(is_kept):
            continue

        y_val_kept = y_val[is_kept]
        X_val_kept = X_val[is_kept]
        y_val_pred = svm_model.predict(X_val_kept)

        kept_acc = accuracy_score(y_val_kept, y_val_pred)
        rejection_rate = np.mean(is_rejected)

        if rejection_rate < 0.20:
            score = kept_acc
        else:
            score = kept_acc * (1 - rejection_rate * 0.5)

        print(f"Percentile {thresh_pct:2d} | Threshold: {threshold:7.4f} | "
              f"Rejection: {rejection_rate*100:5.2f}% | Kept Acc: {kept_acc:.4f} | Score: {score:.4f}")

        if score > best_score:
            best_score = score
            best_threshold = threshold

    print(f"\nBest Threshold: {best_threshold:.4f}")

    # Evaluate on test set
    test_decision_values = svm_model.decision_function(X_test)
    test_max_decisions = np.max(test_decision_values, axis=1)

    is_rejected = np.array([v < best_threshold for v in test_max_decisions])
    is_kept = ~is_rejected

    y_pred_all = svm_model.predict(X_test)
    y_pred_all[is_rejected] = -1  # rejected = unknown

    overall_accuracy = accuracy_score(y_test, y_pred_all)

    if np.any(is_kept):
        y_test_kept = y_test[is_kept]
        y_pred_kept = svm_model.predict(X_test[is_kept])
        kept_accuracy = accuracy_score(y_test_kept, y_pred_kept)
        class_report = classification_report(y_test_kept, y_pred_kept, target_names=list(label_map.keys()))
        conf_matrix = confusion_matrix(y_test_kept, y_pred_kept)
    else:
        kept_accuracy = 0.0
        class_report = "No samples kept"
        conf_matrix = np.array([[]])

    rejection_rate = np.mean(is_rejected)

    print(f"\n{'='*60}")
    print(f"SVM with Rejection Mechanism (RBF kernel, C=10.0)")
    print(f"{'='*60}")
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    print(f"Overall Accuracy:  {overall_accuracy:.4f} (rejected counted as wrong)")
    print(f"Rejection Rate:    {rejection_rate*100:.2f}%")
    print(f"Kept Accuracy:     {kept_accuracy:.4f} (only non-rejected)")
    print(f"Threshold:         {best_threshold:.4f}")
    print(f"{'='*60}\n")

    # Save model artifacts
    inverse_label_map = {v: k for k, v in label_map.items()}
    jl.dump(svm_model, saved_models_dir / "svm_model.joblib")
    jl.dump(scaler, saved_models_dir / "svm_scaler.joblib")
    jl.dump(norm, saved_models_dir / "svm_normalizer.joblib")
    jl.dump(best_threshold, saved_models_dir / "svm_rejection_threshold.joblib")
    jl.dump(label_map, saved_models_dir / "svm_label_map.joblib")
    print(f"Models saved to: {saved_models_dir}")

    # Log results
    results_dir = REPO_ROOT / "results"
    accuracy_folder = results_dir / "accuracy-plots"
    confusion_folder = results_dir / "confusion-matrices"
    classification_folder = results_dir / "classification-reports"
    accuracy_folder.mkdir(parents=True, exist_ok=True)
    confusion_folder.mkdir(parents=True, exist_ok=True)
    classification_folder.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.datetime.now()
    logs_file = results_dir / "logs.txt"
    accuracy_file = accuracy_folder / "svm_rejection_accuracies.csv"

    with open(logs_file, "a") as log_file:
        log_file.write(f"\n=== Run at {timestamp} ===\n")
        log_file.write("Changes/Approach: SVM with Decision Function Rejection Mechanism\n")
        log_file.write(f"Training: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}\n")
        log_file.write(f"Overall Accuracy: {overall_accuracy:.4f}\n")
        log_file.write(f"Rejection Rate: {rejection_rate*100:.2f}%\n")
        log_file.write(f"Kept Accuracy: {kept_accuracy:.4f}\n")
        log_file.write(f"Threshold: {best_threshold:.4f}\n")

    if not accuracy_file.exists():
        with open(accuracy_file, "w") as acc_file:
            acc_file.write("Timestamp,Overall_Acc,Rejection_Rate,Kept_Acc,Threshold\n")

    with open(accuracy_file, "a") as acc_file:
        acc_file.write(f"{timestamp},{overall_accuracy:.4f},{rejection_rate:.4f},{kept_accuracy:.4f},{best_threshold:.4f}\n")

    with open(confusion_folder / "svm_rejection_confusion_matrix.txt", "w") as cm_file:
        cm_file.write("Confusion Matrix (Kept Samples Only):\n")
        cm_file.write(np.array2string(conf_matrix) + "\n")

    with open(classification_folder / "svm_rejection_classification_report.txt", "w") as cr_file:
        cr_file.write("Classification Report (Kept Samples Only):\n")
        cr_file.write(class_report + "\n")

    print("Training complete.")


if __name__ == "__main__":
    import cv2  # lazy import for script startup speed
    main()