"""Source-aware dataset loading, splitting, and feature extraction."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from preprocessing.feature_extraction import FeatureExtractor

CLASS_NAMES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
_AUGMENTED_NAME = re.compile(r"^aug(?P<index>\d+)_(?P<source_id>.+)$")


@dataclass(frozen=True)
class DatasetSample:
    """A readable image and its canonical source identity."""

    path: Path
    class_name: str
    label: int
    source_id: str
    variant: str
    image: np.ndarray


@dataclass(frozen=True)
class DatasetSplit:
    """Train variants and original-only validation/test samples."""

    train: tuple[DatasetSample, ...]
    validation: tuple[DatasetSample, ...]
    test: tuple[DatasetSample, ...]
    train_groups: tuple[tuple[str, str], ...]
    validation_groups: tuple[tuple[str, str], ...]
    test_groups: tuple[tuple[str, str], ...]
    excluded_groups_without_original: tuple[tuple[str, str], ...]
    excluded_images_without_original: int


def source_identity(path: Path) -> tuple[str, str]:
    """Return the source ID and variant encoded by a dataset filename."""

    match = _AUGMENTED_NAME.match(path.stem)
    if match is None:
        return path.stem, "original"
    return match.group("source_id"), f"aug{match.group('index')}"


def load_dataset(dataset_root: Path) -> tuple[list[DatasetSample], list[Path]]:
    """Load readable dataset images, returning unreadable paths for reporting."""

    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_root}")

    samples: list[DatasetSample] = []
    unreadable: list[Path] = []
    for label, class_name in enumerate(CLASS_NAMES):
        class_directory = dataset_root / class_name
        if not class_directory.is_dir():
            raise FileNotFoundError(f"Missing class directory: {class_directory}")

        image_paths = sorted(class_directory.glob("*.jpg"))
        if not image_paths:
            raise ValueError(f"No .jpg images found in class directory: {class_directory}")

        for path in image_paths:
            image = cv2.imread(str(path))
            if image is None:
                unreadable.append(path)
                continue

            source_id, variant = source_identity(path)
            samples.append(
                DatasetSample(
                    path=path,
                    class_name=class_name,
                    label=label,
                    source_id=source_id,
                    variant=variant,
                    image=cv2.resize(image, (64, 64)),
                )
            )

    return samples, unreadable


def split_by_source(
    samples: list[DatasetSample],
    random_state: int = 42,
    test_size: float = 0.2,
    validation_size: float = 0.2,
) -> DatasetSplit:
    """Split source IDs first; train on their variants, evaluate on originals."""

    if not samples:
        raise ValueError("Cannot split an empty dataset.")
    if not 0.0 < test_size < 1.0 or not 0.0 < validation_size < 1.0:
        raise ValueError("test_size and validation_size must be between 0 and 1.")

    grouped: dict[tuple[str, str], list[DatasetSample]] = defaultdict(list)
    for sample in samples:
        grouped[(sample.class_name, sample.source_id)].append(sample)

    group_ids: list[tuple[str, str]] = []
    excluded_groups: list[tuple[str, str]] = []
    excluded_images = 0
    group_labels: dict[tuple[str, str], int] = {}
    for group_id, group_samples in grouped.items():
        labels = {sample.label for sample in group_samples}
        if len(labels) != 1:
            raise ValueError(f"Source group has inconsistent class labels: {group_id}")
        original_count = sum(sample.variant == "original" for sample in group_samples)
        if original_count == 0:
            excluded_groups.append(group_id)
            excluded_images += len(group_samples)
            continue
        if original_count != 1:
            raise ValueError(f"Source group must have one readable original image: {group_id}")
        group_ids.append(group_id)
        group_labels[group_id] = next(iter(labels))
    if not group_ids:
        raise ValueError("No source groups have readable original images.")
    if len({group_labels[group_id] for group_id in group_ids}) < 2:
        raise ValueError("At least two classes with readable original images are required.")
    group_ids.sort()

    train_validation_groups, test_groups = train_test_split(
        group_ids,
        test_size=test_size,
        random_state=random_state,
        stratify=[group_labels[group_id] for group_id in group_ids],
    )
    train_groups, validation_groups = train_test_split(
        train_validation_groups,
        test_size=validation_size,
        random_state=random_state,
        stratify=[group_labels[group_id] for group_id in train_validation_groups],
    )

    def samples_for_groups(
        selected_groups: list[tuple[str, str]], originals_only: bool
    ) -> tuple[DatasetSample, ...]:
        return tuple(
            sample
            for group_id in selected_groups
            for sample in grouped[group_id]
            if not originals_only or sample.variant == "original"
        )

    return DatasetSplit(
        train=samples_for_groups(train_groups, originals_only=False),
        validation=samples_for_groups(validation_groups, originals_only=True),
        test=samples_for_groups(test_groups, originals_only=True),
        train_groups=tuple(train_groups),
        validation_groups=tuple(validation_groups),
        test_groups=tuple(test_groups),
        excluded_groups_without_original=tuple(sorted(excluded_groups)),
        excluded_images_without_original=excluded_images,
    )


def extract_features(samples: tuple[DatasetSample, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Extract the same fused-normalized vector consumed by inference."""

    if not samples:
        raise ValueError("Cannot extract features from an empty sample set.")

    extractor = FeatureExtractor()
    features: list[np.ndarray] = []
    labels: list[int] = []
    for sample in samples:
        histogram = extractor.extract_color_histogram(sample.image)
        histogram_norm = float(np.linalg.norm(histogram))
        if histogram_norm > 0:
            histogram = histogram / histogram_norm

        hog_features = extractor.extract_hog(sample.image)
        hog_norm = float(np.linalg.norm(hog_features))
        if hog_norm > 0:
            hog_features = hog_features / hog_norm

        features.append(np.concatenate((histogram, hog_features)) / np.sqrt(2.0))
        labels.append(sample.label)

    return np.asarray(features), np.asarray(labels)
