"""Tests for source-grouped training and evaluation splits."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from training.data import DatasetSample, extract_features, source_identity, split_by_source


class GroupedDataSplitTests(unittest.TestCase):
    def make_samples(self) -> list[DatasetSample]:
        samples = []
        for class_name, label in (("cardboard", 0), ("glass", 1)):
            for source_number in range(10):
                source_id = f"{class_name}-{source_number}"
                for variant in ("original", "aug0", "aug1"):
                    prefix = "" if variant == "original" else f"{variant}_"
                    samples.append(
                        DatasetSample(
                            path=Path(f"{class_name}/{prefix}{source_id}.jpg"),
                            class_name=class_name,
                            label=label,
                            source_id=source_id,
                            variant=variant,
                            image=np.zeros((64, 64, 3), dtype=np.uint8),
                        )
                    )
        return samples

    def test_source_identity_groups_augmented_files(self) -> None:
        self.assertEqual(source_identity(Path("aug0_abc-123.jpg")), ("abc-123", "aug0"))
        self.assertEqual(source_identity(Path("abc-123.jpg")), ("abc-123", "original"))

    def test_splits_keep_source_variants_together_and_evaluate_originals(self) -> None:
        split = split_by_source(self.make_samples(), random_state=42)
        group_sets = [
            set(split.train_groups),
            set(split.validation_groups),
            set(split.test_groups),
        ]

        self.assertFalse(group_sets[0] & group_sets[1])
        self.assertFalse(group_sets[0] & group_sets[2])
        self.assertFalse(group_sets[1] & group_sets[2])
        self.assertTrue(all(sample.variant == "original" for sample in split.validation))
        self.assertTrue(all(sample.variant == "original" for sample in split.test))
        self.assertEqual(len(split.train), len(split.train_groups) * 3)

    def test_split_is_deterministic(self) -> None:
        samples = self.make_samples()

        first = split_by_source(samples, random_state=17)
        second = split_by_source(samples, random_state=17)

        self.assertEqual(first.train_groups, second.train_groups)
        self.assertEqual(first.validation_groups, second.validation_groups)
        self.assertEqual(first.test_groups, second.test_groups)

    def test_groups_without_readable_original_are_excluded(self) -> None:
        samples = self.make_samples()
        samples = [
            sample
            for sample in samples
            if not (sample.source_id == "cardboard-0" and sample.variant == "original")
        ]

        split = split_by_source(samples, random_state=42)

        self.assertIn(("cardboard", "cardboard-0"), split.excluded_groups_without_original)
        self.assertEqual(split.excluded_images_without_original, 2)
        self.assertNotIn(("cardboard", "cardboard-0"), split.train_groups)
        self.assertNotIn(("cardboard", "cardboard-0"), split.validation_groups)
        self.assertNotIn(("cardboard", "cardboard-0"), split.test_groups)

    def test_zero_feature_image_does_not_create_non_finite_features(self) -> None:
        sample = self.make_samples()[0]

        features, labels = extract_features((sample,))

        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(features.shape, (1, 3780))
        np.testing.assert_array_equal(labels, [sample.label])


if __name__ == "__main__":
    unittest.main()
