"""Tests for single-frame inference behavior."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from inference import SVMFrameClassifier  # noqa: E402


class IdentityTransformer:
    def transform(self, features: np.ndarray) -> np.ndarray:
        return features


class DecisionOnlyModel:
    classes_ = np.array([2, 5])

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        return np.array([[-0.2, 0.8]])

    def predict(self, features: np.ndarray) -> np.ndarray:
        raise AssertionError("Prediction should use the existing decision scores.")


class InferencePipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.classifier = SVMFrameClassifier(
            scaler=IdentityTransformer(),
            normalizer=IdentityTransformer(),
            model=DecisionOnlyModel(),
            rejection_threshold=0.0,
            inverse_label_map={2: "cardboard", 5: "glass"},
        )
        self.frame = np.zeros((64, 64, 3), dtype=np.uint8)

    def test_accepted_prediction_uses_decision_scores_without_second_model_call(self) -> None:
        prediction = self.classifier.predict(self.frame)

        self.assertEqual(prediction.label, "glass")
        self.assertEqual(prediction.decision_score, 0.8)
        self.assertFalse(prediction.rejected)

    def test_rejected_prediction_returns_decision_score_without_model_prediction(self) -> None:
        classifier = SVMFrameClassifier(
            scaler=IdentityTransformer(),
            normalizer=IdentityTransformer(),
            model=DecisionOnlyModel(),
            rejection_threshold=1.0,
            inverse_label_map={2: "cardboard", 5: "glass"},
        )

        prediction = classifier.predict(self.frame)

        self.assertIsNone(prediction.label)
        self.assertEqual(prediction.decision_score, 0.8)
        self.assertTrue(prediction.rejected)


if __name__ == "__main__":
    unittest.main()
