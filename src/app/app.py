import argparse
import os
import sys
from collections import deque
from pathlib import Path

import cv2

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from inference import SVMFrameClassifier


class TemporalSmoother:
    """Rolling majority vote over last N predictions for stable display."""

    def __init__(self, window_size: int = 7, min_consensus: float = 0.6):
        self.window_size = window_size
        self.min_consensus = min_consensus
        self.history: deque[tuple[str | None, bool, float]] = deque(maxlen=window_size)
        self.stable_label: str | None = None
        self.stable_rejected: bool = True
        self.stable_score: float = 0.0

    def update(
        self, label: str | None, rejected: bool, score: float
    ) -> tuple[str | None, bool, float]:
        """Add a prediction and return the stabilized label, status, and score."""
        self.history.append((label, rejected, score))

        if len(self.history) < 3:
            # Not enough history yet - return current
            return label, rejected, score

        # Count non-rejected predictions by label
        label_counts: dict[str, int] = {}
        rejected_count = 0
        score_sum = 0.0
        score_count = 0

        for hist_label, hist_rejected, hist_score in self.history:
            if hist_rejected or hist_label is None:
                rejected_count += 1
            else:
                label_counts[hist_label] = label_counts.get(hist_label, 0) + 1
                score_sum += hist_score
                score_count += 1

        total = len(self.history)
        rejected_ratio = rejected_count / total

        # If majority rejected, show Unknown
        if rejected_ratio >= self.min_consensus:
            self.stable_label = None
            self.stable_rejected = True
            self.stable_score = 0.0
            return None, True, 0.0

        # Find majority label among non-rejected
        if label_counts:
            majority_label = max(label_counts, key=lambda label: label_counts[label])
            majority_count = label_counts[majority_label]
            non_rejected_total = total - rejected_count
            consensus = majority_count / non_rejected_total if non_rejected_total > 0 else 0

            if consensus >= self.min_consensus:
                self.stable_label = majority_label
                self.stable_rejected = False
                self.stable_score = score_sum / score_count if score_count > 0 else 0.0
                return self.stable_label, False, self.stable_score

        # No clear consensus - keep previous stable prediction
        return self.stable_label, self.stable_rejected, self.stable_score


def main() -> None:
    parser = argparse.ArgumentParser(description="Run material classification from a webcam.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models" / "saved_models",
        help="Directory containing SVM model artifacts.",
    )
    model_directory = parser.parse_args().model_dir
    classifier = SVMFrameClassifier.from_model_directory(model_directory)

    # Temporal smoothing: 7-frame window, 60% consensus required
    smoother = TemporalSmoother(window_size=7, min_consensus=0.6)

    cam = cv2.VideoCapture(0)

    if not cam.isOpened():
        print("Error: Could not open camera.")
        return

    print("Camera started. Press 'q' to quit.")

    while True:
        is_valid, frame = cam.read()
        if not is_valid:
            print("Error: Could not read frame from camera.")
            return

        # Raw prediction
        prediction = classifier.predict(frame)

        # Stabilize
        stable_label, stable_rejected, stable_score = smoother.update(
            prediction.label, prediction.rejected, prediction.decision_score
        )

        # Display
        if stable_rejected or stable_label is None:
            result = "Prediction: Unknown Object"
        else:
            result = f"Prediction: {stable_label} (Decision score: {stable_score:.4f})"

        green, red = (0, 255, 0), (0, 0, 255)
        color = red if stable_rejected else green
        cv2.putText(frame, result, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.imshow("Material Stream Identification - Press 'q' to quit", frame)
        key = cv2.waitKey(1)
        if key & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
