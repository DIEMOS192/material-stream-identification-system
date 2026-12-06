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
        self.stable_confidence: float = 0.0

    def update(
        self, label: str | None, rejected: bool, confidence: float
    ) -> tuple[str | None, bool, float]:
        """Add new prediction, return stabilized (label, rejected, confidence)."""
        self.history.append((label, rejected, confidence))

        if len(self.history) < 3:
            # Not enough history yet - return current
            return label, rejected, confidence

        # Count non-rejected predictions by label
        label_counts: dict[str, int] = {}
        rejected_count = 0
        conf_sum = 0.0
        conf_count = 0

        for hist_label, hist_rejected, hist_conf in self.history:
            if hist_rejected:
                rejected_count += 1
            else:
                label_counts[hist_label] = label_counts.get(hist_label, 0) + 1
                conf_sum += hist_conf
                conf_count += 1

        total = len(self.history)
        rejected_ratio = rejected_count / total

        # If majority rejected, show Unknown
        if rejected_ratio >= self.min_consensus:
            self.stable_label = None
            self.stable_rejected = True
            self.stable_confidence = 0.0
            return None, True, 0.0

        # Find majority label among non-rejected
        if label_counts:
            majority_label = max(label_counts, key=label_counts.get)
            majority_count = label_counts[majority_label]
            non_rejected_total = total - rejected_count
            consensus = majority_count / non_rejected_total if non_rejected_total > 0 else 0

            if consensus >= self.min_consensus:
                self.stable_label = majority_label
                self.stable_rejected = False
                self.stable_confidence = conf_sum / conf_count if conf_count > 0 else 0.0
                return self.stable_label, False, self.stable_confidence

        # No clear consensus - keep previous stable prediction
        return self.stable_label, self.stable_rejected, self.stable_confidence


def main():
    base_dir = Path(__file__).resolve().parents[1] / "models"
    classifier = SVMFrameClassifier.from_model_directory(base_dir / "saved_models")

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
        stable_label, stable_rejected, stable_confidence = smoother.update(
            prediction.label, prediction.rejected, prediction.confidence
        )

        # Display
        if stable_rejected or stable_label is None:
            result = "Prediction: Unknown Object"
        else:
            result = f"Prediction: {stable_label} (Confidence: {stable_confidence:.4f})"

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
