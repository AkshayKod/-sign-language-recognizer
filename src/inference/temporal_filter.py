import numpy as np
from collections import deque
from typing import List, Tuple
from src.config import cfg

class TemporalFilter:
    """
    Temporal probability smoothing filter for real-time video streams.
    Suppresses transient frame noise via sliding window Majority Voting or Exponential Moving Average (EMA).
    Applies confidence thresholding to return "Unknown Gesture" when prediction certainty is low.
    """
    def __init__(
        self,
        window_size: int = None,
        confidence_threshold: float = None,
        method: str = None,
        alpha: float = None
    ):
        self.window_size = window_size or cfg.inference.get("temporal_window_size", 5)
        self.confidence_threshold = confidence_threshold or cfg.inference.get("confidence_threshold", 0.70)
        self.method = method or cfg.inference.get("smoothing_method", "majority_vote")
        self.alpha = alpha or cfg.inference.get("ema_alpha", 0.4)

        self.prob_history = deque(maxlen=self.window_size)
        self.ema_prob = None

    def reset(self):
        """Clears temporal probability buffer."""
        self.prob_history.clear()
        self.ema_prob = None

    def process(self, raw_probs: np.ndarray, class_names: List[str]) -> Tuple[str, float, bool]:
        """
        Processes raw single-frame class probabilities through temporal filter.
        Returns:
            predicted_label (str): Smoothed label string or "Unknown Gesture".
            confidence (float): Confidence score (0.0 to 1.0).
            is_valid (bool): True if confidence passes threshold.
        """
        self.prob_history.append(raw_probs)

        if self.method == "exponential_moving_average":
            if self.ema_prob is None:
                self.ema_prob = raw_probs.copy()
            else:
                self.ema_prob = self.alpha * raw_probs + (1.0 - self.alpha) * self.ema_prob
            smoothed_probs = self.ema_prob
        else:  # Majority vote over window
            smoothed_probs = np.mean(self.prob_history, axis=0)

        best_idx = int(np.argmax(smoothed_probs))
        best_conf = float(smoothed_probs[best_idx])

        if best_conf < self.confidence_threshold:
            return "Unknown Gesture", best_conf, False

        label = class_names[best_idx] if best_idx < len(class_names) else "Unknown"
        return label, best_conf, True
