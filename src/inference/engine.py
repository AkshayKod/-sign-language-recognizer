import os
import time
import cv2
import numpy as np
import tensorflow as tf
from typing import Dict, Any, Tuple, Optional
from src.config import cfg
from src.utils.logger import logger
from src.preprocessing.hand_detector import MediaPipeHandDetector
from src.preprocessing.image_processor import ImageProcessor
from src.inference.temporal_filter import TemporalFilter

class InferenceEngine:
    """
    Real-time webcam inference engine for Sign Language Alphabet recognition.
    Orchestrates MediaPipe hand tracking, ImageProcessor ROI enhancement, Keras model prediction,
    temporal probability filtering, and real-time FPS/latency metrics.
    """
    def __init__(self, model_path: str = None, labels_path: str = None):
        self.model_path = model_path or cfg.inference.get("model_path", "logs/sign_language_model.keras")
        self.labels_path = labels_path or cfg.inference.get("labels_path", "logs/output_labels.txt")
        self.img_size = cfg.data.get("img_size", 256)

        # Video mode MediaPipe hand tracking
        self.detector = MediaPipeHandDetector(static_image_mode=False, max_num_hands=1)
        self.processor = ImageProcessor(target_size=(self.img_size, self.img_size))
        self.processor.remove_background_flag = False
        self.temporal_filter = TemporalFilter()

        self.model: Optional[tf.keras.Model] = None
        self.labels: List[str] = []
        self.load_model_and_labels()

    def load_model_and_labels(self) -> bool:
        """Loads trained model and label list with initial execution warmup pass."""
        if not os.path.exists(self.model_path) or not os.path.exists(self.labels_path):
            logger.warning(f"Model or labels file not found at '{self.model_path}'. Please train model first.")
            return False

        try:
            from src.utils.model_loader import load_model_safe
            self.model = load_model_safe(self.model_path)
            if self.model is None:
                return False
            with open(self.labels_path, "r", encoding="utf-8") as f:
                self.labels = [line.strip() for line in f if line.strip()]

            self.img_size = 128
            if os.path.exists("logs/training_config.json"):
                try:
                    import json
                    with open("logs/training_config.json", "r", encoding="utf-8") as f:
                        tc = json.load(f)
                        self.img_size = tc.get("img_size", 128)
                except Exception:
                    pass
            else:
                try:
                    input_shape = self.model.input_shape
                    if isinstance(input_shape, list):
                        input_shape = input_shape[0]
                    if input_shape and len(input_shape) >= 3 and input_shape[1] is not None:
                        self.img_size = int(input_shape[1])
                except Exception:
                    pass

            self.processor = ImageProcessor(target_size=(self.img_size, self.img_size))
            self.processor.remove_background_flag = False

            # Model warm-up execution pass
            dummy_input = np.zeros((1, self.img_size, self.img_size, 3), dtype=np.float32)
            self.model.predict(dummy_input, verbose=0)
            logger.info(f"Inference engine initialized successfully with {len(self.labels)} class labels.")
            return True
        except Exception as e:
            logger.error(f"Error initializing inference engine: {e}")
            return False

    def predict_frame(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Processes single BGR webcam frame.
        1. MediaPipe ROI hand detection & landmark tracking
        2. Image enhancement (CLAHE, Bilateral filter, background removal, resize)
        3. Model prediction
        4. Temporal probability filter & thresholding
        5. Returns structured JSON dictionary with FPS, latency, bbox, confidence, and label.
        """
        t0 = time.time()
        if self.model is None:
            if not self.load_model_and_labels():
                return {"error": "Model not loaded", "label": "Unknown", "confidence": 0.0}

        # 1. MediaPipe hand detection & crop ROI
        roi, hand_detected, hand_info = self.detector.detect_and_crop(frame_bgr)
        if not hand_detected or roi is None or np.count_nonzero(roi) == 0:
            roi = frame_bgr

        # 2. Image Processing & Normalization
        processed_rgb = self.processor.process(roi)
        tensor_input = np.expand_dims(processed_rgb, axis=0)

        # 3. Model Inference
        raw_probs = self.model.predict(tensor_input, verbose=0)[0]

        # 4. Temporal Filter
        smoothed_label, confidence, is_valid = self.temporal_filter.process(raw_probs, self.labels)
        latency_ms = (time.time() - t0) * 1000.0
        fps = 1000.0 / max(1.0, latency_ms)

        # Top 3 class probabilities
        top3_indices = np.argsort(raw_probs)[::-1][:3]
        top3_probs = [
            {"label": self.labels[idx] if idx < len(self.labels) else "Unknown", "confidence": float(raw_probs[idx])}
            for idx in top3_indices
        ]

        return {
            "label": smoothed_label,
            "confidence": float(confidence),
            "is_valid": is_valid,
            "hand_detected": hand_detected,
            "bbox": hand_info["bbox"] if hand_info else None,
            "latency_ms": float(latency_ms),
            "fps": float(fps),
            "top3": top3_probs
        }
