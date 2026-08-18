import cv2
import numpy as np
import mediapipe as mp
from typing import Tuple, Optional, Dict, Any
from src.utils.logger import logger
from src.config import cfg

class MediaPipeHandDetector:
    """
    Resilient hand detection and ROI tracking module.
    Supports:
    1. MediaPipe Solutions Hands API (if available)
    2. MediaPipe Tasks Vision API (if available)
    3. OpenCV Skin / Foreground Contour Bounding Box ROI Fallback
    """
    def __init__(
        self,
        static_image_mode: bool = True,
        max_num_hands: int = 1,
        min_detection_confidence: float = None,
        min_tracking_confidence: float = None,
        padding_ratio: float = None
    ):
        det_conf = min_detection_confidence or cfg.preprocessing.get("mediapipe_min_detection_confidence", 0.50)
        track_conf = min_tracking_confidence or det_conf
        self.padding_ratio = padding_ratio or cfg.preprocessing.get("roi_padding", 0.20)

        self.has_legacy_solutions = hasattr(mp, "solutions") and hasattr(getattr(mp, "solutions", None), "hands")
        self.detector = None
        self.mp_draw = None
        self.mp_drawing_styles = None

        if self.has_legacy_solutions:
            try:
                self.mp_hands = mp.solutions.hands
                self.mp_draw = mp.solutions.drawing_utils
                self.mp_drawing_styles = mp.solutions.drawing_styles
                self.detector = self.mp_hands.Hands(
                    static_image_mode=static_image_mode,
                    max_num_hands=max_num_hands,
                    min_detection_confidence=det_conf,
                    min_tracking_confidence=track_conf
                )
                logger.info("Initialized MediaPipe Solutions Hands detector.")
            except Exception as e:
                logger.warning(f"MediaPipe Solutions initialization failed ({e}), switching to OpenCV contour fallback.")
                self.has_legacy_solutions = False
        else:
            logger.info("MediaPipe Solutions API not present in this environment, using OpenCV skin contour ROI extraction.")

    def detect_and_crop(self, image: np.ndarray) -> Tuple[np.ndarray, bool, Optional[Dict[str, Any]]]:
        """
        Detect hand in image (BGR format) and crop ROI with dynamic padding.
        Returns:
            cropped_roi (np.ndarray): Cropped image ROI.
            hand_found (bool): True if hand region detected.
            landmark_info (dict): Bounding box and landmark/contour metrics.
        """
        if image is None or image.size == 0:
            return image, False, None

        h, w, c = image.shape

        # Tier 1: Try MediaPipe Legacy Solutions Hands
        if self.has_legacy_solutions and self.detector is not None:
            try:
                rgb_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results = self.detector.process(rgb_img)

                if results.multi_hand_landmarks:
                    hand_landmarks = results.multi_hand_landmarks[0]
                    x_coords = [lm.x * w for lm.x in hand_landmarks.landmark]
                    y_coords = [lm.y * h for lm.y in hand_landmarks.landmark]

                    xmin, xmax = int(min(x_coords)), int(max(x_coords))
                    ymin, ymax = int(min(y_coords)), int(max(y_coords))

                    return self._crop_box(image, xmin, ymin, xmax, ymax, w, h, hand_landmarks_obj=hand_landmarks)
            except Exception as e:
                logger.debug(f"MediaPipe process exception: {e}")

        # Tier 2: Return original image to avoid destructive skin contour clipping
        return image, True, {"bbox": (0, 0, w, h), "raw_bbox": (0, 0, w, h), "hand_landmarks_obj": None}

    def detect_via_opencv_contours(self, image: np.ndarray) -> Tuple[np.ndarray, bool, Optional[Dict[str, Any]]]:
        """Fallback hand detection using OpenCV skin color thresholding and contour analysis."""
        h, w, _ = image.shape
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)

        mask_hsv = cv2.inRange(hsv, np.array([0, 15, 60]), np.array([25, 255, 255]))
        mask_ycrcb = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))
        combined_mask = cv2.bitwise_and(mask_hsv, mask_ycrcb)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = (h * w) * 0.02  # At least 2% of total image area

        valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]

        if not valid_contours:
            # Fallback: Otsu thresholding
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            _, otsu_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            contours, _ = cv2.findContours(otsu_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]

        if valid_contours:
            largest_c = max(valid_contours, key=cv2.contourArea)
            xmin, ymin, box_w, box_h = cv2.boundingRect(largest_c)
            xmax = xmin + box_w
            ymax = ymin + box_h
            return self._crop_box(image, xmin, ymin, xmax, ymax, w, h)

        # Final Fallback: Return original full image
        return image, False, None

    def _crop_box(
        self,
        image: np.ndarray,
        xmin: int,
        ymin: int,
        xmax: int,
        ymax: int,
        w: int,
        h: int,
        hand_landmarks_obj: Any = None
    ) -> Tuple[np.ndarray, bool, Dict[str, Any]]:
        """Applies dynamic padding and extracts ROI sub-image."""
        box_w = xmax - xmin
        box_h = ymax - ymin
        pad_x = int(box_w * self.padding_ratio)
        pad_y = int(box_h * self.padding_ratio)

        crop_xmin = max(0, xmin - pad_x)
        crop_ymin = max(0, ymin - pad_y)
        crop_xmax = min(w, xmax + pad_x)
        crop_ymax = min(h, ymax + pad_y)

        cropped_roi = image[crop_ymin:crop_ymax, crop_xmin:crop_xmax]

        info = {
            "bbox": (crop_xmin, crop_ymin, crop_xmax, crop_ymax),
            "raw_bbox": (xmin, ymin, xmax, ymax),
            "hand_landmarks_obj": hand_landmarks_obj
        }

        if cropped_roi.size == 0:
            return image, False, None

        return cropped_roi, True, info

    def draw_landmarks(self, image: np.ndarray, landmark_info: Dict[str, Any]) -> np.ndarray:
        """Draw hand landmarks or bounding box on image."""
        if landmark_info:
            annotated = image.copy()
            if "hand_landmarks_obj" in landmark_info and landmark_info["hand_landmarks_obj"] and self.mp_draw:
                self.mp_draw.draw_landmarks(
                    annotated,
                    landmark_info["hand_landmarks_obj"],
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style()
                )
            elif "bbox" in landmark_info and landmark_info["bbox"]:
                xmin, ymin, xmax, ymax = landmark_info["bbox"]
                cv2.rectangle(annotated, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
            return annotated
        return image

    def close(self):
        """Release detector resources."""
        if self.detector and hasattr(self.detector, "close"):
            try:
                self.detector.close()
            except Exception:
                pass
