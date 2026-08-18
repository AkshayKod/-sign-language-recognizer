import cv2
import numpy as np
from typing import Tuple, Optional
from src.config import cfg
from src.utils.logger import logger

class ImageProcessor:
    """
    Advanced computer vision preprocessing pipeline for hand sign images.
    Applies noise reduction, background removal, contrast enhancement, resizing, and normalization.
    """
    def __init__(self, target_size: Tuple[int, int] = (256, 256)):
        self.target_size = target_size
        
        # CLAHE & Histogram Equalization
        self.apply_clahe_flag = cfg.preprocessing.get("apply_clahe", True)
        clip_limit = cfg.preprocessing.get("clahe_clip_limit", 2.0)
        grid_size = tuple(cfg.preprocessing.get("clahe_tile_grid_size", [8, 8]))
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
        self.apply_hist_eq_flag = cfg.preprocessing.get("apply_hist_eq", False)

        # Noise Reduction
        self.apply_bilateral = cfg.preprocessing.get("apply_bilateral_filter", True)
        self.bilateral_d = cfg.preprocessing.get("bilateral_d", 5)
        self.bilateral_sigma_color = cfg.preprocessing.get("bilateral_sigma_color", 50)
        self.bilateral_sigma_space = cfg.preprocessing.get("bilateral_sigma_space", 50)

        # Background Removal
        self.remove_background_flag = cfg.preprocessing.get("remove_background", True)
        self.bg_method = cfg.preprocessing.get("background_method", "skin_mask")

        # Normalization
        self.normalize_mode = cfg.preprocessing.get("normalize_range", "zero_to_one")

    def apply_clahe_color(self, bgr_img: np.ndarray) -> np.ndarray:
        """Apply CLAHE to Luminance channel in LAB color space."""
        lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        cl = self.clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    def apply_histogram_equalization(self, bgr_img: np.ndarray) -> np.ndarray:
        """Apply Global Histogram Equalization to Y channel of YCrCb color space."""
        ycrcb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        y_eq = cv2.equalizeHist(y)
        eq_img = cv2.merge((y_eq, cr, cb))
        return cv2.cvtColor(eq_img, cv2.COLOR_YCrCb2BGR)

    def extract_skin_mask(self, bgr_img: np.ndarray) -> np.ndarray:
        """Construct robust binary skin mask combining HSV and YCrCb color thresholding."""
        hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YCrCb)

        # HSV Skin threshold range
        lower_hsv = np.array([0, 20, 70], dtype=np.uint8)
        upper_hsv = np.array([20, 255, 255], dtype=np.uint8)
        mask_hsv = cv2.inRange(hsv, lower_hsv, upper_hsv)

        # YCrCb Skin threshold range
        lower_ycrcb = np.array([0, 133, 77], dtype=np.uint8)
        upper_ycrcb = np.array([255, 173, 127], dtype=np.uint8)
        mask_ycrcb = cv2.inRange(ycrcb, lower_ycrcb, upper_ycrcb)

        # Combined mask
        combined_mask = cv2.bitwise_and(mask_hsv, mask_ycrcb)

        # Morphological operations to clean noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined_mask = cv2.erode(combined_mask, kernel, iterations=1)
        combined_mask = cv2.dilate(combined_mask, kernel, iterations=2)
        combined_mask = cv2.GaussianBlur(combined_mask, (3, 3), 0)

        return combined_mask

    def extract_otsu_mask(self, bgr_img: np.ndarray) -> np.ndarray:
        """Construct binary mask using Otsu's thresholding on grayscale image."""
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return mask

    def remove_background(self, bgr_img: np.ndarray) -> np.ndarray:
        """Isolate hand foreground and suppress background noise."""
        if self.bg_method == "skin_mask":
            mask = self.extract_skin_mask(bgr_img)
        elif self.bg_method == "otsu_threshold":
            mask = self.extract_otsu_mask(bgr_img)
        else:
            return bgr_img

        # Apply binary mask
        result = cv2.bitwise_and(bgr_img, bgr_img, mask=mask)
        return result

    def process(self, image: np.ndarray) -> np.ndarray:
        """
        Executes full preprocessing pipeline:
        1. Noise reduction (Bilateral filter)
        2. Contrast enhancement (CLAHE / Histogram Equalization)
        3. Background removal / Foreground isolation
        4. Resizing to target resolution
        5. Color conversion (BGR -> RGB)
        6. Intensity normalization
        """
        if image is None or image.size == 0:
            return np.zeros((*self.target_size, 3), dtype=np.float32)

        processed = image.copy()

        # 1. Bilateral Noise Reduction
        if self.apply_bilateral:
            processed = cv2.bilateralFilter(
                processed,
                d=self.bilateral_d,
                sigmaColor=self.bilateral_sigma_color,
                sigmaSpace=self.bilateral_sigma_space
            )

        # 2. Contrast Enhancement
        if self.apply_clahe_flag:
            processed = self.apply_clahe_color(processed)
        elif self.apply_hist_eq_flag:
            processed = self.apply_histogram_equalization(processed)

        # 3. Background Removal
        if self.remove_background_flag:
            processed = self.remove_background(processed)

        # 4. Resizing
        processed = cv2.resize(processed, self.target_size, interpolation=cv2.INTER_AREA)

        # Convert BGR to RGB
        processed = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)

        # 5. Normalization
        processed = processed.astype(np.float32)
        if self.normalize_mode == "zero_to_one":
            processed /= 255.0
        elif self.normalize_mode == "minus_one_to_one":
            processed = (processed / 127.5) - 1.0
        elif self.normalize_mode == "imagenet":
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            processed = ((processed / 255.0) - mean) / std

        return processed
