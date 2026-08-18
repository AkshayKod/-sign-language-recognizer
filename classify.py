"""
Sign Language Alphabet Recognizer — Single Image Classifier
===========================================================
Classifies a single image using the trained Keras model.

Usage
-----
    python classify.py path/to/image.jpg
    python classify.py dataset/A/A1.jpg
"""

import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import tensorflow as tf

import cv2
from src.utils.model_loader import load_model_safe
from src.preprocessing.hand_detector import MediaPipeHandDetector
from src.preprocessing.image_processor import ImageProcessor

MODEL_PATH = "logs/sign_language_model.keras"
LABELS_PATH = "logs/output_labels.txt"
DEFAULT_IMG_SIZE = 224


def main():
    if len(sys.argv) < 2:
        print("Usage: python classify.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]

    if not os.path.isfile(image_path):
        print(f"ERROR: Image file not found: {image_path}")
        sys.exit(1)

    if not os.path.isfile(LABELS_PATH):
        print(f"ERROR: Labels not found at {LABELS_PATH}")
        print("Train the model first:  python train.py")
        sys.exit(1)

    with open(LABELS_PATH) as f:
        label_lines = [line.strip() for line in f if line.strip()]

    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at {MODEL_PATH}")
        print("Train the model first:  python train.py")
        sys.exit(1)

    print("Loading model...")
    model = load_model_safe(MODEL_PATH)
    if model is None:
        print(f"ERROR: Failed to load model from {MODEL_PATH}")
        sys.exit(1)

    img_size = 128
    if os.path.exists("logs/training_config.json"):
        try:
            import json
            with open("logs/training_config.json", "r", encoding="utf-8") as f:
                tc = json.load(f)
                img_size = tc.get("img_size", 128)
        except Exception:
            pass
    else:
        try:
            input_shape = model.input_shape
            if isinstance(input_shape, list):
                input_shape = input_shape[0]
            if input_shape and len(input_shape) >= 3 and input_shape[1] is not None:
                img_size = int(input_shape[1])
        except Exception:
            pass

    print(f"Preprocessing image with MediaPipe ROI detection & CLAHE enhancement ({img_size}x{img_size})...")
    detector = MediaPipeHandDetector()
    processor = ImageProcessor(target_size=(img_size, img_size))
    processor.remove_background_flag = False

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        img_bgr = np.array(tf.keras.utils.load_img(image_path))[:, :, ::-1]

    processed_rgb = processor.process(img_bgr)
    tensor_input = np.expand_dims(processed_rgb, axis=0)

    predictions = model.predict(tensor_input, verbose=0)[0]
    top_k = predictions.argsort()[::-1]

    print("=" * 70)
    print(" " * 15 + "SIGN LANGUAGE RECOGNITION RESULTS")
    print("=" * 70)
    print(f"\nImage: {image_path}\n")
    print("-" * 70)
    print(f"{'Rank':<6} {'Letter':<12} {'Confidence':<15} {'Score':<15}")
    print("-" * 70)

    for rank, node_id in enumerate(top_k[:10], 1):
        if node_id < len(label_lines):
            label = label_lines[node_id]
            score = predictions[node_id]
            confidence = score * 100

            bar_length = int(confidence / 2)
            bar = "#" * bar_length + "-" * (50 - bar_length)

            print(f"{rank:<6} {label.upper():<12} {confidence:>6.2f}%{'':<8} {score:>6.5f}")
            if rank <= 3:
                print(f"{'':>18} [{bar}]")

    print("-" * 70)
    top_label = label_lines[top_k[0]].upper() if top_k[0] < len(label_lines) else "UNKNOWN"
    print(f"\nTop Prediction: {top_label} ({predictions[top_k[0]] * 100:.2f}% confidence)")
    print("=" * 70)


if __name__ == "__main__":
    main()
