"""
Sign Language Model Standalone Accuracy Evaluator
=================================================
Evaluates trained model accuracy on test samples using MediaPipe hand cropping
and ImageProcessor CLAHE enhancement.

Usage:
    python evaluate_accuracy.py
    python evaluate_accuracy.py --num_samples 20
"""

import os
import sys
import argparse
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import cv2
import numpy as np
import tensorflow as tf

from src.config import cfg
from src.utils.logger import logger
from src.preprocessing.hand_detector import MediaPipeHandDetector
from src.preprocessing.image_processor import ImageProcessor
from src.evaluation.metrics import MetricsEvaluator

def evaluate_accuracy(num_samples_per_class: int = 20):
    model_path = cfg.inference.get("model_path", "logs/sign_language_model.keras")
    labels_path = cfg.inference.get("labels_path", "logs/output_labels.txt")
    dataset_path = cfg.data.get("cleaned_dataset_dir", "dataset_cleaned")
    if not os.path.exists(dataset_path):
        dataset_path = cfg.data.get("dataset_dir", "dataset")

    if not os.path.exists(model_path):
        logger.error(f"Model file not found at '{model_path}'. Please train model first.")
        return

    if not os.path.exists(labels_path):
        logger.error(f"Labels file not found at '{labels_path}'.")
        return

    with open(labels_path, "r", encoding="utf-8") as f:
        class_names = [line.strip() for line in f if line.strip()]

    logger.info(f"Loading trained model from '{model_path}'...")
    from src.utils.model_loader import load_model_safe
    model = load_model_safe(model_path)
    if model is None:
        logger.error(f"Failed to load model from '{model_path}'.")
        return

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

    detector = MediaPipeHandDetector()
    processor = ImageProcessor(target_size=(img_size, img_size))
    processor.remove_background_flag = False

    logger.info(f"Evaluating model on up to {num_samples_per_class} samples per class across {len(class_names)} classes...")

    all_true = []
    all_pred_probs = []

    for idx, cls in enumerate(class_names):
        cls_dir = os.path.join(dataset_path, cls)
        if not os.path.exists(cls_dir):
            continue

        images = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        test_images = images[:num_samples_per_class]

        for img_name in test_images:
            img_path = os.path.join(cls_dir, img_name)
            img_bgr = cv2.imread(img_path)
            if img_bgr is None:
                img_bgr = np.array(tf.keras.utils.load_img(img_path))[:, :, ::-1]

            processed_rgb = processor.process(img_bgr)
            tensor_input = np.expand_dims(processed_rgb, axis=0)

            preds = model.predict(tensor_input, verbose=0)[0]
            all_pred_probs.append(preds)
            all_true.append(idx)

    y_true = np.array(all_true)
    y_pred_probs = np.array(all_pred_probs)

    evaluator = MetricsEvaluator(class_names=class_names, output_dir=cfg.data.get("output_dir", "output"))
    summary = evaluator.evaluate_predictions(y_true, y_pred_probs, fold="standalone_evaluation")

    logger.info("=" * 60)
    logger.info(f"FINAL TEST ACCURACY: {summary['overall_accuracy'] * 100:.2f}%")
    logger.info("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Sign Language Model")
    parser.add_argument("--num_samples", type=int, default=20, help="Test samples per class")
    args = parser.parse_args()

    evaluate_accuracy(num_samples_per_class=args.num_samples)
