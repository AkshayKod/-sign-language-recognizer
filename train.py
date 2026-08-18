"""
Sign Language Alphabet Recognizer - Master Training Script
===========================================================
Trains state-of-the-art vision models (MobileNetV2, EfficientNetB0, EfficientNetB2, EfficientNetV2B0, ConvNeXtTiny)
with MediaPipe hand ROI cropping, CLAHE contrast enhancement, 11-type advanced data augmentation,
AdamW optimizer, mixed precision, label smoothing, class weight balancing, 2-phase fine-tuning,
and comprehensive PDF/CSV evaluation reports.

Usage:
    python train.py
    python train.py --backbone EfficientNetV2B0 --img_size 256 --batch_size 32
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import tensorflow as tf

from src.config import cfg
from src.utils.logger import logger
from src.dataset.loader import DatasetLoader
from src.training.trainer import ModelTrainer
from src.evaluation.metrics import MetricsEvaluator

def save_csv_report(output_dir: str, training_history: dict) -> str:
    """Save training and validation epoch history to CSV."""
    history_csv = os.path.join(output_dir, "training_history.csv")
    with open(history_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"])
        epochs = len(training_history["loss"])
        for i in range(epochs):
            writer.writerow([
                i + 1,
                f"{training_history['loss'][i]:.4f}",
                f"{training_history['accuracy'][i]:.4f}",
                f"{training_history['val_loss'][i]:.4f}",
                f"{training_history['val_accuracy'][i]:.4f}",
            ])
    logger.info(f"Saved CSV training history -> {history_csv}")
    return history_csv

def save_pdf_report(
    output_dir: str,
    model_name: str,
    img_size: int,
    total_time: float,
    training_history: dict,
    metrics_summary: dict,
    class_names: list
) -> str:
    """Generate multi-page executive PDF report with charts and performance summary."""
    pdf_path = os.path.join(output_dir, f"training_report_{model_name}.pdf")

    with PdfPages(pdf_path) as pdf:
        # PAGE 1: Executive Summary Table
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis("off")
        ax.text(
            0.5, 0.90, "Sign Language Alphabet Recognizer\nExecutive Training Report",
            transform=ax.transAxes, fontsize=20, fontweight="bold", ha="center", va="top", color="#1e293b"
        )
        ax.text(
            0.5, 0.82, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            transform=ax.transAxes, fontsize=10, ha="center", color="#64748b"
        )

        epochs_total = len(training_history["loss"])
        final_train_acc = training_history["accuracy"][-1] * 100
        final_val_acc = training_history["val_accuracy"][-1] * 100
        final_val_loss = training_history["val_loss"][-1]

        summary_data = [
            ["Model Backbone", model_name],
            ["Input Resolution", f"{img_size} x {img_size}"],
            ["Supported Classes", f"{len(class_names)} classes (0-9, A-Z)"],
            ["Optimizer", cfg.training.get("optimizer", "AdamW")],
            ["Mixed Precision", "Enabled (mixed_float16)" if cfg.system.get("mixed_precision", True) else "Disabled"],
            ["Total Epochs", str(epochs_total)],
            ["Training Duration", f"{total_time / 60:.2f} minutes"],
            ["", ""],
            ["Final Train Accuracy", f"{final_train_acc:.2f}%"],
            ["Final Val Accuracy", f"{final_val_acc:.2f}%"],
            ["Weighted Precision", f"{metrics_summary.get('weighted_precision', 0)*100:.2f}%"],
            ["Weighted Recall", f"{metrics_summary.get('weighted_recall', 0)*100:.2f}%"],
            ["Weighted F1-Score", f"{metrics_summary.get('weighted_f1_score', 0)*100:.2f}%"],
        ]

        table = ax.table(
            cellText=summary_data, colLabels=["Parameter", "Value"],
            cellLoc="left", loc="center", bbox=[0.1, 0.15, 0.8, 0.55]
        )
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        for key, cell in table.get_celld().items():
            if key[0] == 0:
                cell.set_facecolor("#1e293b")
                cell.set_text_props(color="white", fontweight="bold")
            else:
                cell.set_facecolor("#f8fafc" if key[0] % 2 == 0 else "white")
            cell.set_edgecolor("#cbd5e1")

        pdf.savefig(fig)
        plt.close()

        # PAGE 2: Loss & Accuracy Curves
        fig, axes = plt.subplots(2, 1, figsize=(8.5, 11))
        epochs_range = range(1, epochs_total + 1)

        axes[0].plot(epochs_range, [a * 100 for a in training_history["accuracy"]], "b-o", markersize=4, label="Train Acc", linewidth=2)
        axes[0].plot(epochs_range, [a * 100 for a in training_history["val_accuracy"]], "r-s", markersize=4, label="Val Acc", linewidth=2)
        axes[0].set_ylabel("Accuracy (%)", fontsize=12)
        axes[0].set_title("Model Accuracy Curve", fontsize=13, fontweight="bold")
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(epochs_range, training_history["loss"], "b-o", markersize=4, label="Train Loss", linewidth=2)
        axes[1].plot(epochs_range, training_history["val_loss"], "r-s", markersize=4, label="Val Loss", linewidth=2)
        axes[1].set_ylabel("Loss", fontsize=12)
        axes[1].set_xlabel("Epoch", fontsize=12)
        axes[1].set_title("Model Loss Curve", fontsize=13, fontweight="bold")
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        pdf.savefig(fig)
        plt.close()

    logger.info(f"Saved Executive PDF report -> {pdf_path}")
    return pdf_path

def main():
    parser = argparse.ArgumentParser(description="Train Sign Language Recognizer Vision Model")
    parser.add_argument("--backbone", default=cfg.models.get("default_backbone", "EfficientNetV2B0"), help="Vision backbone architecture")
    parser.add_argument("--img_size", type=int, default=cfg.data.get("img_size", 256), help="Image resolution")
    parser.add_argument("--batch_size", type=int, default=cfg.data.get("batch_size", 32), help="Batch size")
    parser.add_argument("--dataset_dir", default=cfg.data.get("cleaned_dataset_dir", "dataset_cleaned"), help="Clean dataset path")
    parser.add_argument("--output_dir", default=cfg.data.get("output_dir", "output"), help="Output directory")
    args = parser.parse_args()

    logger.info("=" * 70)
    logger.info("SIGN LANGUAGE ALPHABET RECOGNIZER - ADVANCED TRAINING PIPELINE")
    logger.info("=" * 70)
    logger.info(f"Backbone Model : {args.backbone}")
    logger.info(f"Resolution     : {args.img_size}x{args.img_size}")
    logger.info(f"Batch Size     : {args.batch_size}")
    logger.info(f"Dataset Path   : {args.dataset_dir}")

    # 1. Dataset Loading
    loader = DatasetLoader(dataset_dir=args.dataset_dir, img_size=args.img_size, batch_size=args.batch_size)
    num_samples = len(loader.filepaths)

    val_split = cfg.data.get("val_split", 0.15)
    val_count = int(num_samples * val_split)
    train_count = num_samples - val_count

    indices = np.arange(num_samples)
    np.random.seed(cfg.system.get("seed", 42))
    np.random.shuffle(indices)

    train_filepaths = [loader.filepaths[i] for i in indices[:train_count]]
    train_labels = [loader.labels[i] for i in indices[:train_count]]
    val_filepaths = [loader.filepaths[i] for i in indices[train_count:]]
    val_labels = [loader.labels[i] for i in indices[train_count:]]

    train_ds = loader.create_tf_dataset(train_filepaths, train_labels, is_training=True, use_mixup=True)
    val_ds = loader.create_tf_dataset(val_filepaths, val_labels, is_training=False, use_mixup=False)

    # 2. Model Training
    trainer = ModelTrainer(model_name=args.backbone, output_dir=args.output_dir, img_size=args.img_size)
    t0 = time.time()
    model, history = trainer.train(
        train_ds=train_ds,
        val_ds=val_ds,
        class_labels=np.array(train_labels),
        num_classes=loader.num_classes
    )
    total_time = time.time() - t0

    # 3. Validation Evaluation & Metrics Generation
    logger.info("Gathering validation dataset predictions for metric reports...")
    val_preds_list = []
    val_true_list = []
    for x_b, y_b in val_ds:
        preds = model.predict(x_b, verbose=0)
        val_preds_list.append(preds)
        val_true_list.append(y_b.numpy())

    y_preds = np.concatenate(val_preds_list, axis=0)
    y_true = np.concatenate(val_true_list, axis=0)

    evaluator = MetricsEvaluator(class_names=loader.class_names, output_dir=args.output_dir)
    metrics_summary = evaluator.evaluate_predictions(y_true, y_preds, fold=f"{args.backbone}_final")

    # 4. Save Output Artifact Reports
    save_csv_report(args.output_dir, history)
    save_pdf_report(args.output_dir, args.backbone, args.img_size, total_time, history, metrics_summary, loader.class_names)

    # Save output labels file
    labels_file = os.path.join(cfg.data.get("logs_dir", "logs"), "output_labels.txt")
    os.makedirs(os.path.dirname(labels_file), exist_ok=True)
    with open(labels_file, "w", encoding="utf-8") as f:
        f.write("\n".join(loader.class_names) + "\n")

    # Save training config metadata file
    config_file = os.path.join(cfg.data.get("logs_dir", "logs"), "training_config.json")
    with open(config_file, "w", encoding="utf-8") as f:
        json.dump({
            "class_names": loader.class_names,
            "img_size": args.img_size,
            "num_classes": loader.num_classes,
            "val_accuracy": float(metrics_summary.get("overall_accuracy", 0.0))
        }, f, indent=2)

    logger.info("=" * 70)
    logger.info("TRAINING SUCCESSFULLY COMPLETED!")
    logger.info(f"Final Validation Accuracy: {metrics_summary['overall_accuracy']*100:.2f}%")
    logger.info(f"Model saved to 'logs/sign_language_model.keras'")
    logger.info("=" * 70)

if __name__ == "__main__":
    main()