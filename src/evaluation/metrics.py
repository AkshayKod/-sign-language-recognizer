import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any, Tuple
from sklearn.metrics import (
    classification_report, confusion_matrix, precision_recall_fscore_support,
    roc_curve, auc
)
from src.config import cfg
from src.utils.logger import logger

class MetricsEvaluator:
    """
    Comprehensive evaluation metrics generator.
    Calculates Precision, Recall, F1-Score, Confusion Matrix, ROC curves,
    per-class accuracy charts, and exports structured reports.
    """
    def __init__(self, class_names: List[str] = None, output_dir: str = None):
        self.class_names = class_names or cfg.data.get("class_names", [])
        self.output_dir = output_dir or cfg.data.get("output_dir", "output")
        os.makedirs(self.output_dir, exist_ok=True)

    def evaluate_predictions(
        self,
        y_true: np.ndarray,
        y_pred_probs: np.ndarray,
        fold: str = "final"
    ) -> Dict[str, Any]:
        """
        Evaluates model predictions and generates visualizations + text reports.
        Args:
            y_true: Ground truth class indices (N,) or one-hot (N, C).
            y_pred_probs: Model predicted probabilities (N, C).
            fold: Identifier tag for fold or overall run.
        """
        if len(y_true.shape) > 1:
            y_true = np.argmax(y_true, axis=1)

        y_pred = np.argmax(y_pred_probs, axis=1)
        num_classes = len(self.class_names)

        # 1. Classification Report & Metrics
        labels_list = list(range(num_classes))
        report_dict = classification_report(
            y_true, y_pred, labels=labels_list, target_names=self.class_names, output_dict=True, zero_division=0
        )
        report_text = classification_report(
            y_true, y_pred, labels=labels_list, target_names=self.class_names, zero_division=0
        )

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="weighted", zero_division=0
        )
        overall_acc = float(np.mean(y_true == y_pred))

        logger.info(
            f"[{fold.upper()}] Overall Accuracy: {overall_acc * 100:.2f}% | "
            f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}"
        )

        # Save classification report text
        txt_path = os.path.join(self.output_dir, f"classification_report_{fold}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(report_text)

        # 2. Confusion Matrix
        cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
        self.plot_confusion_matrix(cm, fold)

        # 3. Per-class Accuracy Plot
        per_class_acc = cm.diagonal() / np.maximum(1, cm.sum(axis=1))
        self.plot_per_class_accuracy(per_class_acc, fold)

        # 4. ROC Curves & AUC
        self.plot_roc_curves(y_true, y_pred_probs, fold)

        # Summary Metrics JSON
        metrics_summary = {
            "fold": fold,
            "overall_accuracy": overall_acc,
            "weighted_precision": float(precision),
            "weighted_recall": float(recall),
            "weighted_f1_score": float(f1),
            "per_class_accuracy": {name: float(acc) for name, acc in zip(self.class_names, per_class_acc)}
        }

        json_path = os.path.join(self.output_dir, f"metrics_{fold}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metrics_summary, f, indent=2)

        return metrics_summary

    def plot_confusion_matrix(self, cm: np.ndarray, fold: str):
        """Generates Seaborn heatmap for confusion matrix."""
        fig, ax = plt.subplots(figsize=(14, 12))
        sns.heatmap(
            cm, annot=False, fmt="d", cmap="Blues",
            xticklabels=self.class_names, yticklabels=self.class_names, ax=ax
        )
        ax.set_title(f"Confusion Matrix ({fold.upper()})", fontsize=16, fontweight="bold")
        ax.set_xlabel("Predicted Class", fontsize=12)
        ax.set_ylabel("True Class", fontsize=12)
        plt.tight_layout()

        save_path = os.path.join(self.output_dir, f"confusion_matrix_{fold}.png")
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
        logger.info(f"Saved Confusion Matrix plot -> {save_path}")

    def plot_per_class_accuracy(self, per_class_acc: np.ndarray, fold: str):
        """Generates per-class accuracy bar chart."""
        fig, ax = plt.subplots(figsize=(14, 6))
        bars = ax.bar(self.class_names, per_class_acc * 100, color="#3498db")
        ax.set_title(f"Per-Class Accuracy ({fold.upper()})", fontsize=14, fontweight="bold")
        ax.set_ylabel("Accuracy (%)", fontsize=12)
        ax.set_xlabel("Class", fontsize=12)
        ax.set_ylim(0, 105)
        ax.axhline(99.0, color="r", linestyle="--", label="99% Target Goal")
        ax.legend()
        plt.tight_layout()

        save_path = os.path.join(self.output_dir, f"per_class_accuracy_{fold}.png")
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
        logger.info(f"Saved Per-Class Accuracy plot -> {save_path}")

    def plot_roc_curves(self, y_true: np.ndarray, y_pred_probs: np.ndarray, fold: str):
        """Generates multi-class ROC curve plots."""
        fig, ax = plt.subplots(figsize=(10, 8))
        one_hot_y = np.eye(len(self.class_names))[y_true]

        macro_auc = 0.0
        for i, name in enumerate(self.class_names):
            if i < y_pred_probs.shape[1]:
                fpr, tpr, _ = roc_curve(one_hot_y[:, i], y_pred_probs[:, i])
                roc_auc = auc(fpr, tpr)
                macro_auc += roc_auc
                if i % 4 == 0:  # Sub-sample lines for visual clarity
                    ax.plot(fpr, tpr, lw=1.5, label=f"Class {name} (AUC={roc_auc:.3f})")

        ax.plot([0, 1], [0, 1], "k--", lw=1.5)
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title(f"Multi-Class ROC Curves ({fold.upper()})", fontsize=14, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8)
        plt.tight_layout()

        save_path = os.path.join(self.output_dir, f"roc_curves_{fold}.png")
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
        logger.info(f"Saved ROC curves plot -> {save_path}")
