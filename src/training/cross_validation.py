import os
import time
import numpy as np
import tensorflow as tf
from typing import Dict, List, Any
from src.config import cfg
from src.utils.logger import logger
from src.dataset.loader import DatasetLoader
from src.training.trainer import ModelTrainer
from src.evaluation.metrics import MetricsEvaluator

class CrossValidationOrchestrator:
    """
    Orchestrates Stratified 5-Fold Cross-Validation and Multi-Model Benchmarking.
    Evaluates candidate backbones (MobileNetV2, EfficientNetB0, EfficientNetB2, EfficientNetV2B0, ConvNeXtTiny)
    and logs comparative validation metrics.
    """
    def __init__(self, n_splits: int = None, candidate_models: List[str] = None):
        self.n_splits = n_splits or cfg.data.get("cv_folds", 5)
        self.candidate_models = candidate_models or cfg.models.get(
            "candidate_backbones",
            ["MobileNetV2", "EfficientNetB0", "EfficientNetB2", "EfficientNetV2B0", "ConvNeXtTiny"]
        )
        self.loader = DatasetLoader()
        self.evaluator = MetricsEvaluator(class_names=self.loader.class_names)

    def run_cv_for_model(self, model_name: str) -> Dict[str, Any]:
        """Runs Stratified 5-Fold Cross-Validation for a single vision backbone architecture."""
        logger.info("=" * 70)
        logger.info(f"STARTING {self.n_splits}-FOLD CROSS VALIDATION FOR BACKBONE: {model_name}")
        logger.info("=" * 70)

        trainer = ModelTrainer(model_name=model_name)
        fold_accuracies = []
        all_true = []
        all_preds = []

        t0 = time.time()

        for fold, train_ds, val_ds in self.loader.get_kfold_splits(n_splits=self.n_splits):
            logger.info(f"\n>>> Executing Fold {fold}/{self.n_splits} for Backbone '{model_name}' <<<")

            model, history = trainer.train(
                train_ds=train_ds,
                val_ds=val_ds,
                class_labels=np.array(self.loader.labels),
                num_classes=self.loader.num_classes,
                fold=fold
            )

            # Gather Validation Predictions
            val_preds_list = []
            val_true_list = []

            for x_batch, y_batch in val_ds:
                preds = model.predict(x_batch, verbose=0)
                val_preds_list.append(preds)
                val_true_list.append(y_batch.numpy())

            y_preds_fold = np.concatenate(val_preds_list, axis=0)
            y_true_fold = np.concatenate(val_true_list, axis=0)

            # Evaluate fold performance
            fold_metrics = self.evaluator.evaluate_predictions(y_true_fold, y_preds_fold, fold=f"{model_name}_fold{fold}")
            fold_accuracies.append(fold_metrics["overall_accuracy"])

            all_true.append(y_true_fold)
            all_preds.append(y_preds_fold)

        total_time = time.time() - t0
        y_true_overall = np.concatenate(all_true, axis=0)
        y_preds_overall = np.concatenate(all_preds, axis=0)

        overall_metrics = self.evaluator.evaluate_predictions(y_true_overall, y_preds_overall, fold=f"{model_name}_overall")

        results = {
            "model_name": model_name,
            "fold_accuracies": fold_accuracies,
            "mean_accuracy": float(np.mean(fold_accuracies)),
            "std_accuracy": float(np.std(fold_accuracies)),
            "overall_metrics": overall_metrics,
            "total_time_seconds": total_time
        }

        logger.info(f"\nRESULTS FOR {model_name}: Mean Acc = {results['mean_accuracy']*100:.2f}% ± {results['std_accuracy']*100:.2f}%")
        return results

    def run_benchmark(self) -> Dict[str, Dict[str, Any]]:
        """Runs comparative benchmark suite across all candidate vision backbones."""
        logger.info("=" * 80)
        logger.info("STARTING MULTI-MODEL BENCHMARK COMPARISON SUITE")
        logger.info(f"Candidate Backbones: {', '.join(self.candidate_models)}")
        logger.info("=" * 80)

        benchmark_summary = {}
        for model_name in self.candidate_models:
            res = self.run_cv_for_model(model_name)
            benchmark_summary[model_name] = res

        # Sort candidate models by mean cross-validation accuracy
        sorted_models = sorted(benchmark_summary.items(), key=lambda x: x[1]["mean_accuracy"], reverse=True)

        logger.info("\n" + "=" * 80)
        logger.info("FINAL BENCHMARK COMPARISON SUMMARY")
        logger.info("=" * 80)
        logger.info(f"{'Rank':<6} {'Model Backbone':<20} {'Mean Val Acc (%)':<20} {'Std Dev (%)':<15} {'Total Time (min)':<18}")
        logger.info("-" * 80)

        for rank, (name, metrics) in enumerate(sorted_models, 1):
            logger.info(
                f"{rank:<6} {name:<20} {metrics['mean_accuracy']*100:>6.2f}%{'':<12} "
                f"±{metrics['std_accuracy']*100:>5.2f}%{'':<7} {metrics['total_time_seconds']/60:>6.1f} min"
            )

        logger.info("=" * 80)
        top_model = sorted_models[0][0]
        logger.info(f"SELECTED OPTIMAL VISION BACKBONE: {top_model}")

        return benchmark_summary
