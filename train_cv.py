"""
Sign Language Alphabet Recognizer - 5-Fold Cross Validation & Benchmark Suite
=============================================================================
Runs Stratified 5-Fold Cross Validation across candidate vision backbones
(MobileNetV2, EfficientNetB0, EfficientNetB2, EfficientNetV2B0, ConvNeXtTiny)
and outputs comparative accuracy metrics to select the optimal model.

Usage:
    python train_cv.py
    python train_cv.py --folds 5 --models MobileNetV2 EfficientNetV2B0 ConvNeXtTiny
"""

import argparse
import sys
import os
from src.config import cfg
from src.utils.logger import logger
from src.training.cross_validation import CrossValidationOrchestrator

def main():
    parser = argparse.ArgumentParser(description="5-Fold Cross Validation & Model Benchmarking")
    parser.add_argument("--folds", type=int, default=cfg.data.get("cv_folds", 5), help="Number of CV folds")
    parser.add_argument("--models", nargs="+", default=cfg.models.get("candidate_backbones", ["MobileNetV2", "EfficientNetV2B0"]), help="List of model backbones to benchmark")
    args = parser.parse_args()

    logger.info("=" * 80)
    logger.info("STRATIFIED 5-FOLD CROSS VALIDATION & BENCHMARK SUITE")
    logger.info("=" * 80)

    orchestrator = CrossValidationOrchestrator(n_splits=args.folds, candidate_models=args.models)
    results = orchestrator.run_benchmark()

    logger.info("Benchmarking suite completed successfully.")

if __name__ == "__main__":
    main()
