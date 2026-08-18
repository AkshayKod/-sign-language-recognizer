"""
Sign Language Dataset Sanitization Script
==========================================
Audits dataset images for corruption, Laplacian blurriness, dHash duplicates,
and feature centroid distance outliers.

Usage:
    python clean_dataset.py
    python clean_dataset.py --dataset_dir dataset --output_dir dataset_cleaned
    python clean_dataset.py --dry_run
"""

import argparse
import sys
from src.dataset.cleaner import DatasetCleaner
from src.utils.logger import logger

def main():
    parser = argparse.ArgumentParser(description="Sanitize Sign Language Dataset")
    parser.add_argument("--dataset_dir", default="dataset", help="Source dataset directory")
    parser.add_argument("--output_dir", default="dataset_cleaned", help="Target clean dataset directory")
    parser.add_argument("--dry_run", action="store_true", help="Audit without writing output directory")
    args = parser.parse_args()

    cleaner = DatasetCleaner(dataset_dir=args.dataset_dir, output_dir=args.output_dir)
    stats = cleaner.sanitize(dry_run=args.dry_run)
    logger.info("Dataset sanitization completed successfully.")

if __name__ == "__main__":
    main()
