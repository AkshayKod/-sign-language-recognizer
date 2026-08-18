import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List, Any
from src.utils.logger import logger

def plot_benchmark_comparison(results: Dict[str, Dict[str, Any]], save_path: str = "output/benchmark_comparison.png"):
    """Plot accuracy vs inference time for candidate architectures."""
    models = list(results.keys())
    accs = [results[m]["mean_accuracy"] * 100 for m in models]
    times = [results[m]["total_time_seconds"] / 60.0 for m in models]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    color = '#2980b9'
    ax1.set_xlabel('Model Backbone', fontsize=12, fontweight="bold")
    ax1.set_ylabel('Mean Validation Accuracy (%)', color=color, fontsize=12, fontweight="bold")
    bars = ax1.bar(models, accs, color=color, alpha=0.7, width=0.4)
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_ylim([85, 100])

    for bar in bars:
        height = bar.get_height()
        ax1.annotate(f'{height:.2f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontweight="bold")

    ax2 = ax1.twinx()
    color = '#e74c3c'
    ax2.set_ylabel('Training Time (Minutes)', color=color, fontsize=12, fontweight="bold")
    ax2.plot(models, times, color=color, marker='o', linewidth=2.5, markersize=8)
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title('Multi-Model Benchmark Comparison (Accuracy vs Training Speed)', fontsize=14, fontweight="bold")
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved benchmark comparison plot -> {save_path}")
