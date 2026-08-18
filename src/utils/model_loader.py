import os
import zipfile
import tempfile
import h5py
import numpy as np
import tensorflow as tf
from typing import Optional

from src.utils.logger import logger
from src.models.factory import ModelFactory

def load_model_safe(model_path: str) -> Optional[tf.keras.Model]:
    """
    Robustly loads a trained Keras model.
    Handles standard HDF5 (.h5 / .keras HDF5) model files with fallback paths.
    """
    candidate_paths = [model_path]
    h5_alt = os.path.splitext(model_path)[0] + ".h5"
    if h5_alt not in candidate_paths:
        candidate_paths.append(h5_alt)

    for path in candidate_paths:
        if not os.path.exists(path):
            continue
        try:
            model = tf.keras.models.load_model(path, compile=False)
            logger.info(f"Successfully loaded model from '{path}' using standard Keras loader.")
            return model
        except Exception as err:
            logger.warning(f"Could not load model from '{path}': {err}")

    logger.error(f"Failed to load model from any candidate path: {candidate_paths}")
    return None
