import os
import time
import numpy as np
import tensorflow as tf
from typing import Dict, Any, Tuple, Optional
from sklearn.utils.class_weight import compute_class_weight
from src.config import cfg
from src.utils.logger import logger
from src.models.factory import ModelFactory

class ModelTrainer:
    """
    Advanced model training manager.
    Handles 2-Phase Training (Head transfer learning & backbone fine-tuning),
    mixed precision acceleration, balanced class weight computation, learning rate
    scheduling, and best model checkpoint persistence.
    """
    def __init__(self, model_name: str = None, output_dir: str = None, img_size: int = None):
        self.model_name = model_name or cfg.models.get("default_backbone", "EfficientNetV2B0")
        self.output_dir = output_dir or cfg.data.get("output_dir", "output")
        self.img_size = img_size or cfg.data.get("img_size", 256)
        os.makedirs(self.output_dir, exist_ok=True)
        self.logs_dir = cfg.data.get("logs_dir", "logs")
        os.makedirs(self.logs_dir, exist_ok=True)

        # Mixed precision training policy setup
        if cfg.system.get("mixed_precision", True):
            try:
                tf.keras.mixed_precision.set_global_policy("mixed_float16")
                logger.info("Global mixed precision policy set to 'mixed_float16'.")
            except Exception as e:
                logger.warning(f"Could not enable mixed precision: {e}")

    @staticmethod
    def calculate_class_weights(labels: np.ndarray, num_classes: int) -> Dict[int, float]:
        """Compute balanced class weights for dataset class imbalance mitigation."""
        unique_classes = np.unique(labels)
        weights = compute_class_weight(class_weight="balanced", classes=unique_classes, y=labels)
        class_weight_dict = {int(c): float(w) for c, w in zip(unique_classes, weights)}
        # Ensure default weight of 1.0 for missing class indices
        for i in range(num_classes):
            if i not in class_weight_dict:
                class_weight_dict[i] = 1.0
        return class_weight_dict

    def train(
        self,
        train_ds: tf.data.Dataset,
        val_ds: tf.data.Dataset,
        class_labels: np.ndarray = None,
        num_classes: int = 36,
        fold: Optional[int] = None
    ) -> Tuple[tf.keras.Model, Dict[str, Any]]:
        """
        Executes 2-Phase Training Protocol:
        Phase 1: Freeze vision backbone, train top classification head.
        Phase 2: Unfreeze top 60-80 layers of vision backbone with lower learning rate.
        """
        suffix = f"_fold{fold}" if fold is not None else ""
        checkpoint_path = os.path.join(self.logs_dir, f"{self.model_name}{suffix}_best.keras")

        # 1. Construct Model
        model, base_model = ModelFactory.create_model(
            model_name=self.model_name,
            img_size=self.img_size,
            num_classes=num_classes,
            learning_rate=cfg.training.get("learning_rate", 1e-3),
            trainable_backbone=False
        )

        class_weights = self.calculate_class_weights(class_labels, num_classes) if class_labels is not None else None

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=cfg.training.get("early_stopping_patience", 5),
                restore_best_weights=True,
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=cfg.training.get("reduce_lr_factor", 0.5),
                patience=cfg.training.get("reduce_lr_patience", 2),
                min_lr=1e-6,
                verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=checkpoint_path,
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1
            )
        ]

        # Phase 1: Transfer Learning on Top Classification Head
        epochs_p1 = cfg.training.get("epochs_phase1", 12)
        logger.info(f"--- Starting Phase 1: Transfer Learning ({epochs_p1} epochs) ---")
        t0 = time.time()
        history1 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs_p1,
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=1
        )
        p1_duration = time.time() - t0

        # Phase 2: Fine-Tuning Vision Backbone
        epochs_p2 = cfg.training.get("epochs_phase2", 8)
        combined_history = {k: list(v) for k, v in history1.history.items()}

        if epochs_p2 > 0 and base_model is not None:
            unfreeze_layers = cfg.training.get("fine_tune_unfreeze_layers", 70)
            logger.info(f"--- Starting Phase 2: Fine-Tuning Top {unfreeze_layers} Layers ({epochs_p2} epochs) ---")

            base_model.trainable = True
            total_layers = len(base_model.layers)
            freeze_until = max(0, total_layers - unfreeze_layers)
            for layer in base_model.layers[:freeze_until]:
                layer.trainable = False

            fine_tune_lr = cfg.training.get("fine_tune_learning_rate", 5e-5)
            
            # Recompile model with lower fine-tuning learning rate
            opt_name = cfg.training.get("optimizer", "adamw").lower()
            if opt_name == "adamw":
                try:
                    fine_tune_opt = tf.keras.optimizers.experimental.AdamW(learning_rate=fine_tune_lr, weight_decay=1e-4)
                except AttributeError:
                    fine_tune_opt = tf.keras.optimizers.AdamW(learning_rate=fine_tune_lr, weight_decay=1e-4)
            else:
                fine_tune_opt = tf.keras.optimizers.Adam(learning_rate=fine_tune_lr)

            model.compile(
                optimizer=fine_tune_opt,
                loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=cfg.training.get("label_smoothing", 0.05)),
                metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_accuracy")]
            )

            history2 = model.fit(
                train_ds,
                validation_data=val_ds,
                initial_epoch=len(history1.history["loss"]),
                epochs=len(history1.history["loss"]) + epochs_p2,
                callbacks=callbacks,
                class_weight=class_weights,
                verbose=1
            )

            for k, v in history2.history.items():
                combined_history[k].extend(v)

        total_duration = time.time() - t0
        logger.info(f"Model Training completed in {total_duration / 60:.2f} minutes.")

        # Save primary trained model
        primary_save_path = os.path.join(self.logs_dir, "sign_language_model.keras")
        model.save(primary_save_path)
        logger.info(f"Saved primary model file -> '{primary_save_path}'.")

        return model, combined_history
