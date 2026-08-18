import tensorflow as tf
from typing import Tuple
from src.config import cfg
from src.utils.logger import logger
from src.models.head import build_classification_head

class ModelFactory:
    """
    Factory for instantiating deep learning vision backbones with ImageNet weights,
    preprocessing functions, custom classification head, and AdamW optimization.
    """
    SUPPORTED_MODELS = ["MobileNetV2", "EfficientNetB0", "EfficientNetB2", "EfficientNetV2B0", "ConvNeXtTiny"]

    @classmethod
    def get_backbone(cls, model_name: str, input_shape: Tuple[int, int, int]):
        """Instantiate backbone vision model with ImageNet pre-trained weights and preprocessor."""
        if model_name == "MobileNetV2":
            base = tf.keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights="imagenet")
            preprocess_fn = tf.keras.applications.mobilenet_v2.preprocess_input
        elif model_name == "EfficientNetB0":
            base = tf.keras.applications.EfficientNetB0(input_shape=input_shape, include_top=False, weights="imagenet")
            preprocess_fn = tf.keras.applications.efficientnet.preprocess_input
        elif model_name == "EfficientNetB2":
            base = tf.keras.applications.EfficientNetB2(input_shape=input_shape, include_top=False, weights="imagenet")
            preprocess_fn = tf.keras.applications.efficientnet.preprocess_input
        elif model_name == "EfficientNetV2B0":
            base = tf.keras.applications.EfficientNetV2B0(input_shape=input_shape, include_top=False, weights="imagenet")
            preprocess_fn = tf.keras.applications.efficientnet_v2.preprocess_input
        elif model_name == "ConvNeXtTiny":
            base = tf.keras.applications.ConvNeXtTiny(input_shape=input_shape, include_top=False, weights="imagenet")
            preprocess_fn = tf.keras.applications.convnext.preprocess_input
        else:
            raise ValueError(f"Unsupported model name '{model_name}'. Choose from: {cls.SUPPORTED_MODELS}")

        return base, preprocess_fn

    @classmethod
    def create_model(
        cls,
        model_name: str = None,
        img_size: int = None,
        num_classes: int = None,
        learning_rate: float = None,
        trainable_backbone: bool = False
    ) -> Tuple[tf.keras.Model, tf.keras.Model]:
        """
        Constructs and compiles deep learning model with specified backbone and head.
        Returns:
            model (tf.keras.Model): Full compiled Keras model.
            base_model (tf.keras.Model): Base vision backbone model for fine-tuning.
        """
        model_name = model_name or cfg.models.get("default_backbone", "EfficientNetV2B0")
        img_size = img_size or cfg.data.get("img_size", 256)
        num_classes = num_classes or cfg.data.get("num_classes", 36)
        lr = learning_rate or cfg.training.get("learning_rate", 1e-3)
        weight_decay = cfg.training.get("weight_decay", 1e-4)
        label_smoothing = cfg.training.get("label_smoothing", 0.1)

        logger.info(f"Constructing Architecture: Backbone={model_name}, Resolution={img_size}x{img_size}, Classes={num_classes}")

        input_shape = (img_size, img_size, 3)
        base_model, preprocess_fn = cls.get_backbone(model_name, input_shape)
        base_model.trainable = trainable_backbone

        inputs = tf.keras.Input(shape=input_shape, name="image_input")
        x = preprocess_fn(inputs)
        x = base_model(x, training=trainable_backbone)
        outputs = build_classification_head(x, num_classes)

        model = tf.keras.Model(inputs, outputs, name=f"SignLanguage_{model_name}")

        # AdamW Optimizer with Weight Decay
        opt_name = cfg.training.get("optimizer", "adamw").lower()
        if opt_name == "adamw":
            try:
                optimizer = tf.keras.optimizers.experimental.AdamW(learning_rate=lr, weight_decay=weight_decay)
            except AttributeError:
                optimizer = tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=weight_decay)
        else:
            optimizer = tf.keras.optimizers.Adam(learning_rate=lr)

        model.compile(
            optimizer=optimizer,
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
            metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_accuracy")]
        )

        return model, base_model
