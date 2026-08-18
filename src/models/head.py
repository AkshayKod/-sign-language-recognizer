import tensorflow as tf
from src.config import cfg

def build_classification_head(inputs: tf.Tensor, num_classes: int) -> tf.Tensor:
    """
    Attaches standardized, highly regularized classification head for transfer learning models.
    Compatible with mixed precision training by casting final output to float32.
    """
    units1 = cfg.models.get("dense_units_1", 512)
    units2 = cfg.models.get("dense_units_2", 256)
    drop1 = cfg.models.get("dropout_1", 0.4)
    drop2 = cfg.models.get("dropout_2", 0.3)
    l2_reg = cfg.models.get("l2_reg", 1e-4)

    x = tf.keras.layers.GlobalAveragePooling2D(name="avg_pool")(inputs)
    x = tf.keras.layers.BatchNormalization(name="head_bn")(x)
    x = tf.keras.layers.Dense(
        units1,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
        name="dense_512"
    )(x)
    x = tf.keras.layers.Dropout(drop1, name="dropout_1")(x)
    x = tf.keras.layers.Dense(
        units2,
        activation="relu",
        name="dense_256"
    )(x)
    x = tf.keras.layers.Dropout(drop2, name="dropout_2")(x)
    
    # Force float32 dtype for numerical stability when mixed precision is enabled
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(x)
    return outputs
