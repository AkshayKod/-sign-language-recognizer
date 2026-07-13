"""
Sign Language Alphabet Recognizer — Single Image Classifier
===========================================================
Classifies a single image using the trained Keras model.

Usage
-----
    python classify.py path/to/image.jpg
    python classify.py dataset/A/A1.jpg
"""

import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import tensorflow as tf

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL_PATH = "logs/sign_language_model.keras"
LABELS_PATH = "logs/output_labels.txt"
IMG_SIZE = 128  # must match training


def main():
    if len(sys.argv) < 2:
        print("Usage: python classify.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]

    if not os.path.isfile(image_path):
        print(f"ERROR: Image file not found: {image_path}")
        sys.exit(1)

    # Load labels
    if not os.path.isfile(LABELS_PATH):
        print(f"ERROR: Labels not found at {LABELS_PATH}")
        print("Train the model first:  python train.py")
        sys.exit(1)

    with open(LABELS_PATH) as f:
        label_lines = [line.strip() for line in f if line.strip()]

    # Load model
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at {MODEL_PATH}")
        print("Train the model first:  python train.py")
        sys.exit(1)

    print("Loading model...")
    model = tf.keras.models.load_model(MODEL_PATH)

    # Load & preprocess image
    img = tf.keras.utils.load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    predictions = model.predict(img_array, verbose=0)[0]
    top_k = predictions.argsort()[::-1]

    # Display results
    print("=" * 70)
    print(" " * 15 + "SIGN LANGUAGE RECOGNITION RESULTS")
    print("=" * 70)
    print(f"\nImage: {image_path}\n")
    print("-" * 70)
    print(f"{'Rank':<6} {'Letter':<12} {'Confidence':<15} {'Score':<15}")
    print("-" * 70)

    for rank, node_id in enumerate(top_k[:10], 1):
        label = label_lines[node_id]
        score = predictions[node_id]
        confidence = score * 100

        bar_length = int(confidence / 2)
        bar = "#" * bar_length + "-" * (50 - bar_length)

        print(f"{rank:<6} {label.upper():<12} {confidence:>6.2f}%{'':<8} {score:>6.5f}")
        if rank <= 3:
            print(f"{'':>18} [{bar}]")

    print("-" * 70)
    print(f"\nTop Prediction: {label_lines[top_k[0]].upper()} "
          f"({predictions[top_k[0]] * 100:.2f}% confidence)")
    print("=" * 70)


if __name__ == "__main__":
    main()
