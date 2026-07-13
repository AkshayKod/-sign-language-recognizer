"""
Sign Language Alphabet Recognizer - Training Script
====================================================
Trains a MobileNetV2 model, tests on random images, and saves
all results to the 'output' folder as CSV and PDF reports.

Usage:
    python train.py
    python train.py --image_dir dataset --epochs 10
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from datetime import datetime

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for PDF generation
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import tensorflow as tf


# ===================================================================
# 1. BUILD DATASETS
# ===================================================================

def build_datasets(image_dir, img_size, batch_size, val_split, seed):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        image_dir,
        validation_split=val_split,
        subset="training",
        seed=seed,
        image_size=(img_size, img_size),
        batch_size=batch_size,
        label_mode="categorical",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        image_dir,
        validation_split=val_split,
        subset="validation",
        seed=seed,
        image_size=(img_size, img_size),
        batch_size=batch_size,
        label_mode="categorical",
    )
    class_names = train_ds.class_names
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    return train_ds, val_ds, class_names


# ===================================================================
# 2. BUILD MODEL
# ===================================================================

def build_model(num_classes, img_size, learning_rate):
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
    ], name="data_augmentation")

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(img_size, img_size, 3))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax",
                                     name="predictions")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


# ===================================================================
# 3. TEST ON RANDOM IMAGES
# ===================================================================

def test_random_images(model, dataset_dir, class_names, img_size, num_tests=10):
    """Pick random images from the full dataset and classify them."""
    results = []
    all_dirs = [d for d in os.listdir(dataset_dir)
                if os.path.isdir(os.path.join(dataset_dir, d))]

    for _ in range(num_tests):
        # Pick a random class
        true_label = random.choice(all_dirs)
        class_dir = os.path.join(dataset_dir, true_label)
        images = [f for f in os.listdir(class_dir)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if not images:
            continue

        # Pick a random image
        img_name = random.choice(images)
        img_path = os.path.join(class_dir, img_name)

        # Predict
        img = tf.keras.utils.load_img(img_path, target_size=(img_size, img_size))
        img_array = np.expand_dims(tf.keras.utils.img_to_array(img), 0)
        pred = model.predict(img_array, verbose=0)[0]
        pred_idx = int(np.argmax(pred))
        pred_label = class_names[pred_idx]
        confidence = float(pred[pred_idx]) * 100
        correct = pred_label == true_label

        results.append({
            "image": img_path,
            "true_label": true_label,
            "predicted_label": pred_label,
            "confidence": confidence,
            "correct": correct,
        })

    return results


# ===================================================================
# 4. SAVE CSV REPORT
# ===================================================================

def save_csv_report(output_dir, training_history, test_results, args, total_time):
    """Save training history and test results to CSV files."""

    # --- Training history CSV ---
    history_csv = os.path.join(output_dir, "training_history.csv")
    with open(history_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_accuracy",
                         "val_loss", "val_accuracy"])
        epochs = len(training_history["loss"])
        for i in range(epochs):
            writer.writerow([
                i + 1,
                f"{training_history['loss'][i]:.4f}",
                f"{training_history['accuracy'][i]:.4f}",
                f"{training_history['val_loss'][i]:.4f}",
                f"{training_history['val_accuracy'][i]:.4f}",
            ])
    print(f"  [CSV] Training history -> {history_csv}")

    # --- Test results CSV ---
    test_csv = os.path.join(output_dir, "test_results.csv")
    with open(test_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "true_label", "predicted_label",
                         "confidence_%", "correct"])
        for r in test_results:
            writer.writerow([
                r["image"], r["true_label"], r["predicted_label"],
                f"{r['confidence']:.2f}", r["correct"],
            ])
    print(f"  [CSV] Test results     -> {test_csv}")

    return history_csv, test_csv


# ===================================================================
# 5. SAVE PDF REPORT
# ===================================================================

def save_pdf_report(output_dir, training_history, test_results, args,
                    total_time, class_names):
    """Generate a multi-page PDF report with charts and tables."""

    pdf_path = os.path.join(output_dir, "training_report.pdf")

    with PdfPages(pdf_path) as pdf:

        # --- PAGE 1: Title + Training Summary ---
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis("off")
        title_text = "Sign Language Alphabet Recognizer\nTraining Report"
        ax.text(0.5, 0.88, title_text, transform=ax.transAxes,
                fontsize=22, fontweight="bold", ha="center", va="top",
                color="#2c3e50")
        ax.text(0.5, 0.78, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                transform=ax.transAxes, fontsize=11, ha="center",
                color="#7f8c8d")

        # Summary table
        epochs_total = len(training_history["loss"])
        final_train_acc = training_history["accuracy"][-1] * 100
        final_val_acc = training_history["val_accuracy"][-1] * 100
        final_val_loss = training_history["val_loss"][-1]
        test_correct = sum(1 for r in test_results if r["correct"])
        test_total = len(test_results)
        test_acc = (test_correct / test_total * 100) if test_total > 0 else 0

        summary_data = [
            ["Model", "MobileNetV2 (Transfer Learning)"],
            ["Image Size", f"{args.img_size} x {args.img_size}"],
            ["Dataset", args.image_dir],
            ["Classes", str(len(class_names))],
            ["Total Epochs", str(epochs_total)],
            ["Batch Size", str(args.batch_size)],
            ["Learning Rate", str(args.learning_rate)],
            ["Training Time", f"{total_time/60:.1f} minutes"],
            ["", ""],
            ["Final Train Accuracy", f"{final_train_acc:.2f}%"],
            ["Final Val Accuracy", f"{final_val_acc:.2f}%"],
            ["Final Val Loss", f"{final_val_loss:.4f}"],
            ["Random Test Accuracy", f"{test_correct}/{test_total} ({test_acc:.0f}%)"],
        ]

        table = ax.table(cellText=summary_data, colLabels=["Parameter", "Value"],
                         cellLoc="left", loc="center",
                         bbox=[0.1, 0.15, 0.8, 0.55])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        for key, cell in table.get_celld().items():
            if key[0] == 0:
                cell.set_facecolor("#2c3e50")
                cell.set_text_props(color="white", fontweight="bold")
            else:
                cell.set_facecolor("#ecf0f1" if key[0] % 2 == 0 else "white")
            cell.set_edgecolor("#bdc3c7")

        pdf.savefig(fig)
        plt.close()

        # --- PAGE 2: Training Curves ---
        fig, axes = plt.subplots(2, 1, figsize=(8.5, 11))
        fig.suptitle("Training Progress", fontsize=16, fontweight="bold",
                     color="#2c3e50", y=0.96)

        epochs_range = range(1, epochs_total + 1)

        # Accuracy plot
        axes[0].plot(epochs_range, [a*100 for a in training_history["accuracy"]],
                     "b-o", markersize=4, label="Train Accuracy", linewidth=2)
        axes[0].plot(epochs_range, [a*100 for a in training_history["val_accuracy"]],
                     "r-s", markersize=4, label="Val Accuracy", linewidth=2)
        axes[0].set_ylabel("Accuracy (%)", fontsize=12)
        axes[0].set_xlabel("Epoch", fontsize=12)
        axes[0].set_title("Model Accuracy", fontsize=13, fontweight="bold")
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)

        # Loss plot
        axes[1].plot(epochs_range, training_history["loss"],
                     "b-o", markersize=4, label="Train Loss", linewidth=2)
        axes[1].plot(epochs_range, training_history["val_loss"],
                     "r-s", markersize=4, label="Val Loss", linewidth=2)
        axes[1].set_ylabel("Loss", fontsize=12)
        axes[1].set_xlabel("Epoch", fontsize=12)
        axes[1].set_title("Model Loss", fontsize=13, fontweight="bold")
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        pdf.savefig(fig)
        plt.close()

        # --- PAGE 3: Random Test Results ---
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis("off")
        ax.text(0.5, 0.95, "Random Image Test Results",
                transform=ax.transAxes, fontsize=16, fontweight="bold",
                ha="center", color="#2c3e50")

        table_data = []
        for i, r in enumerate(test_results):
            img_name = os.path.basename(r["image"])
            status = "CORRECT" if r["correct"] else "WRONG"
            table_data.append([
                str(i+1), img_name, r["true_label"],
                r["predicted_label"], f"{r['confidence']:.1f}%", status
            ])

        if table_data:
            table = ax.table(
                cellText=table_data,
                colLabels=["#", "Image", "True Label", "Predicted", "Confidence", "Result"],
                cellLoc="center", loc="upper center",
                bbox=[0.02, 0.25, 0.96, 0.65])
            table.auto_set_font_size(False)
            table.set_fontsize(9)

            for key, cell in table.get_celld().items():
                if key[0] == 0:
                    cell.set_facecolor("#2c3e50")
                    cell.set_text_props(color="white", fontweight="bold")
                else:
                    row_data = table_data[key[0]-1] if key[0]-1 < len(table_data) else None
                    if row_data and row_data[5] == "CORRECT":
                        cell.set_facecolor("#d5f5e3" if key[0] % 2 == 0 else "#eafaf1")
                    elif row_data and row_data[5] == "WRONG":
                        cell.set_facecolor("#fadbd8" if key[0] % 2 == 0 else "#fdedec")
                    else:
                        cell.set_facecolor("white")
                cell.set_edgecolor("#bdc3c7")

            # Summary at bottom
            ax.text(0.5, 0.18,
                    f"Test Accuracy: {test_correct}/{test_total} = {test_acc:.0f}%",
                    transform=ax.transAxes, fontsize=14, fontweight="bold",
                    ha="center", color="#27ae60" if test_acc >= 70 else "#e74c3c")

        pdf.savefig(fig)
        plt.close()

        # --- PAGE 4: Sample Test Image with Prediction ---
        if test_results:
            r = test_results[0]  # Show first test result
            fig, axes = plt.subplots(1, 2, figsize=(8.5, 5))
            fig.suptitle("Sample Prediction", fontsize=16, fontweight="bold",
                         color="#2c3e50")

            # Show the input image
            try:
                img = plt.imread(r["image"])
                axes[0].imshow(img)
                axes[0].set_title(f"Input: {os.path.basename(r['image'])}\n"
                                  f"True Label: {r['true_label']}",
                                  fontsize=11, fontweight="bold")
                axes[0].axis("off")
            except Exception:
                axes[0].text(0.5, 0.5, "Image not available",
                            ha="center", va="center")
                axes[0].axis("off")

            # Show prediction bar chart (top 5 would need re-prediction,
            # so just show the result)
            colors = ["#27ae60" if r["correct"] else "#e74c3c"]
            axes[1].barh([r["predicted_label"]], [r["confidence"]],
                        color=colors, height=0.4)
            axes[1].set_xlim(0, 100)
            axes[1].set_xlabel("Confidence (%)")
            axes[1].set_title(f"Predicted: {r['predicted_label']} "
                              f"({r['confidence']:.1f}%)\n"
                              f"{'CORRECT' if r['correct'] else 'INCORRECT'}",
                              fontsize=11, fontweight="bold",
                              color="#27ae60" if r["correct"] else "#e74c3c")

            plt.tight_layout()
            pdf.savefig(fig)
            plt.close()

    print(f"  [PDF] Full report      -> {pdf_path}")
    return pdf_path


# ===================================================================
# MAIN
# ===================================================================

def main():
    p = argparse.ArgumentParser(description="Train Sign Language Model")
    p.add_argument("--image_dir",    default="dataset_mini")
    p.add_argument("--output_dir",   default="logs")
    p.add_argument("--model_name",   default="sign_language_model")
    p.add_argument("--img_size",     type=int, default=128)
    p.add_argument("--batch_size",   type=int, default=64)
    p.add_argument("--epochs",       type=int, default=8)
    p.add_argument("--learning_rate",type=float, default=0.001)
    p.add_argument("--fine_tune_epochs", type=int, default=3)
    p.add_argument("--fine_tune_lr", type=float, default=0.0001)
    p.add_argument("--fine_tune_at", type=int, default=100)
    p.add_argument("--val_split",    type=float, default=0.15)
    p.add_argument("--seed",         type=int, default=42)
    p.add_argument("--test_samples", type=int, default=10)
    args = p.parse_args()

    print("\n" + "=" * 60)
    print("  SIGN LANGUAGE ALPHABET - MODEL TRAINING")
    print("=" * 60)
    print(f"  TensorFlow : {tf.__version__}")
    print(f"  Image dir  : {args.image_dir}")
    print(f"  Img size   : {args.img_size} x {args.img_size}")
    print(f"  Batch size : {args.batch_size}")
    print(f"  Epochs     : {args.epochs} + {args.fine_tune_epochs} fine-tune")

    if not os.path.isdir(args.image_dir):
        print(f"\n  ERROR: '{args.image_dir}' not found!")
        print("  Run first:  python create_subset.py")
        sys.exit(1)

    # ---- 1. Load data ----
    print("\n  [1/6] Loading dataset...")
    train_ds, val_ds, class_names = build_datasets(
        args.image_dir, args.img_size, args.batch_size,
        args.val_split, args.seed)
    num_classes = len(class_names)
    print(f"  Classes: {num_classes}  |  Train batches: {len(train_ds)}  |  Val batches: {len(val_ds)}")

    # ---- 2. Build model ----
    print("\n  [2/6] Building MobileNetV2 model...")
    model, base_model = build_model(num_classes, args.img_size, args.learning_rate)
    trainable = sum(p.numpy().size for p in model.trainable_weights)
    total_params = sum(p.numpy().size for p in model.weights)
    print(f"  Trainable: {trainable:,}  |  Total: {total_params:,}")

    # ---- 3. Phase 1: Transfer learning ----
    print(f"\n  [3/6] Phase 1: Transfer learning ({args.epochs} epochs)...")
    t0 = time.time()

    history1 = model.fit(train_ds, validation_data=val_ds,
                         epochs=args.epochs, verbose=1)

    p1_time = time.time() - t0
    print(f"  Phase 1 done in {p1_time:.0f}s ({p1_time/60:.1f} min)")

    # ---- 4. Phase 2: Fine-tuning ----
    all_history = {k: list(v) for k, v in history1.history.items()}

    if args.fine_tune_epochs > 0:
        print(f"\n  [4/6] Phase 2: Fine-tuning ({args.fine_tune_epochs} epochs)...")
        base_model.trainable = True
        for layer in base_model.layers[:args.fine_tune_at]:
            layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=args.fine_tune_lr),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        t1 = time.time()
        history2 = model.fit(train_ds, validation_data=val_ds,
                             initial_epoch=args.epochs,
                             epochs=args.epochs + args.fine_tune_epochs,
                             verbose=1)
        p2_time = time.time() - t1
        print(f"  Phase 2 done in {p2_time:.0f}s ({p2_time/60:.1f} min)")

        # Merge histories
        for k, v in history2.history.items():
            all_history[k].extend(v)

    total_time = time.time() - t0

    # ---- 5. Evaluate + Save model ----
    print(f"\n  [5/6] Saving model and labels...")
    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    print(f"  Final validation accuracy: {val_acc*100:.2f}%")

    os.makedirs(args.output_dir, exist_ok=True)

    keras_path = os.path.join(args.output_dir, args.model_name + ".keras")
    model.save(keras_path)
    print(f"  Model  -> {keras_path}")

    labels_path = os.path.join(args.output_dir, "output_labels.txt")
    with open(labels_path, "w") as f:
        f.write("\n".join(class_names) + "\n")
    print(f"  Labels -> {labels_path}")

    # ---- 6. Test random images + generate reports ----
    print(f"\n  [6/6] Testing {args.test_samples} random images & generating reports...")

    # Use full dataset for testing if available, otherwise use training dir
    test_dir = "dataset" if os.path.isdir("dataset") else args.image_dir
    test_results = test_random_images(model, test_dir, class_names,
                                       args.img_size, args.test_samples)

    # Print test results
    print("\n  " + "-" * 56)
    print(f"  {'#':<4} {'Image':<20} {'True':<8} {'Pred':<8} {'Conf':>7}  {'Result'}")
    print("  " + "-" * 56)
    for i, r in enumerate(test_results):
        img_name = os.path.basename(r["image"])[:18]
        status = "OK" if r["correct"] else "MISS"
        print(f"  {i+1:<4} {img_name:<20} {r['true_label']:<8} "
              f"{r['predicted_label']:<8} {r['confidence']:>6.1f}%  {status}")

    correct = sum(1 for r in test_results if r["correct"])
    print("  " + "-" * 56)
    print(f"  Test accuracy: {correct}/{len(test_results)} "
          f"= {correct/len(test_results)*100:.0f}%")

    # Create output folder and save reports
    report_dir = os.path.join("output")
    os.makedirs(report_dir, exist_ok=True)

    save_csv_report(report_dir, all_history, test_results, args, total_time)
    save_pdf_report(report_dir, all_history, test_results, args,
                    total_time, class_names)

    # Also save config
    config = {
        "class_names": class_names,
        "img_size": args.img_size,
        "num_classes": num_classes,
        "val_accuracy": float(val_acc),
        "val_loss": float(val_loss),
        "total_training_time_seconds": total_time,
        "test_accuracy": correct / len(test_results) if test_results else 0,
    }
    config_path = os.path.join(report_dir, "training_config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    print(f"\n" + "=" * 60)
    print(f"  TRAINING COMPLETE!")
    print(f"  Train accuracy : {all_history['accuracy'][-1]*100:.2f}%")
    print(f"  Val accuracy   : {val_acc*100:.2f}%")
    print(f"  Test accuracy  : {correct}/{len(test_results)} ({correct/len(test_results)*100:.0f}%)")
    print(f"  Total time     : {total_time/60:.1f} min")
    print(f"  Model          : {keras_path}")
    print(f"  Reports folder : output/")
    print(f"    - training_history.csv")
    print(f"    - test_results.csv")
    print(f"    - training_report.pdf")
    print(f"=" * 60)
    print(f"\n  Run the demo:  python classify_webcam.py\n")


if __name__ == "__main__":
    main()