#!/usr/bin/env python3
"""Quick script to check if training is complete"""
import os
import sys

graph_exists = os.path.exists("logs/sign_language_model.keras")
labels_exists = os.path.exists("logs/output_labels.txt")

print("=" * 60)
print("Training Status Check")
print("=" * 60)
print()

if graph_exists and labels_exists:
    graph_size = os.path.getsize("logs/sign_language_model.keras") / (1024 * 1024)
    labels_size = os.path.getsize("logs/output_labels.txt") / 1024
    print("[SUCCESS] TRAINING COMPLETE!")
    print()
    print(f"Model file: logs/sign_language_model.keras ({graph_size:.2f} MB)")
    print(f"Labels file: logs/output_labels.txt ({labels_size:.2f} KB)")
    print()
    print("You can now run the demo:")
    print("   .\\venv1\\Scripts\\python.exe classify_webcam.py")
    sys.exit(0)
else:
    print("[WAITING] TRAINING NOT COMPLETE YET")
    print()
    if not graph_exists:
        print("[MISSING] logs/sign_language_model.keras")
    if not labels_exists:
        print("[MISSING] logs/output_labels.txt")
    print()
    print("Training is still in progress. Please wait...")
    print()
    print("Monitor progress with:")
    print("   python monitor_training.py")
    sys.exit(1)

