#!/usr/bin/env python3
"""
Quick setup checker for Sign Language Alphabet Recognizer
Run this script to verify everything is set up correctly for the demo.
"""

import os
import sys

def check_file_exists(filepath, description):
    """Check if a file exists and print status"""
    exists = os.path.exists(filepath)
    status = "[OK]" if exists else "[MISSING]"
    print(f"{status} {description}: {filepath}")
    return exists

def check_import(module_name):
    """Check if a Python module can be imported"""
    try:
        __import__(module_name)
        print(f"[OK] {module_name} is installed")
        return True
    except ImportError:
        print(f"[MISSING] {module_name} is NOT installed")
        return False

def main():
    print("=" * 60)
    print("Sign Language Alphabet Recognizer - Setup Checker")
    print("=" * 60)
    print()
    
    all_ok = True
    
    # Check Python version
    print("Python version:", sys.version.split()[0])
    if sys.version_info < (3, 7):
        print("[WARNING] Python 3.7+ recommended")
    print()
    
    # Check dependencies
    print("Checking dependencies...")
    deps = ['tensorflow', 'cv2', 'numpy']
    for dep in deps:
        if not check_import(dep):
            all_ok = False
    print()
    
    # Check model files
    print("Checking model files...")
    model_ok = check_file_exists("logs/output_graph.pb", "Trained model")
    labels_ok = check_file_exists("logs/output_labels.txt", "Labels file")
    
    if not model_ok or not labels_ok:
        all_ok = False
        print()
        print("[WARNING] Model files not found! You need to train the model first.")
        print("  Run: python train.py --output_graph=logs/output_graph.pb --output_labels=logs/output_labels.txt --image_dir=./dataset")
    print()
    
    # Check dataset
    print("Checking dataset...")
    dataset_ok = check_file_exists("dataset", "Dataset directory")
    if dataset_ok:
        # Count classes
        try:
            classes = [d for d in os.listdir("dataset") if os.path.isdir(os.path.join("dataset", d))]
            print(f"  Found {len(classes)} classes in dataset")
        except:
            pass
    else:
        all_ok = False
    print()
    
    # Check scripts
    print("Checking scripts...")
    scripts = [
        ("train.py", "Training script"),
        ("classify.py", "Image classification script"),
        ("classify_webcam.py", "Webcam demo script")
    ]
    for script, desc in scripts:
        if not check_file_exists(script, desc):
            all_ok = False
    print()
    
    # Final summary
    print("=" * 60)
    if all_ok:
        print("[SUCCESS] All checks passed! You're ready for the demo.")
        print()
        print("To run the webcam demo:")
        print("  python classify_webcam.py")
    else:
        print("[ERROR] Some issues found. Please fix them before the demo.")
        print()
        print("See SETUP.md for detailed instructions.")
    print("=" * 60)
    
    return 0 if all_ok else 1

if __name__ == "__main__":
    sys.exit(main())

