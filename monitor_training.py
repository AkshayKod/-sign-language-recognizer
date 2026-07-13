#!/usr/bin/env python3
"""
Monitor training progress and notify when complete
Run this in a separate terminal to watch training progress
"""
import os
import time
import sys
from datetime import datetime

def check_files():
    """Check if model files exist"""
    graph_exists = os.path.exists("logs/output_graph.pb")
    labels_exists = os.path.exists("logs/output_labels.txt")
    return graph_exists and labels_exists

def get_file_size(filepath):
    """Get file size if exists"""
    if os.path.exists(filepath):
        size = os.path.getsize(filepath)
        return size / (1024 * 1024)  # Size in MB
    return 0

def main():
    print("=" * 60)
    print("Training Monitor - Sign Language Recognizer")
    print("=" * 60)
    print()
    print("Monitoring for model files...")
    print("Press Ctrl+C to stop monitoring")
    print()
    
    start_time = datetime.now()
    last_check = None
    
    try:
        while True:
            graph_size = get_file_size("logs/output_graph.pb")
            labels_size = get_file_size("logs/output_labels.txt")
            
            status = "COMPLETE!" if check_files() else "IN PROGRESS"
            elapsed = (datetime.now() - start_time).total_seconds() / 60
            
            print(f"\r[{datetime.now().strftime('%H:%M:%S')}] Status: {status} | "
                  f"Graph: {graph_size:.2f} MB | Labels: {labels_size:.2f} MB | "
                  f"Elapsed: {elapsed:.1f} min", end="", flush=True)
            
            if check_files():
                print("\n\n" + "=" * 60)
                print("✅ TRAINING COMPLETE!")
                print("=" * 60)
                print("\nModel files found:")
                print(f"  - logs/output_graph.pb ({graph_size:.2f} MB)")
                print(f"  - logs/output_labels.txt ({labels_size:.2f} MB)")
                print(f"\nTotal training time: {elapsed:.1f} minutes")
                print("\n🎉 You can now run the demo:")
                print("   .\\venv1\\Scripts\\python.exe classify_webcam.py")
                print("=" * 60)
                break
            
            time.sleep(10)  # Check every 10 seconds
            
    except KeyboardInterrupt:
        print("\n\nMonitoring stopped.")
        if check_files():
            print("✅ Model files are ready!")
        else:
            print("⏳ Training still in progress...")

if __name__ == "__main__":
    main()

