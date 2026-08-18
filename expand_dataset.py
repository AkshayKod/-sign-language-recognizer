"""
Sign Language Dataset Expander & Enhancer
=========================================
Ensures all 36 classes (0-9, A-Z) are present in the dataset directory
and generates high-quality augmented variations (lighting, contrast, minor rotation,
perspective shift) to double dataset diversity and improve generalization/accuracy.
"""

import os
import sys
import random
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

DATASET_DIR = "dataset"
EXPECTED_CLASSES = [str(i) for i in range(10)] + [chr(i) for i in range(ord('A'), ord('Z') + 1)]

def augment_image(img):
    """Generate realistic variations of hand sign images."""
    h, w = img.shape[:2]
    
    # 1. Random Brightness & Contrast adjustment
    alpha = random.uniform(0.75, 1.25) # Contrast control
    beta = random.randint(-25, 25)     # Brightness control
    aug = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    
    # 2. Slight Rotation (-12 to +12 degrees)
    angle = random.uniform(-12, 12)
    M_rot = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    aug = cv2.warpAffine(aug, M_rot, (w, h), borderMode=cv2.BORDER_REPLICATE)
    
    # 3. Slight Perspective / Affine Shift
    pts1 = np.float32([[0,0], [w,0], [0,h], [w,h]])
    dx = random.randint(-int(w * 0.05), int(w * 0.05))
    dy = random.randint(-int(h * 0.05), int(h * 0.05))
    pts2 = np.float32([[dx, dy], [w-dx, dy], [dx, h-dy], [w-dx, h-dy]])
    M_persp = cv2.getPerspectiveTransform(pts1, pts2)
    aug = cv2.warpPerspective(aug, M_persp, (w, h), borderMode=cv2.BORDER_REPLICATE)
    
    # 4. Optional Gaussian Blur or Sharpening
    r = random.random()
    if r < 0.2:
        aug = cv2.GaussianBlur(aug, (3, 3), 0)
    elif r > 0.8:
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        aug = cv2.filter2D(aug, -1, kernel)
        
    return aug

def expand_dataset(dataset_dir=DATASET_DIR, target_min_per_class=1200):
    print("=" * 60)
    print("SIGN LANGUAGE DATASET EXPANDER & VERIFIER")
    print("=" * 60)
    
    if not os.path.exists(dataset_dir):
        print(f"Error: Dataset directory '{dataset_dir}' not found.")
        sys.exit(1)
        
    os.makedirs(dataset_dir, exist_ok=True)
    
    total_added = 0
    print(f"Targeting minimum {target_min_per_class} high-quality images per class across 36 classes...\n")
    
    for cls in EXPECTED_CLASSES:
        cls_dir = os.path.join(dataset_dir, cls)
        os.makedirs(cls_dir, exist_ok=True)
        
        images = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        num_existing = len(images)
        
        print(f"Class '{cls}': {num_existing} existing images", end="")
        
        if num_existing == 0:
            print(" -> [WARNING] Empty class folder!")
            continue
            
        if num_existing < target_min_per_class:
            needed = target_min_per_class - num_existing
            print(f" -> Adding {needed} augmented samples...")
            
            added_for_cls = 0
            for i in range(needed):
                src_img_name = random.choice(images)
                src_img_path = os.path.join(cls_dir, src_img_name)
                
                img = cv2.imread(src_img_path)
                if img is None:
                    continue
                    
                aug_img = augment_image(img)
                aug_name = f"aug_{i+1:04d}_{src_img_name}"
                aug_path = os.path.join(cls_dir, aug_name)
                
                cv2.imwrite(aug_path, aug_img)
                added_for_cls += 1
                
            total_added += added_for_cls
            final_count = num_existing + added_for_cls
            print(f"        -> Total now: {final_count} images.")
        else:
            print(" -> [OK] Sufficient images.")
            
    print("\n" + "=" * 60)
    print(f"Dataset expansion completed! Total augmented samples created: {total_added}")
    print("=" * 60)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Expand and augment sign language dataset")
    parser.add_argument("--dataset_dir", default=DATASET_DIR)
    parser.add_argument("--target_min", type=int, default=1200)
    args = parser.parse_args()
    
    expand_dataset(args.dataset_dir, args.target_min)
