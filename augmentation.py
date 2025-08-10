import os
import cv2
import albumentations as A
import numpy as np
from tqdm import tqdm
import random

# Define input & output paths
INPUT_DIR = "../data/raw/"  # Original raw data
OUTPUT_DIR = "../data/large_balanced_augmented/"  # New larger dataset

# Define target samples per class
TARGET_SAMPLES_PER_CLASS = 10000  # Adjust this as needed (e.g., 8000, 12000)

# Expanded augmentation pipeline for more variety
transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Rotate(limit=45, p=0.6),  # Wider rotation range
    A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.4),
    A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
    A.ShiftScaleRotate(shift_limit=0.15, scale_limit=0.15, rotate_limit=30, p=0.5),
    A.GaussianBlur(blur_limit=(3, 7), p=0.3),
    A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.3),
])

# Step 1: Get count of images per class
class_counts = {}
for blood_group in os.listdir(INPUT_DIR):
    class_counts[blood_group] = len(os.listdir(os.path.join(INPUT_DIR, blood_group)))

print(f"Original class counts: {class_counts}")
print(f"Target samples per class: {TARGET_SAMPLES_PER_CLASS}")

# Step 2: Augment all classes to reach target size
def increase_dataset_size():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    for blood_group in tqdm(os.listdir(INPUT_DIR), desc="Increasing dataset size"):
        input_folder = os.path.join(INPUT_DIR, blood_group)
        output_folder = os.path.join(OUTPUT_DIR, blood_group)

        if not os.path.exists(output_folder):
            os.makedirs(output_folder)

        images = os.listdir(input_folder)
        num_images = len(images)
        
        # Copy original images first
        for img_name in images:
            img_path = os.path.join(input_folder, img_name)
            img = cv2.imread(img_path)
            if img is not None:
                cv2.imwrite(os.path.join(output_folder, img_name), img)

        # Load original images into memory
        original_images = []
        for img_name in images:
            img_path = os.path.join(input_folder, img_name)
            img = cv2.imread(img_path)
            if img is not None:
                original_images.append(img)

        # Generate additional images to reach target
        additional_images_needed = TARGET_SAMPLES_PER_CLASS - num_images
        if additional_images_needed <= 0:
            print(f"Warning: {blood_group} already has {num_images} >= {TARGET_SAMPLES_PER_CLASS}")
            continue

        i = 0
        with tqdm(total=additional_images_needed, desc=f"Augmenting {blood_group}") as pbar:
            while additional_images_needed > 0 and original_images:
                img = random.choice(original_images)  # Randomly pick an image
                augmented = transform(image=img)['image']
                
                # Save augmented image
                output_path = os.path.join(output_folder, f"aug_{blood_group}_{i}.png")
                cv2.imwrite(output_path, augmented)
                additional_images_needed -= 1
                i += 1
                pbar.update(1)

# Run dataset size increase
increase_dataset_size()
print(f"Dataset increased to {TARGET_SAMPLES_PER_CLASS} samples per class in {OUTPUT_DIR}")