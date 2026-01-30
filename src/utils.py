"""Utility functions for image I/O and batch processing."""

import cv2
from pathlib import Path


def load_image(path, grayscale=True):
    """Load image from path. Returns numpy array."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not load image: {path}")
    return img


def save_image(path, image):
    """Save image to path."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def batch_process(input_dir, output_dir, process_fn, extensions=(".jpg", ".jpeg", ".png")):
    """Process all images in input_dir and save to output_dir. Returns (success_count, fail_count)."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    success, failed = 0, 0
    paths = [p for p in input_dir.iterdir() if p.suffix.lower() in extensions]
    for path in paths:
        try:
            img = load_image(path)
            result = process_fn(img)
            save_image(output_dir / path.name, result)
            success += 1
        except Exception as e:
            print(f"Error processing {path.name}: {e}")
            failed += 1
    return success, failed
