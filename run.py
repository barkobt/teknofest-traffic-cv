#!/usr/bin/env python3
"""Process traffic images: noise, filter, morphology, threshold."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# Paths
INPUT_DIR = Path(__file__).parent / "data" / "images"   # Your traffic images go here
OUTPUT_DIR = Path(__file__).parent / "data" / "output"  # Processed results are saved here

from src.utils import batch_process
from src.noise import add_white_noise, add_black_noise
from src.filter import median_blur
from src.morph import gradient, erosion, dilation, opening, closing
from src.threshold import adaptive_threshold


def main():
    if not INPUT_DIR.exists():
        print(f"Input folder not found: {INPUT_DIR}")
        print("Put your images in data/images/")
        sys.exit(1)

    print(f"Input:  {INPUT_DIR}")
    print(f"Output: {OUTPUT_DIR}")
    print()

    operations = [
        # noise/white  - adds white (salt) pixels for augmentation
        ("noise/white", add_white_noise),
        # noise/black  - adds black (pepper) pixels for augmentation
        ("noise/black", add_black_noise),
        # filtered     - median blur to reduce noise while keeping edges
        ("filtered", lambda img: median_blur(img, 5)),
        # morphology/gradient - highlights edges (dilation - erosion)
        ("morphology/gradient", lambda img: gradient(img, pre_blur=3)),
        # morphology/erosion - shrinks bright regions
        ("morphology/erosion", erosion),
        # morphology/dilation - expands bright regions
        ("morphology/dilation", dilation),
        # morphology/opening - removes small objects (erosion then dilation)
        ("morphology/opening", opening),
        # morphology/closing - fills small holes (dilation then erosion)
        ("morphology/closing", closing),
        # thresholded - binarizes image using local mean (handles varying light)
        ("thresholded", adaptive_threshold),
    ]

    total_ok, total_fail = 0, 0
    for subdir, fn in operations:
        out = OUTPUT_DIR / subdir
        ok, fail = batch_process(INPUT_DIR, out, fn)
        total_ok += ok
        total_fail += fail
        print(f"  {subdir}: {ok} ok, {fail} failed")

    print(f"\nDone. Processed {total_ok} images, {total_fail} failed")


if __name__ == "__main__":
    main()
