"""Adaptive thresholding for image binarization."""

import cv2
from .filter import gaussian_blur


def adaptive_threshold(img, block_size=11, c=8, pre_blur=True, blur_ksize=(3, 3), blur_sigma=7):
    """Adaptive threshold with local mean - handles varying lighting."""
    if pre_blur:
        img = gaussian_blur(img, ksize=blur_ksize, sigma=blur_sigma)
    if block_size % 2 == 0:
        block_size += 1
    return cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block_size, c)
