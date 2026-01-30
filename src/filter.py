"""Filtering: median blur, Gaussian blur."""

import cv2


def median_blur(img, ksize=5):
    """Median blur - effective for salt-and-pepper noise."""
    if ksize % 2 == 0:
        ksize += 1
    return cv2.medianBlur(img, ksize)


def gaussian_blur(img, ksize=(3, 3), sigma=7):
    """Gaussian blur for smoothing (used before thresholding)."""
    return cv2.GaussianBlur(img, ksize, sigmaX=sigma)
