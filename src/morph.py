"""Morphological operations: erosion, dilation, opening, closing, gradient."""

import cv2
import numpy as np


def _kernel(size=(5, 5)):
    return np.ones(size, dtype=np.uint8)


def erosion(img, kernel_size=(5, 5), iterations=1):
    return cv2.erode(img, _kernel(kernel_size), iterations=iterations)


def dilation(img, kernel_size=(5, 5), iterations=1):
    return cv2.dilate(img, _kernel(kernel_size), iterations=iterations)


def opening(img, kernel_size=(5, 5)):
    return cv2.morphologyEx(img, cv2.MORPH_OPEN, _kernel(kernel_size))


def closing(img, kernel_size=(5, 5)):
    return cv2.morphologyEx(img, cv2.MORPH_CLOSE, _kernel(kernel_size))


def gradient(img, kernel_size=(5, 5), pre_blur=3):
    """Morphological gradient - highlights edges."""
    if pre_blur:
        img = cv2.medianBlur(img, ksize=pre_blur if pre_blur % 2 else pre_blur + 1)
    return cv2.morphologyEx(img, cv2.MORPH_GRADIENT, _kernel(kernel_size))
