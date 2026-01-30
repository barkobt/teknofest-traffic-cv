"""Noise augmentation: white (salt) and black (pepper) noise."""

import numpy as np


def add_white_noise(img, intensity=255):
    """Add white (salt) noise: randomly adds white pixels."""
    noise = np.random.randint(0, 2, size=img.shape[:2]) * intensity
    noisy = np.clip(img.astype(np.int16) + noise.astype(np.int16), 0, 255)
    return noisy.astype(np.uint8)


def add_black_noise(img, intensity=255):
    """Add black (pepper) noise: randomly subtracts from pixels."""
    noise = np.random.randint(0, 2, size=img.shape[:2]) * intensity
    noisy = np.clip(img.astype(np.int16) - noise.astype(np.int16), 0, 255)
    return noisy.astype(np.uint8)
