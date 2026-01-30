"""Image blending for augmentation."""

import cv2


def blend(img1, img2, alpha=0.3, beta=0.7, gamma=0, size=(600, 600)):
    """Blend two images: alpha*img1 + beta*img2 + gamma."""
    if size:
        img1 = cv2.resize(img1, size)
        img2 = cv2.resize(img2, size)
    elif img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    return cv2.addWeighted(img1, alpha, img2, beta, gamma)
