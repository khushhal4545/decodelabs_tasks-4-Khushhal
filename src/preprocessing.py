"""
preprocessing.py
-----------------
The Logic Skeleton: Systematic Image Pre-Processing.

Raw visual data is cluttered with shadows, chromatic noise, and uneven
lighting. This module implements the three-step pipeline required by
Project 4 before any recognition model sees the image:

    1. Grayscale Conversion  -> collapses the 3D RGB matrix into a 1D
                                 intensity matrix, removing distracting
                                 color data.
    2. Gaussian Blur         -> smooths the image to eliminate
                                 micro-imperfections and artifact noise.
    3. Deskewing             -> calculates rotation angle and snaps
                                 tilted text back to a horizontal baseline.

A final Adaptive Thresholding step (Otsu's Method) forces every pixel
to commit to pure black or white, which is what gives OCR engines like
Tesseract clean character contours to read.
"""

from __future__ import annotations

import cv2
import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Step 1: Grayscale Conversion.

    Collapses the 3-channel (B, G, R) matrix into a single intensity
    channel. This removes color noise that is irrelevant to shape /
    character recognition.
    """
    if len(image.shape) == 2:
        # Already single-channel.
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def denoise(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Step 2: Gaussian Blur.

    Smooths high-frequency noise (sensor grain, JPEG artifacts) while
    preserving the larger structures (edges, letterforms) that the
    recognition models actually rely on.
    """
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    return cv2.GaussianBlur(image, (k, k), 0)


def deskew(image: np.ndarray) -> np.ndarray:
    """Step 3: Deskewing.

    Calculates the dominant rotation angle of the foreground content
    and rotates the image back to a horizontal baseline. Many scanned
    documents and phone photos are tilted by a few degrees, which
    measurably hurts OCR accuracy.
    """
    # Work on a thresholded copy purely to estimate the angle; we
    # rotate the *original* grayscale image, not this throwaway mask.
    inverted = cv2.bitwise_not(image)
    coords = np.column_stack(np.where(inverted > 0))

    if coords.shape[0] < 10:
        # Not enough foreground pixels to estimate a reliable angle.
        return image

    angle = cv2.minAreaRect(coords)[-1]

    # cv2.minAreaRect returns angles in [-90, 0); normalize to a small
    # correction angle so we don't rotate a "barely tilted" page by 90.
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        rotation_matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated


def adaptive_threshold(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Adaptive Thresholding: Forcing the Binary Decision.

    Uses Otsu's Method to automatically compute the optimal cutoff
    intensity, then forces every pixel to one side of that line:

        IF pixel_intensity >= cutoff THEN pixel = 255 (white)
        IF pixel_intensity <  cutoff THEN pixel = 0   (black)

    Returns the binarized image and the cutoff value Otsu selected,
    since reporting that number is part of "Pre-Processing Integrity"
    validation.
    """
    cutoff, binarized = cv2.threshold(
        image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return binarized, cutoff


def preprocess_for_ocr(image: np.ndarray) -> dict[str, np.ndarray]:
    """Runs the full OCR pre-processing pipeline and returns every
    intermediate stage, so callers (or the CLI) can display / save
    each step for "Visual Confirmation" purposes.
    """
    gray = to_grayscale(image)
    blurred = denoise(gray)
    deskewed = deskew(blurred)
    binarized, cutoff = adaptive_threshold(deskewed)

    return {
        "original": image,
        "grayscale": gray,
        "blurred": blurred,
        "deskewed": deskewed,
        "binarized": binarized,
        "otsu_cutoff": cutoff,
    }
