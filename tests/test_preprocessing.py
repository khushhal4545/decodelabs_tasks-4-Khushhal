"""
test_preprocessing.py
----------------------
Unit tests for the pre-processing pipeline (Step 2 of the Gatekeeper
Rule: "Demonstrable execution of Grayscale conversion and Adaptive
Thresholding to separate foreground from noise").
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from preprocessing import (
    adaptive_threshold,
    denoise,
    deskew,
    preprocess_for_ocr,
    to_grayscale,
)


@pytest.fixture
def color_image():
    """A small synthetic BGR image with a clear black/white split."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:, 50:] = 255
    return img


@pytest.fixture
def gray_image(color_image):
    return to_grayscale(color_image)


def test_to_grayscale_collapses_channels(color_image):
    gray = to_grayscale(color_image)
    assert gray.ndim == 2
    assert gray.shape == color_image.shape[:2]


def test_to_grayscale_is_idempotent(gray_image):
    """Running grayscale conversion on an already-gray image should
    return it unchanged, not raise."""
    result = to_grayscale(gray_image)
    assert result.ndim == 2
    assert np.array_equal(result, gray_image)


def test_denoise_preserves_shape_and_dtype(gray_image):
    blurred = denoise(gray_image)
    assert blurred.shape == gray_image.shape
    assert blurred.dtype == gray_image.dtype


def test_denoise_accepts_even_kernel_size(gray_image):
    """The function must silently round an even kernel size up to the
    nearest odd number, since cv2.GaussianBlur requires odd kernels."""
    blurred = denoise(gray_image, kernel_size=4)
    assert blurred.shape == gray_image.shape


def test_deskew_preserves_shape(gray_image):
    result = deskew(gray_image)
    assert result.shape == gray_image.shape


def test_deskew_handles_blank_image():
    """An all-black image has no foreground pixels to estimate an
    angle from -- this must return gracefully, not raise."""
    blank = np.zeros((50, 50), dtype=np.uint8)
    result = deskew(blank)
    assert result.shape == blank.shape


def test_adaptive_threshold_is_binary(gray_image):
    binarized, cutoff = adaptive_threshold(gray_image)
    unique_values = set(np.unique(binarized).tolist())
    assert unique_values.issubset({0, 255})
    assert isinstance(cutoff, float)


def test_adaptive_threshold_cutoff_in_valid_range(gray_image):
    _, cutoff = adaptive_threshold(gray_image)
    assert 0.0 <= cutoff <= 255.0


def test_preprocess_for_ocr_returns_all_stages(color_image):
    stages = preprocess_for_ocr(color_image)
    expected_keys = {
        "original",
        "grayscale",
        "blurred",
        "deskewed",
        "binarized",
        "otsu_cutoff",
    }
    assert expected_keys.issubset(stages.keys())
    assert stages["grayscale"].ndim == 2
    assert stages["binarized"].ndim == 2
