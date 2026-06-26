"""
test_ocr_engine.py
-------------------
Unit tests for Path 1 (OCR). Uses the bundled sample_document.png so
these tests exercise the real Tesseract binary end-to-end rather than
mocking it -- this matches the project's "Library Integration" and
"Accuracy Benchmarking" gates.
"""

import sys
from pathlib import Path

import cv2
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ocr_engine import MIN_CONFIDENCE, OCRResult, draw_ocr_overlay, run_ocr

SAMPLE_DOC = Path(__file__).resolve().parent.parent / "sample_data" / "sample_document.png"


@pytest.fixture
def sample_image():
    if not SAMPLE_DOC.exists():
        pytest.skip(f"Sample document not found at {SAMPLE_DOC}")
    return cv2.imread(str(SAMPLE_DOC))


def test_run_ocr_returns_result(sample_image):
    result = run_ocr(sample_image)
    assert isinstance(result, OCRResult)


def test_run_ocr_extracts_expected_text(sample_image):
    result = run_ocr(sample_image, psm=6)
    assert "INVOICE" in result.full_text.upper()


def test_run_ocr_confidence_passes_gate(sample_image):
    """The sample document is clean enough that it should comfortably
    clear the project's 80% confidence gate."""
    result = run_ocr(sample_image, psm=6)
    assert result.mean_confidence >= MIN_CONFIDENCE
    assert result.passes_gate is True


def test_run_ocr_populates_word_boxes(sample_image):
    result = run_ocr(sample_image, psm=6)
    assert len(result.words) > 0
    for word in result.words:
        x, y, w, h = word.bbox
        assert w > 0 and h > 0


def test_draw_ocr_overlay_returns_color_image(sample_image):
    result = run_ocr(sample_image, psm=6)
    overlay = draw_ocr_overlay(sample_image, result)
    assert overlay.shape[2] == 3
    assert overlay.shape[:2] == sample_image.shape[:2]


def test_passes_gate_is_false_below_threshold():
    """passes_gate should be a pure function of mean_confidence, so we
    can test the boundary without needing a real low-quality image."""
    low_conf_result = OCRResult(full_text="blurry", mean_confidence=42.0)
    high_conf_result = OCRResult(full_text="clear", mean_confidence=95.0)
    assert low_conf_result.passes_gate is False
    assert high_conf_result.passes_gate is True
