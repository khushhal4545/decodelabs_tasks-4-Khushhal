"""
test_object_detector.py
-------------------------
Unit tests for Path 2 (Object Detection). Uses the bundled
sample_scene.png (a real photograph) so these tests exercise the
actual MobileNet-SSD forward pass rather than mocking cv2.dnn.
"""

import sys
from pathlib import Path

import cv2
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from object_detector import (
    CONFIDENCE_GATE,
    DetectionResult,
    ObjectDetector,
    draw_detection_overlay,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROTOTXT = PROJECT_ROOT / "models" / "MobileNetSSD_deploy.prototxt"
WEIGHTS = PROJECT_ROOT / "models" / "MobileNetSSD_deploy.caffemodel"
SAMPLE_SCENE = PROJECT_ROOT / "sample_data" / "sample_scene.png"


@pytest.fixture(scope="module")
def detector():
    if not PROTOTXT.exists() or not WEIGHTS.exists():
        pytest.skip("MobileNet-SSD model files not found in models/")
    return ObjectDetector(PROTOTXT, WEIGHTS)


@pytest.fixture
def sample_image():
    if not SAMPLE_SCENE.exists():
        pytest.skip(f"Sample scene not found at {SAMPLE_SCENE}")
    return cv2.imread(str(SAMPLE_SCENE))


def test_detector_loads_model_files():
    det = ObjectDetector(PROTOTXT, WEIGHTS)
    assert det.net is not None


def test_detector_raises_on_missing_prototxt(tmp_path):
    fake_proto = tmp_path / "missing.prototxt"
    with pytest.raises(FileNotFoundError):
        ObjectDetector(fake_proto, WEIGHTS)


def test_detector_raises_on_missing_weights(tmp_path):
    fake_weights = tmp_path / "missing.caffemodel"
    with pytest.raises(FileNotFoundError):
        ObjectDetector(PROTOTXT, fake_weights)


def test_detect_returns_detection_result(detector, sample_image):
    result = detector.detect(sample_image)
    assert isinstance(result, DetectionResult)


def test_detect_finds_object_above_gate(detector, sample_image):
    """sample_scene.png is a real photo containing a clearly
    recognizable subject; it should produce at least one detection
    that clears the project's 80% confidence gate."""
    result = detector.detect(sample_image)
    assert result.passes_gate is True
    assert result.best_confidence >= CONFIDENCE_GATE


def test_detect_boxes_are_within_image_bounds(detector, sample_image):
    h, w = sample_image.shape[:2]
    result = detector.detect(sample_image)
    for det in result.detections:
        x, y, box_w, box_h = det.box
        assert 0 <= x <= w
        assert 0 <= y <= h


def test_custom_confidence_gate_filters_more_strictly(detector, sample_image):
    lenient = detector.detect(sample_image, confidence_gate=0.01)
    strict = detector.detect(sample_image, confidence_gate=0.99)
    assert len(lenient.detections) >= len(strict.detections)


def test_draw_detection_overlay_preserves_dimensions(detector, sample_image):
    result = detector.detect(sample_image)
    overlay = draw_detection_overlay(sample_image, result)
    assert overlay.shape == sample_image.shape


def test_passes_gate_boundary_logic():
    """passes_gate should be a pure function of the detections list."""
    from object_detector import Detection

    low = DetectionResult(detections=[Detection("dog", 0.45, (0, 0, 10, 10))])
    high = DetectionResult(detections=[Detection("cat", 0.95, (0, 0, 10, 10))])
    empty = DetectionResult(detections=[])
    assert low.passes_gate is False
    assert high.passes_gate is True
    assert empty.passes_gate is False
