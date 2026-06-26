"""
object_detector.py
-------------------
Path 2: Object Detection with MobileNet-SSD.

The Backbone: MobileNet v3 uses depthwise separable convolutions to
filter input channels separately, optimized for high-speed, real-time
inference on edge devices with minimal compute requirements.

Step 1 (Blob Construction): we use cv2.dnn.blobFromImage, which
performs mean subtraction and scales the image to the network's
required 300x300 input dimensions.

The network does not output an image -- it outputs normalized spatial
coordinates (origin point X, Y plus dimensions W, H) which we scale by
the original image's pixel dimensions to draw the bounding box overlay.

Confidence Scores: every bounding box comes from a Softmax over all
classes -- it is the network's own statistical assessment of its
accuracy, not certainty. The 80% Confidence Filter ("The Gatekeeper
Rule") drops every detection below that threshold to avoid confident
false positives.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# The 20 VOC classes MobileNet-SSD (chuanqi305 / Caffe build) was
# trained on, plus the background class at index 0.
CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow", "diningtable", "dog", "horse",
    "motorbike", "person", "pottedplant", "sheep", "sofa", "train",
    "tvmonitor",
]

CONFIDENCE_GATE = 0.80  # "In Project 4, 80% is the absolute minimum standard."
INPUT_SIZE = (300, 300)  # required network dimensions
SCALE_FACTOR = 0.007843  # 1 / 127.5
MEAN_SUBTRACTION = 127.5


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple[int, int, int, int]  # x, y, w, h (pixel space)


@dataclass
class DetectionResult:
    detections: list[Detection] = field(default_factory=list)

    @property
    def passes_gate(self) -> bool:
        """True if at least one detection cleared the 80% gate."""
        return any(d.confidence >= CONFIDENCE_GATE for d in self.detections)

    @property
    def best_confidence(self) -> float:
        return max((d.confidence for d in self.detections), default=0.0)


class ObjectDetector:
    """Thin wrapper around cv2.dnn's MobileNet-SSD (Caffe) network."""

    def __init__(self, prototxt_path: str | Path, model_path: str | Path):
        prototxt_path, model_path = str(prototxt_path), str(model_path)
        if not Path(prototxt_path).exists():
            raise FileNotFoundError(f"Missing prototxt: {prototxt_path}")
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Missing weights: {model_path}")
        self.net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)

    def detect(
        self, image: np.ndarray, confidence_gate: float = CONFIDENCE_GATE
    ) -> DetectionResult:
        """Runs the Single Shot Detector forward pass and returns every
        detection that clears `confidence_gate`.

        if confidence >= 0.80:
            draw_box_and_label()
        else:
            drop_detection()
        """
        (h, w) = image.shape[:2]

        # Step 1: Blob Construction -- mean subtraction + resize to 300x300.
        blob = cv2.dnn.blobFromImage(
            image, SCALE_FACTOR, INPUT_SIZE, MEAN_SUBTRACTION
        )
        self.net.setInput(blob)
        raw = self.net.forward()  # shape: (1, 1, N, 7)

        result = DetectionResult()
        for i in range(raw.shape[2]):
            confidence = float(raw[0, 0, i, 2])
            if confidence < confidence_gate:
                continue  # The 80% Gate: drop_detection()

            class_id = int(raw[0, 0, i, 1])
            label = CLASSES[class_id] if class_id < len(CLASSES) else f"id_{class_id}"

            # Coordinates come back normalized [0, 1]; scale to pixels.
            box = raw[0, 0, i, 3:7] * np.array([w, h, w, h])
            (start_x, start_y, end_x, end_y) = box.astype(int)
            box_w, box_h = end_x - start_x, end_y - start_y

            result.detections.append(
                Detection(
                    label=label,
                    confidence=confidence,
                    box=(int(start_x), int(start_y), int(box_w), int(box_h)),
                )
            )
        return result


def draw_detection_overlay(image: np.ndarray, result: DetectionResult) -> np.ndarray:
    """draw_box_and_label(): renders every surviving detection as a
    labeled bounding box, for the "Visual Confirmation" deliverable.
    """
    overlay = image.copy()
    for det in result.detections:
        x, y, w, h = det.box
        color = (0, 200, 0)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 2)
        label = f"{det.label}: {det.confidence:.0%}"
        text_y = max(y - 8, 15)
        cv2.putText(
            overlay,
            label,
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
    return overlay
