"""
ocr_engine.py
-------------
Path 1: Optical Character Recognition (OCR).

The Engine: pytesseract is the Python wrapper for Google's Tesseract
engine, which internally uses a convolutional + bi-directional LSTM
pipeline to read character sequences.

Layout configuration (the Page Segmentation Mode, or PSM) is critical
for accuracy:

    --psm 3  : Fully automatic page segmentation (default, varied layouts)
    --psm 6  : Assume a single uniform block of text (book pages)
    --psm 7  : Treat the image as a single text line (plates / headers)
    --psm 11 : Sparse, scattered text (invoices, receipts)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytesseract
from pytesseract import Output

from preprocessing import preprocess_for_ocr

# Human-readable labels for the PSM modes we expose on the CLI.
PSM_MODES = {
    3: "Fully automatic (default for varied layouts)",
    6: "Single uniform block of text (book pages)",
    7: "Single text line (number plates / headers)",
    11: "Sparse, scattered text (invoices)",
}

DEFAULT_PSM = 3
MIN_CONFIDENCE = 80.0  # The project's "absolute minimum standard."


@dataclass
class OCRWord:
    text: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x, y, w, h


@dataclass
class OCRResult:
    full_text: str
    words: list[OCRWord] = field(default_factory=list)
    mean_confidence: float = 0.0
    psm: int = DEFAULT_PSM

    @property
    def passes_gate(self) -> bool:
        """The Gatekeeper Rule: a minimum validated confidence of 80%
        on the final output is required to consider the run a pass.
        """
        return self.mean_confidence >= MIN_CONFIDENCE


def run_ocr(image: np.ndarray, psm: int = DEFAULT_PSM) -> OCRResult:
    """Runs the full pre-processing pipeline, then Tesseract OCR with
    the requested Page Segmentation Mode, and returns structured,
    confidence-scored results.
    """
    stages = preprocess_for_ocr(image)
    clean_image = stages["binarized"]

    config = f"--psm {psm}"
    data = pytesseract.image_to_data(
        clean_image, config=config, output_type=Output.DICT
    )

    words: list[OCRWord] = []
    confidences: list[float] = []

    for i, text in enumerate(data["text"]):
        text = text.strip()
        conf = float(data["conf"][i])
        if not text or conf < 0:
            continue
        words.append(
            OCRWord(
                text=text,
                confidence=conf,
                bbox=(
                    data["left"][i],
                    data["top"][i],
                    data["width"][i],
                    data["height"][i],
                ),
            )
        )
        confidences.append(conf)

    full_text = " ".join(w.text for w in words)
    mean_conf = sum(confidences) / len(confidences) if confidences else 0.0

    return OCRResult(
        full_text=full_text,
        words=words,
        mean_confidence=mean_conf,
        psm=psm,
    )


def draw_ocr_overlay(image: np.ndarray, result: OCRResult) -> np.ndarray:
    """Draws a bounding box around every recognized word (green if it
    clears the confidence gate, orange otherwise) for the "Visual
    Confirmation" deliverable. A single summary line is printed at the
    top rather than a per-word label, since per-word text labels at
    small font sizes tend to overlap and become unreadable.
    """
    import cv2

    overlay = image.copy()
    if len(overlay.shape) == 2:
        overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)

    for word in result.words:
        x, y, w, h = word.bbox
        color = (0, 200, 0) if word.confidence >= MIN_CONFIDENCE else (0, 140, 255)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 2)

    summary = f"OCR mean confidence: {result.mean_confidence:.1f}%  |  words: {len(result.words)}"
    (text_w, text_h), _ = cv2.getTextSize(summary, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(overlay, (0, 0), (text_w + 20, text_h + 20), (30, 30, 30), -1)
    cv2.putText(
        overlay,
        summary,
        (10, text_h + 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return overlay
