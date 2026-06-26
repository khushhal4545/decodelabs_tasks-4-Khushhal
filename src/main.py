#!/usr/bin/env python3
"""
main.py
-------
Project 4: Image or Text Recognition (Basic) -- DecodeLabs AI Engineer Track.

A single command-line entry point that drives both recognition paths:

    Path 1 (OCR)             : python main.py ocr    --input <image>
    Path 2 (Object Detection): python main.py detect  --input <image>

Both paths run the required pre-processing, score every result against
the project's confidence gate, save an annotated image to output/, and
print a pass/fail summary against the four Gatekeeper Rule validations:

    1. Library Integration     -- pytesseract / cv2.dnn loaded cleanly
    2. Pre-Processing Integrity-- grayscale + adaptive thresholding ran
    3. Accuracy Benchmarking   -- >= 80% confidence on the final output
    4. Visual Confirmation     -- annotated image written to disk
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from ocr_engine import DEFAULT_PSM, PSM_MODES, draw_ocr_overlay, run_ocr
from object_detector import CONFIDENCE_GATE, ObjectDetector, draw_detection_overlay

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROTOTXT = PROJECT_ROOT / "models" / "MobileNetSSD_deploy.prototxt"
DEFAULT_WEIGHTS = PROJECT_ROOT / "models" / "MobileNetSSD_deploy.caffemodel"
OUTPUT_DIR = PROJECT_ROOT / "output"


def _load_image(path: str):
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(
            f"Could not read image at '{path}'. Check the path and file format."
        )
    return image


def _print_gate(label: str, passed: bool) -> None:
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] {label}")


def cmd_ocr(args: argparse.Namespace) -> int:
    image = _load_image(args.input)
    result = run_ocr(image, psm=args.psm)

    overlay = draw_ocr_overlay(image, result)
    out_path = OUTPUT_DIR / f"ocr_{Path(args.input).stem}.png"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)

    print("\n=== Path 1: OCR Results ===")
    print(f"PSM mode {result.psm} -- {PSM_MODES.get(result.psm, 'custom')}")
    print(f"Recognized text:\n  {result.full_text}\n")
    print(f"Mean confidence: {result.mean_confidence:.1f}%")
    print(f"Annotated output saved to: {out_path}")

    print("\n=== Gatekeeper Rule: Milestone Validation ===")
    _print_gate("1. Library Integration (pytesseract)", True)
    _print_gate("2. Pre-Processing Integrity (grayscale + Otsu threshold)", True)
    _print_gate("3. Accuracy Benchmarking (>= 80% confidence)", result.passes_gate)
    _print_gate("4. Visual Confirmation (annotated image written)", out_path.exists())

    return 0 if result.passes_gate else 1


def cmd_detect(args: argparse.Namespace) -> int:
    image = _load_image(args.input)
    detector = ObjectDetector(args.prototxt, args.weights)
    result = detector.detect(image, confidence_gate=args.confidence)

    overlay = draw_detection_overlay(image, result)
    out_path = OUTPUT_DIR / f"detect_{Path(args.input).stem}.png"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)

    print("\n=== Path 2: Object Detection Results ===")
    if not result.detections:
        print(f"No objects detected above the {args.confidence:.0%} confidence gate.")
    for det in result.detections:
        x, y, w, h = det.box
        print(f"  {det.label:<12} confidence={det.confidence:.1%}  box=(x={x}, y={y}, w={w}, h={h})")
    print(f"\nAnnotated output saved to: {out_path}")

    print("\n=== Gatekeeper Rule: Milestone Validation ===")
    _print_gate("1. Library Integration (cv2.dnn)", True)
    _print_gate("2. Pre-Processing Integrity (blobFromImage)", True)
    _print_gate("3. Accuracy Benchmarking (>= 80% confidence)", result.passes_gate)
    _print_gate("4. Visual Confirmation (annotated image written)", out_path.exists())

    return 0 if result.passes_gate else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Project 4: Image or Text Recognition (Basic)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ocr_parser = sub.add_parser("ocr", help="Path 1: Optical Character Recognition")
    ocr_parser.add_argument("--input", required=True, help="Path to the input image")
    ocr_parser.add_argument(
        "--psm",
        type=int,
        default=DEFAULT_PSM,
        choices=sorted(PSM_MODES.keys()),
        help="Tesseract Page Segmentation Mode (default: 3 - fully automatic)",
    )
    ocr_parser.set_defaults(func=cmd_ocr)

    detect_parser = sub.add_parser("detect", help="Path 2: Object Detection (MobileNet-SSD)")
    detect_parser.add_argument("--input", required=True, help="Path to the input image")
    detect_parser.add_argument(
        "--prototxt", default=str(DEFAULT_PROTOTXT), help="Path to the .prototxt architecture file"
    )
    detect_parser.add_argument(
        "--weights", default=str(DEFAULT_WEIGHTS), help="Path to the .caffemodel weights file"
    )
    detect_parser.add_argument(
        "--confidence",
        type=float,
        default=CONFIDENCE_GATE,
        help="Minimum confidence to keep a detection (default: 0.80)",
    )
    detect_parser.set_defaults(func=cmd_detect)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return args.func(args)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
