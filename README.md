# Project 4 — Image or Text Recognition (Basic)

**DecodeLabs AI Engineer Track — Optional Mastery Phase**

A Python pipeline that demonstrates two ways a machine can perceive
unstructured visual data:

- **Path 1 — OCR**: extract machine-readable text from an image using
  `pytesseract` (Google's Tesseract engine).
- **Path 2 — Object Detection**: locate and label physical objects in
  an image using a pre-trained `MobileNet-SSD` deep learning model via
  OpenCV's `cv2.dnn` module.

Both paths follow the same required pipeline: **pre-process → run
model → filter by confidence → draw the result.**

## Why this exists

To a machine, an image isn't a picture — it's a 3D array of pixel
intensities (height × width × RGB channels). This project builds the
"optic nerve" that turns that raw array into something a program can
reason about, using transfer learning instead of training a model
from scratch.

## Project structure

```
ai-project-4/
├── src/
│   ├── main.py              # CLI entry point (ocr / detect subcommands)
│   ├── preprocessing.py     # grayscale → blur → deskew → adaptive threshold
│   ├── ocr_engine.py        # Path 1: pytesseract wrapper + PSM tuning
│   └── object_detector.py   # Path 2: MobileNet-SSD via cv2.dnn
├── models/
│   ├── MobileNetSSD_deploy.prototxt    # network architecture
│   └── MobileNetSSD_deploy.caffemodel  # pre-trained weights (~23 MB)
├── sample_data/
│   ├── sample_document.png  # synthetic "invoice" for OCR testing
│   └── sample_scene.png     # real photo for object detection testing
├── tests/                   # pytest unit tests for every module
├── output/                  # annotated results are written here
├── requirements.txt
└── .github/workflows/ci.yml # GitHub Actions: installs deps, runs tests
```

## Setup

```bash

git clone <your-repo-url>
cd ai-project-4

python3 -m venv venv
source venv/bin/activate      

pip install -r requirements.txt


sudo apt-get install tesseract-ocr

brew install tesseract

```

> **VS Code tip:** open the folder, select the `venv` interpreter
> (`Ctrl+Shift+P` → "Python: Select Interpreter"), then run everything
> below from the integrated terminal.

## Usage

### Path 1 — OCR

```bash
cd src
python main.py ocr --input ../sample_data/sample_document.png --psm 6
```

`--psm` 



### Path 2 — Object Detection

```bash
cd src
python main.py detect --input ../sample_data/sample_scene.png
```

Optional flags: `--confidence 0.8` (the gate), `--prototxt`,
`--weights` if you swap in a different model.

Both commands print a recognition summary to the terminal **and**
save an annotated image to `output/`.

## The Gatekeeper Rule (validation criteria)

Every run is checked against the four standards from the project
brief:

1. **Library Integration** — `pytesseract` / `cv2.dnn` load and run
   without error.
2. **Pre-Processing Integrity** — grayscale conversion and adaptive
   (Otsu) thresholding visibly separate foreground from noise.
3. **Accuracy Benchmarking** — the final output must clear a **80%**
   minimum confidence score.
4. **Visual Confirmation** — a legible annotated image (text boxes or
   labeled bounding boxes) is written to `output/`.

The CLI prints a `PASS`/`FAIL` line for each of these after every run.

## Running tests

```bash
pip install pytest
pytest tests/ -v
```

## Using your own images

Drop any `.jpg`/`.png` into `sample_data/` (or anywhere) and point
`--input` at it. For object detection, `MobileNet-SSD` recognizes 20
everyday object classes (person, car, dog, cat, bus, bicycle, etc.) —
results will vary if your image doesn't contain one of these.

## Tech stack

- **Python 3.10+**
- **OpenCV** (`cv2`) — image pre-processing + DNN inference
- **pytesseract** — OCR wrapper around the Tesseract engine
- **MobileNet-SSD (Caffe)** — pre-trained object detection backbone
- **pytest** — unit testing
- **GitHub Actions** — continuous integration

## License

MIT — see [LICENSE](LICENSE).
