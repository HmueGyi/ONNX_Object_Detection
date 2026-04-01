# Project Architecture

## Overview
This repository is split into reusable inference code (`yolov8/`), executable entry scripts (`scripts/`), training assets (`train/`), and documentation (`docs/`).

## Main Components

### 1) Core Inference Module (`yolov8/`)
- `YOLOv8.py`
  - Loads ONNX or PyTorch models (.onnx or .pt).
  - For ONNX: Uses ONNX Runtime for inference.
  - For PyTorch: Uses Ultralytics YOLO for inference.
  - Preprocesses frames/images to model input size.
  - Runs inference and post-processing (score filtering + NMS).
- `utils.py`
  - Bounding-box conversion utilities.
  - IoU + NMS helpers.
  - Drawing helpers for boxes, labels, and masks.
- `__init__.py`
  - Exposes `YOLOv8` for simple imports.

### 2) Runtime Entry Scripts (`scripts/`)
- `image_object_detection.py`
  - Single image inference from local path or URL.
  - Supports both .onnx and .pt models.
  - Writes annotated image to `outputs/images/`.
- `video_object_detection.py`
  - Inference on local video or YouTube stream.
  - Supports both .onnx and .pt models.
  - Optional annotated video export.
- `webcam_object_detection.py`
  - Real-time webcam inference.
  - Supports both .onnx and .pt models.
  - Snapshot capture on keypress (`s`) to `outputs/captured_frames/`.

### 3) Training and Conversion
- `notebooks/Convert_YOLOv8_to_ONNX.ipynb`
  - Notebook workflow for converting trained YOLO weights to ONNX.
- `train/data/*.yaml`
  - Dataset and training configuration files.
- `train/runs/` (optional)
  - Historical training output artifacts (if you keep training outputs in-repo).

## Data Flow
1. Train model weights using your preferred YOLO training workflow with `train/data/*.yaml`.
2. Convert weights to ONNX in `notebooks/Convert_YOLOv8_to_ONNX.ipynb` or keep as .pt.
3. Load model with `yolov8.YOLOv8` (auto-detects .onnx or .pt).
4. Run detection through scripts in `scripts/`.
5. Save outputs under `outputs/`.

## Design Notes
- Inference logic is centralized in `yolov8/` so scripts stay thin.
- Script-level CLI arguments make model path and thresholds configurable without code edits.
- Output directories are created automatically at runtime.
- Supports both ONNX (for optimized inference) and PyTorch (for flexibility) models.
