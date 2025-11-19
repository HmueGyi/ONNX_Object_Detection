# Project Architecture

## Overview
The ONNX Object Detection project is designed to facilitate object detection tasks using ONNX models. It includes components for training, converting, and deploying YOLOv8 models.

## Components
1. **YOLOv8 Module**
   - Located in `yolov8/`.
   - Contains the core YOLOv8 implementation (`YOLOv8.py`) and utility functions (`utils.py`).

2. **Training**
   - Scripts for training YOLOv8 models are in the `train/` directory.
   - Includes pre-trained weights and training logs.

3. **Object Detection**
   - Scripts for image, video, and webcam-based object detection:
     - `image_object_detection.py`
     - `video_object_detection.py`
     - `webcam_object_detection.py`

4. **Model Conversion**
   - `Convert_YOLOv8_to_ONNX.ipynb` provides tools to convert YOLOv8 models to ONNX format.

5. **Results and Logs**
   - Training results and logs are stored in `train/runs/`.

## Data Flow
1. Train YOLOv8 models using `train/train_yolo.ipynb`.
2. Convert trained models to ONNX using `Convert_YOLOv8_to_ONNX.ipynb`.
3. Use the converted models for object detection tasks.