# Usage Guide

## Object Detection

### Image Detection
Run the `image_object_detection.py` script to perform object detection on images:
```bash
python image_object_detection.py --image_path <path-to-image>
```

### Video Detection
Run the `video_object_detection.py` script to perform object detection on videos:
```bash
python video_object_detection.py --video_path <path-to-video>
```

### Webcam Detection
Run the `webcam_object_detection.py` script to perform real-time object detection using a webcam:
```bash
python webcam_object_detection.py
```

## Model Conversion
Use the `Convert_YOLOv8_to_ONNX.ipynb` notebook to convert YOLOv8 models to ONNX format. Open the notebook in Jupyter and follow the instructions.

## Training
Train YOLOv8 models using the `train/train_yolo.ipynb` notebook. This includes:
- Loading datasets
- Configuring training parameters
- Saving trained weights

## Notes
- For additional options and arguments, refer to the script or notebook documentation.