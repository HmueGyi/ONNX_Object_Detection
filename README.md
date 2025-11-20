# ONNX Object Detection

This project focuses on object detection using ONNX models. It includes scripts for image, video, and webcam-based object detection, as well as tools for converting YOLOv8 models to ONNX format.

## Features
- Convert YOLOv8 models to ONNX.
- Perform object detection on images, videos, and webcam streams.
- Training scripts for YOLOv8 models.

## Directory Structure
```
ONNX_Object_Detection/
├── Convert_YOLOv8_to_ONNX.ipynb
├── image_object_detection.py
├── video_object_detection.py
├── webcam_object_detection.py
├── train/
│   ├── train_yolo.ipynb
│   └── runs/
│   └── data/
│       └── cfg.yaml
│       └── data.yaml
├── yolov8/
│   ├── YOLOv8.py
│   ├── utils.py
│   └── __init__.py
├── requirements.txt
└── README.md
```

## Documentation
- [ARCHITECTURE.md](ARCHITECTURE.md): Details the architecture of the project.
- [INSTALL.md](INSTALL.md): Instructions for setting up the project.
- [USAGE.md](USAGE.md): Guide on how to use the project.

## License
This project is licensed under the MIT License.