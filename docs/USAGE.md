# Usage Guide

Run commands from the repository root. Supports both ONNX (.onnx) and PyTorch (.pt) models.

## 1) Image Detection
Use a local file:
```bash
python scripts/image_object_detection.py \
  --model models/yolo11s.onnx \
  --image-path /path/to/image.jpg \
  --output outputs/images/result.jpg
```

Use a URL:
```bash
python scripts/image_object_detection.py \
  --model models/yolo11s.onnx \
  --image-url https://example.com/sample.jpg
```

With PyTorch model:
```bash
python scripts/image_object_detection.py \
  --model models/best.pt \
  --image-path /path/to/image.jpg
```

Common options:
- `--conf-thres` (default: `0.2`)
- `--iou-thres` (default: `0.3`)
- `--no-show` to skip the preview window

## 2) Video Detection
Local video file:
```bash
python scripts/video_object_detection.py \
  --model models/best.onnx \
  --video-path /path/to/video.mp4
```

YouTube stream:
```bash
python scripts/video_object_detection.py \
  --model models/best.onnx \
  --youtube-url https://youtu.be/Snyg0RqpVxY \
  --resolution 720p \
  --start-seconds 5
```

Save annotated output video:
```bash
python scripts/video_object_detection.py \
  --model models/best.onnx \
  --video-path /path/to/video.mp4 \
  --save-output outputs/video/annotated.mp4
```

With PyTorch model:
```bash
python scripts/video_object_detection.py \
  --model models/best.pt \
  --video-path /path/to/video.mp4
```

## 3) Webcam Detection
```bash
python scripts/webcam_object_detection.py \
  --model models/best.onnx \
  --camera-index 0
```

With PyTorch model:
```bash
python scripts/webcam_object_detection.py \
  --model models/best.pt \
  --camera-index 0
```

Keyboard controls:
- `q`: quit
- `s`: save snapshot to `outputs/captured_frames/`

## 4) Model Conversion Notebook
Open and run:
- `notebooks/Convert_YOLOv8_to_ONNX.ipynb`

## 5) Training Configs
Use these config files in your YOLO training workflow:
- `train/data/data.yaml`
- `train/data/cfg.yaml`
