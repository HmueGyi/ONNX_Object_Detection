# Installation Guide

## Prerequisites
- Python 3.10+
- `pip`
- Optional: `conda` (if you prefer conda environments)
- Optional: NVIDIA GPU + CUDA for `onnxruntime-gpu` (for ONNX models)

## Option 1: Auto Setup Scripts (Recommended)

### Linux / macOS (`setup.sh`)
```bash
chmod +x setup.sh
./setup.sh venv gpu
# alternatives:
# ./setup.sh conda gpu
# ./setup.sh venv cpu
# ./setup.sh conda cpu
```

### Windows PowerShell (`setup.ps1`)
```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -EnvType venv -Runtime gpu
# alternatives:
# powershell -ExecutionPolicy Bypass -File .\setup.ps1 -EnvType conda -Runtime gpu
# powershell -ExecutionPolicy Bypass -File .\setup.ps1 -EnvType venv -Runtime cpu
# powershell -ExecutionPolicy Bypass -File .\setup.ps1 -EnvType conda -Runtime cpu
```

## Option 2: Manual Setup

### Linux / macOS with `venv`
```bash
python3 -m venv object-detect-env
source object-detect-env/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Windows with `venv`
```powershell
python -m venv object-detect-env
.\object-detect-env\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### Conda (Linux / Windows)
```bash
conda create -n object-detect-env python=3.10 -y
conda activate object-detect-env
pip install --upgrade pip
pip install -r requirements.txt
```

## CPU Runtime (No CUDA)
If you do not have CUDA (for ONNX models):
```bash
pip uninstall -y onnxruntime-gpu
pip install onnxruntime
```

## Model Support
- **ONNX models (.onnx)**: Require `onnxruntime` or `onnxruntime-gpu`.
- **PyTorch models (.pt/.pth)**: Require `ultralytics` (included in requirements.txt).

## Verify Installation
```bash
python -c "from yolov8 import YOLOv8; print('YOLOv8 import OK')"
python scripts/image_object_detection.py --help
```
