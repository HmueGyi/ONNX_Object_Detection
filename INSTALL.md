# Installation Guide

## Prerequisites
- Python 3.10 or higher
- pip
- A compatible GPU (optional, for training and inference acceleration)

## Steps
1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd ONNX_Object_Detection
   ```

2. Create a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Verify the installation:
   ```bash
   python -m yolov8.YOLOv8 --help
   ```

## Notes
- Ensure your system has the necessary drivers and libraries for GPU support if using one.