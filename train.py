from ultralytics import YOLO
import os

# Install roboflow if not already installed
try:
    from roboflow import Roboflow
except ImportError:
    import subprocess
    import sys
    print("Installing roboflow...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "roboflow"])
    from roboflow import Roboflow

# Download dataset from Roboflow
print("Downloading dataset from Roboflow...")
rf = Roboflow(api_key="LAfEtRUQdWGi9OZv8r7d")
project = rf.workspace("misbah-8ykf6").project("candle-nbepn-nhepl")
version = project.version(1)
dataset = version.download("yolov8")

print(f"Dataset downloaded to: {dataset.location}")

# Load YOLOv8 model
model = YOLO('yolov8n.pt')  # You can change to yolov8s.pt, yolov8m.pt, etc.

# Get the dataset path
dataset_path = os.path.join(dataset.location, "data.yaml")
print(f"Dataset config path: {dataset_path}")

# Train the model
print("Starting training for 100 epochs...")
results = model.train(
    data=dataset_path,
    epochs=100,
    imgsz=640,
    batch=16,
    patience=10,
    device='cpu'  # Change to 0 if you have GPU
)

print("Training completed!")
print(f"Results saved in: {results.save_dir}")