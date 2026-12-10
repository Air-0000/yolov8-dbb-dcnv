import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modules import register_modules
register_modules()
from ultralytics import YOLO

print("=== Starting YOLOv8n-DBB-DCNV4 Hybrid 50-Epoch Fine-Tuning ===")
model = YOLO('cfgs/yolov8-DBB-DCNV4.yaml', task='detect')
model.load('weights/yolov8n.pt')

results = model.train(
    data='data/data.yaml',
    epochs=50,
    batch=32,
    device='0',
    project='runs/detect',
    name='train_hybrid_50ep',
    exist_ok=True,
    verbose=True
)

print("=== Training Complete ===")
metrics = model.val(data='data/data.yaml', batch=32, device='0')
print(f"Validation mAP50: {metrics.box.map50:.4f}")
print(f"Validation mAP50-95: {metrics.box.map:.4f}")
