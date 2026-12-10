"""Full End-to-End Distillation Pipeline for Brain Tumor MRI Detection.
Compares:
1. Teacher Model: YOLOv8n-DBB-DCNv4 (High capacity, adaptive deformable receptive fields, custom CUDA)
2. Vanilla Baseline Student: Standard YOLOv8n (Trained directly from scratch/pretrain, pure standard Conv)
3. Distilled Student: Standard YOLOv8n (Pure standard Conv, distilled from Hybrid Teacher via feature mimicking)
"""
import sys, os, time, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modules import register_modules
register_modules()
from ultralytics import YOLO

DATA_YAML = 'datasets/brain-tumor-clean/data.yaml'
EPOCHS = 30
BATCH = 16
IMGSZ = 512
DEVICE = '0'

def measure_perf(model_obj, imgsz=512):
    dummy = torch.randn(1, 3, imgsz, imgsz, device='cuda:0')
    m_eval = model_obj.model.to('cuda:0').eval()
    for _ in range(30): _ = m_eval(dummy)
    torch.cuda.synchronize()
    t_start = time.perf_counter()
    for _ in range(200): _ = m_eval(dummy)
    torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t_start) / 200 * 1000.0
    fps = 1000.0 / lat_ms
    params_m = sum(p.numel() for p in m_eval.parameters()) / 1e6
    return round(lat_ms, 2), round(fps, 1), round(params_m, 2)

def run():
    print("=" * 75)
    print(" 1. Training Teacher Model: YOLOv8n-DBB-DCNv4 (30 Epochs)...")
    print("=" * 75)
    teacher = YOLO('cfgs/yolov8-DBB-DCNV4.yaml', task='detect')
    teacher.load('weights/yolov8n.pt')
    t0 = time.time()
    teacher.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        batch=BATCH,
        imgsz=IMGSZ,
        device=DEVICE,
        amp=False,
        cos_lr=True,
        close_mosaic=5,
        project='runs/distill_exp',
        name='teacher_hybrid',
        exist_ok=True,
        verbose=False
    )
    t_teacher_train = round(time.time() - t0, 1)
    val_teacher = teacher.val(data=DATA_YAML, batch=BATCH, imgsz=IMGSZ, device=DEVICE)
    lat_t, fps_t, params_t = measure_perf(teacher)
    
    teacher_weights_path = os.path.abspath('runs/detect/runs/distill_exp/teacher_hybrid/weights/best.pt')
    print(f" Teacher Best Weights: {teacher_weights_path}")
    print(f" Teacher Recall: {round(float(val_teacher.box.mr)*100, 2)}% | mAP50: {round(float(val_teacher.box.map50)*100, 2)}%")

    print("\n" + "=" * 75)
    print(" 2. Training Distilled Student: Vanilla YOLOv8n with Feature Distillation...")
    print("=" * 75)
    student = YOLO('weights/yolov8n.pt')
    t0 = time.time()
    student.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        batch=BATCH,
        imgsz=IMGSZ,
        device=DEVICE,
        distill_model=teacher_weights_path,
        dis=1.0,  # Balanced distillation weight
        cos_lr=True,
        close_mosaic=5,
        project='runs/distill_exp',
        name='student_distilled',
        exist_ok=True,
        verbose=False
    )
    t_student_train = round(time.time() - t0, 1)
    val_student = student.val(data=DATA_YAML, batch=BATCH, imgsz=IMGSZ, device=DEVICE)
    lat_s, fps_s, params_s = measure_perf(student)
    
    print("\n" + "=" * 75)
    print(" 3. Validating Baseline Vanilla YOLOv8n (Directly trained without KD)...")
    print("=" * 75)
    baseline_path = 'runs/detect/runs/clean_tumor/baseline_yolov8n/weights/best.pt'
    baseline = YOLO(baseline_path)
    val_base = baseline.val(data=DATA_YAML, batch=BATCH, imgsz=IMGSZ, device=DEVICE)
    lat_b, fps_b, params_b = measure_perf(baseline)

    summary = [
        {
            "role": "Teacher (Complex / High Capacity)",
            "model": "YOLOv8n-DBB-DCNv4",
            "ops": "DBB + DCNv4 (Custom CUDA kernel)",
            "params_m": params_t,
            "fps": fps_t,
            "latency_ms": lat_t,
            "recall": round(float(val_teacher.box.mr) * 100, 2),
            "map50": round(float(val_teacher.box.map50) * 100, 2),
            "map50_95": round(float(val_teacher.box.map) * 100, 2),
            "edge_ready": False
        },
        {
            "role": "Direct Student (Vanilla Baseline)",
            "model": "Vanilla YOLOv8n (No KD)",
            "ops": "Pure Standard 3x3 Conv (Native)",
            "params_m": params_b,
            "fps": fps_b,
            "latency_ms": lat_b,
            "recall": round(float(val_base.box.mr) * 100, 2),
            "map50": round(float(val_base.box.map50) * 100, 2),
            "map50_95": round(float(val_base.box.map) * 100, 2),
            "edge_ready": True
        },
        {
            "role": "Distilled Student (Simplified & Preserved)",
            "model": "Vanilla YOLOv8n + KD",
            "ops": "Pure Standard 3x3 Conv (Native, Zero CUDA plugins)",
            "params_m": params_s,
            "fps": fps_s,
            "latency_ms": lat_s,
            "recall": round(float(val_student.box.mr) * 100, 2),
            "map50": round(float(val_student.box.map50) * 100, 2),
            "map50_95": round(float(val_student.box.map) * 100, 2),
            "edge_ready": True
        }
    ]

    with open('distillation_benchmark_results.json', 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print(" 📊 DISTILLATION BENCHMARK RESULTS SUMMARY:")
    for item in summary:
        print(f" [{item['role']}] {item['model']}:")
        print(f"    Recall: {item['recall']}% | mAP@50: {item['map50']}% | mAP50-95: {item['map50_95']}%")
        print(f"    Speed: {item['fps']} FPS ({item['latency_ms']} ms) | Params: {item['params_m']}M | Edge Native: {item['edge_ready']}")
    print("=" * 80)

if __name__ == '__main__':
    run()
