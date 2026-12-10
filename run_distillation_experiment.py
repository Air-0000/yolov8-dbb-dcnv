"""Knowledge Distillation Experiment for Brain Tumor MRI Detection.
Teacher: YOLOv8n-DBB-DCNv4 (High-capacity deformable model, best.pt)
Student: Vanilla YOLOv8n (Standard 3x3 Conv, pure native ops)
Goal: Simplify model architecture (pure standard ops, zero custom CUDA kernels)
      while retaining high lesion recall and detection performance via KD.
"""
import sys, os, time, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modules import register_modules
register_modules()
from ultralytics import YOLO

DATA_YAML = 'datasets/brain-tumor-clean/data.yaml'
EPOCHS = 35
BATCH = 32
IMGSZ = 512
DEVICE = '0'
TEACHER_WEIGHTS = os.path.abspath('runs/detect/runs/tumor_ablation/hybrid_dbb_dcnv4/weights/best.pt')

def run_distillation():
    print("=" * 70)
    print(" 🚀 Launching Knowledge Distillation: Teacher (Hybrid DBB-DCNv4) -> Student (Vanilla YOLOv8n)")
    print(f" Teacher Checkpoint: {TEACHER_WEIGHTS}")
    print(f" Epochs: {EPOCHS} | Batch: {BATCH} | ImgSz: {IMGSZ} | Device: {DEVICE}")
    print("=" * 70)
    
    student = YOLO('weights/yolov8n.pt')
    
    t0 = time.time()
    results = student.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        batch=BATCH,
        imgsz=IMGSZ,
        device=DEVICE,
        distill_model=TEACHER_WEIGHTS,
        dis=6.0,
        cos_lr=True,
        close_mosaic=5,
        project='runs/distill_study',
        name='distilled_yolov8n',
        exist_ok=True,
        verbose=True
    )
    t_train = round(time.time() - t0, 1)
    
    # Validation
    val_res = student.val(data=DATA_YAML, batch=BATCH, imgsz=IMGSZ, device=DEVICE)
    
    # Latency & FPS Benchmark
    dummy = torch.randn(1, 3, IMGSZ, IMGSZ, device='cuda:0')
    m_eval = student.model.to('cuda:0').eval()
    for _ in range(30): _ = m_eval(dummy)
    torch.cuda.synchronize()
    t_start = time.perf_counter()
    for _ in range(200): _ = m_eval(dummy)
    torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t_start) / 200 * 1000.0
    fps = 1000.0 / lat_ms
    params_m = sum(p.numel() for p in m_eval.parameters()) / 1e6
    
    res = {
        "variant": "Distilled YOLOv8n (Pure Standard Conv)",
        "teacher": "YOLOv8n-DBB-DCNv4 (Hybrid)",
        "desc": "Vanilla 3x3 Conv distilled from Deformable Teacher via multi-level feature & score imitation",
        "params_m": round(params_m, 2),
        "fused_params_m": round(params_m, 2),
        "latency_ms": round(lat_ms, 2),
        "fps": round(fps, 1),
        "train_time_sec": t_train,
        "map50": round(float(val_res.box.map50) * 100, 2),
        "map50_95": round(float(val_res.box.map) * 100, 2),
        "precision": round(float(val_res.box.mp) * 100, 2),
        "recall": round(float(val_res.box.mr) * 100, 2),
        "weights": "runs/distill_study/distilled_yolov8n/weights/best.pt",
        "custom_cuda_required": False
    }
    
    with open('distillation_results.json', 'w') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
        
    print("\n" + "=" * 70)
    print(" ✅ Distillation Experiment Finished!")
    print(f" Recall:   {res['recall']}%")
    print(f" mAP@50:   {res['map50']}%")
    print(f" mAP50-95: {res['map50_95']}%")
    print(f" FPS:      {res['fps']} FPS ({res['latency_ms']} ms)")
    print(f" Params:   {res['params_m']} M (Zero Custom CUDA Kernels Required)")
    print("=" * 70)

if __name__ == '__main__':
    run_distillation()
