"""Clean Brain Tumor MRI Ablation Study.
Single-class Lesion Localization (Tumor) with healthy scans as background negatives.
Hardware: RTX 5060 Ti | 35 Epochs | Batch 32.
"""
import sys, os, time, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modules import register_modules
register_modules()
from ultralytics import YOLO
from modules.dbb import DBB

DATA_YAML = 'datasets/brain-tumor-clean/data.yaml'
EPOCHS = 35
BATCH = 32
IMGSZ = 512
device = '0'

def run():
    print("=" * 60)
    print(" 1. Training Baseline YOLOv8n on Clean Brain Tumor...")
    print("=" * 60)
    m_base = YOLO('weights/yolov8n.pt')
    t0 = time.time()
    m_base.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        batch=BATCH,
        imgsz=IMGSZ,
        device=device,
        project='runs/clean_tumor',
        name='baseline_yolov8n',
        cos_lr=True,
        close_mosaic=5,
        exist_ok=True,
        verbose=True
    )
    t_base_train = round(time.time() - t0, 1)
    val_base = m_base.val(data=DATA_YAML, batch=BATCH, imgsz=IMGSZ, device=device)
    
    # Baseline Latency
    dummy = torch.randn(1, 3, IMGSZ, IMGSZ, device='cuda:0')
    m_eval = m_base.model.to('cuda:0').eval()
    for _ in range(30): _ = m_eval(dummy)
    torch.cuda.synchronize()
    t_start = time.perf_counter()
    for _ in range(200): _ = m_eval(dummy)
    torch.cuda.synchronize()
    lat_base = (time.perf_counter() - t_start) / 200 * 1000.0
    fps_base = 1000.0 / lat_base
    p_base = sum(p.numel() for p in m_eval.parameters()) / 1e6
    
    res_base = {
        "variant": "Vanilla YOLOv8n (Baseline)",
        "desc": "Standard 3x3 Conv Bottlenecks",
        "params_m": round(p_base, 2),
        "fused_params_m": round(p_base, 2),
        "latency_ms": round(lat_base, 2),
        "fps": round(fps_base, 1),
        "train_time_sec": t_base_train,
        "map50": round(float(val_base.box.map50) * 100, 2),
        "map50_95": round(float(val_base.box.map) * 100, 2),
        "precision": round(float(val_base.box.mp) * 100, 2),
        "recall": round(float(val_base.box.mr) * 100, 2),
        "weights": "runs/clean_tumor/baseline_yolov8n/weights/best.pt"
    }

    print("\n" + "=" * 60)
    print(" 2. Training YOLOv8n-DBB-DCNv4 Hybrid on Clean Brain Tumor...")
    print("=" * 60)
    m_hyb = YOLO('cfgs/yolov8-DBB-DCNV4.yaml', task='detect')
    m_hyb.load('weights/yolov8n.pt')
    t0 = time.time()
    m_hyb.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        batch=BATCH,
        imgsz=IMGSZ,
        device=device,
        project='runs/clean_tumor',
        name='hybrid_dbb_dcnv4',
        cos_lr=True,
        close_mosaic=5,
        exist_ok=True,
        verbose=True
    )
    t_hyb_train = round(time.time() - t0, 1)
    val_hyb = m_hyb.val(data=DATA_YAML, batch=BATCH, imgsz=IMGSZ, device=device)
    
    # Hybrid Latency before and after fusion
    m_eval_hyb = m_hyb.model.to('cuda:0').eval()
    for _ in range(30): _ = m_eval_hyb(dummy)
    torch.cuda.synchronize()
    t_start = time.perf_counter()
    for _ in range(200): _ = m_eval_hyb(dummy)
    torch.cuda.synchronize()
    lat_unfused = (time.perf_counter() - t_start) / 200 * 1000.0
    fps_unfused = 1000.0 / lat_unfused
    p_unfused = sum(p.numel() for p in m_eval_hyb.parameters()) / 1e6
    
    # Fuse DBB
    for m in m_eval_hyb.modules():
        if isinstance(m, DBB):
            m.switch_to_deploy()
            
    p_fused = sum(p.numel() for p in m_eval_hyb.parameters()) / 1e6
    for _ in range(30): _ = m_eval_hyb(dummy)
    torch.cuda.synchronize()
    t_start = time.perf_counter()
    for _ in range(200): _ = m_eval_hyb(dummy)
    torch.cuda.synchronize()
    lat_fused = (time.perf_counter() - t_start) / 200 * 1000.0
    fps_fused = 1000.0 / lat_fused
    
    res_hyb = {
        "variant": "YOLOv8n-DBB-DCNv4 (Hybrid)",
        "desc": "Backbone DBB + Neck DCNv4 (Adaptive deformable)",
        "params_m": round(p_unfused, 2),
        "fused_params_m": round(p_fused, 2),
        "latency_ms": round(lat_fused, 2),
        "fps": round(fps_fused, 1),
        "fps_unfused": round(fps_unfused, 1),
        "train_time_sec": t_hyb_train,
        "map50": round(float(val_hyb.box.map50) * 100, 2),
        "map50_95": round(float(val_hyb.box.map) * 100, 2),
        "precision": round(float(val_hyb.box.mp) * 100, 2),
        "recall": round(float(val_hyb.box.mr) * 100, 2),
        "weights": "runs/clean_tumor/hybrid_dbb_dcnv4/weights/best.pt"
    }
    
    all_res = [res_base, res_hyb]
    with open('clean_tumor_results.json', 'w') as f:
        json.dump(all_res, f, indent=2, ensure_ascii=False)
        
    print("\n" + "=" * 65)
    print(" Clean Brain Tumor Ablation Finished!")
    print(f" Baseline: mAP@50 = {res_base['map50']}% | {res_base['fps']} FPS")
    print(f" Hybrid:   mAP@50 = {res_hyb['map50']}% | {res_hyb['fps']} FPS (Deploy Fused)")
    print("=" * 65)

if __name__ == '__main__':
    run()
