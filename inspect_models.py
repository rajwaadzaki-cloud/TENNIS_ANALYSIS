"""
Script untuk inspect/membuka model hasil training:
1. keypoints_model.pth  - Model keypoints lapangan tennis (PyTorch)
2. yolo11_best.pt       - Model deteksi bola tennis terbaik (YOLO)
3. yolo11_last.pt       - Model deteksi bola tennis terakhir (YOLO)
"""

import torch
from ultralytics import YOLO

# ============================================================
# BAGIAN 1: Inspect keypoints_model.pth (PyTorch)
# ============================================================
print("=" * 60)
print("KEYPOINTS MODEL (.pth)")
print("=" * 60)

keypoints_path = r'C:\Users\Asus\TENNIS_ANALYSIS\input_videos\training\keypoints_model.pth'

checkpoint = torch.load(keypoints_path, map_location='cpu')

print(f"Tipe data  : {type(checkpoint)}")

if isinstance(checkpoint, dict):
    print(f"Keys       : {list(checkpoint.keys())}")
    # Jika ada key 'model' atau 'state_dict'
    if 'epoch' in checkpoint:
        print(f"Epoch      : {checkpoint['epoch']}")
    if 'loss' in checkpoint:
        print(f"Loss       : {checkpoint['loss']}")
    if 'model' in checkpoint:
        print(f"Model      : {checkpoint['model']}")
    if 'state_dict' in checkpoint:
        state = checkpoint['state_dict']
        print(f"Jumlah layer: {len(state.keys())}")
        print(f"Layer pertama: {list(state.keys())[:3]}")
else:
    # Jika full model object
    print(f"Arsitektur :\n{checkpoint}")
    if hasattr(checkpoint, 'parameters'):
        total_params = sum(p.numel() for p in checkpoint.parameters())
        print(f"Total parameter: {total_params:,}")

print()

# ============================================================
# BAGIAN 2: Inspect yolo11_best.pt (YOLO)
# ============================================================
print("=" * 60)
print("YOLO BEST MODEL (.pt)")
print("=" * 60)

best_path = r'C:\Users\Asus\TENNIS_ANALYSIS\models\yolo11_best.pt'
model_best = YOLO(best_path)

print(f"Model info:")
model_best.info()

print()

# ============================================================
# BAGIAN 3: Inspect yolo11_last.pt (YOLO)
# ============================================================
print("=" * 60)
print("YOLO LAST MODEL (.pt)")
print("=" * 60)

last_path = r'C:\Users\Asus\TENNIS_ANALYSIS\models\yolo11_last.pt'
model_last = YOLO(last_path)

print(f"Model info:")
model_last.info()

print()
print("=" * 60)
print("Semua model berhasil di-load!")
print("=" * 60)
