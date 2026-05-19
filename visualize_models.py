"""
====================================================
VISUALISASI OUTPUT KETIGA MODEL - TENNIS ANALYSIS
====================================================
1. keypoints_model.pth  → Titik sudut lapangan (ResNet50)
2. yolo11_best.pt       → Deteksi bola tennis (YOLO11n)
3. yolo11_last.pt       → Deteksi bola tennis versi terakhir
====================================================
"""

import torch
import torch.nn as nn
import cv2
import numpy as np
import os
import json
from torchvision import transforms, models
from ultralytics import YOLO

# ─────────────────────────────────────────────────
# PATH KONFIGURASI
# ─────────────────────────────────────────────────
BASE_DIR = r'C:\Users\Asus\TENNIS_ANALYSIS'

# Gambar input untuk visualisasi
INPUT_IMAGE   = os.path.join(BASE_DIR, r'input_videos\image.png')
INPUT_VIDEO   = os.path.join(BASE_DIR, r'input_videos\input_video.mp4')

# Model paths
KEYPOINTS_MODEL = os.path.join(BASE_DIR, r'input_videos\training\keypoints_model.pth')
YOLO_BEST       = os.path.join(BASE_DIR, r'models\yolo11_best.pt')
YOLO_LAST       = os.path.join(BASE_DIR, r'models\yolo11_last.pt')

# Dataset gambar lapangan (untuk keypoints)
DATA_JSON   = os.path.join(BASE_DIR, r'input_videos\training\data\data_val.json')
DATA_IMAGES = os.path.join(BASE_DIR, r'input_videos\training\data\images')

# Output folder
OUTPUT_DIR = os.path.join(BASE_DIR, 'visualizations')
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────
# BAGIAN 1: KEYPOINTS LAPANGAN TENNIS
# ─────────────────────────────────────────────────
def visualize_keypoints():
    print("\n" + "="*55)
    print("  BAGIAN 1: KEYPOINTS LAPANGAN TENNIS")
    print("="*55)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    # Bangun ulang arsitektur ResNet50 yang sama seperti saat training
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 14 * 2)  # 14 keypoints × (x, y)

    # Load bobot yang sudah disimpan (state_dict)
    state_dict = torch.load(KEYPOINTS_MODEL, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print("  ✓ Keypoints model berhasil di-load")

    # Transform gambar (sama seperti saat training)
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Ambil beberapa gambar dari dataset validasi
    with open(DATA_JSON, 'r') as f:
        val_data = json.load(f)

    print(f"  Total gambar validasi: {len(val_data)}")
    print(f"  Memvisualisasi 3 gambar pertama...")

    saved_files = []
    for i, entry in enumerate(val_data[:3]):
        img_path = os.path.join(DATA_IMAGES, entry['id'] + '.png')

        if not os.path.exists(img_path):
            print(f"  [!] Gambar tidak ditemukan: {img_path}")
            continue

        # Load gambar asli
        img_bgr = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]

        # Prediksi keypoints
        img_tensor = transform(img_rgb).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(img_tensor)

        # Denormalisasi keypoints: kalikan balik dengan ukuran gambar asli
        kps = pred.cpu().numpy().reshape(14, 2)
        kps[:, 0] *= w
        kps[:, 1] *= h

        # Gambar keypoints di atas gambar
        vis = img_bgr.copy()
        WARNA_TITIK  = (0, 255, 0)    # Hijau
        WARNA_LABEL  = (0, 200, 255)  # Kuning
        WARNA_GARIS  = (255, 100, 0)  # Biru-oranye

        # Hubungkan keypoints (garis lapangan)
        # Urutan keypoints lapangan tennis standar (disesuaikan)
        koneksi = [
            (0, 1), (1, 2), (2, 3),   # garis atas
            (4, 5), (5, 6), (6, 7),   # garis bawah
            (0, 4), (1, 5), (2, 6), (3, 7),  # garis samping
            (8, 9), (10, 11), (12, 13)        # garis tengah
        ]
        for (a, b) in koneksi:
            if a < len(kps) and b < len(kps):
                x1, y1 = int(kps[a][0]), int(kps[a][1])
                x2, y2 = int(kps[b][0]), int(kps[b][1])
                cv2.line(vis, (x1, y1), (x2, y2), WARNA_GARIS, 2)

        # Gambar titik-titik
        for idx, (x, y) in enumerate(kps):
            cx, cy = int(x), int(y)
            cv2.circle(vis, (cx, cy), 8, WARNA_TITIK, -1)
            cv2.circle(vis, (cx, cy), 8, (0, 0, 0), 2)  # border hitam
            cv2.putText(vis, str(idx), (cx + 10, cy - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, WARNA_LABEL, 1)

        # Tambah judul
        cv2.putText(vis, f"KEYPOINTS LAPANGAN TENNIS (Gambar {i+1})",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(vis, f"14 Keypoints terdeteksi",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WARNA_TITIK, 2)

        # Simpan
        out_path = os.path.join(OUTPUT_DIR, f'keypoints_result_{i+1}.jpg')
        cv2.imwrite(out_path, vis)
        saved_files.append(out_path)
        print(f"  ✓ Tersimpan: {out_path}")

    return saved_files


# ─────────────────────────────────────────────────
# BAGIAN 2: YOLO BALL DETECTION (BEST vs LAST)
# ─────────────────────────────────────────────────
def visualize_yolo():
    print("\n" + "="*55)
    print("  BAGIAN 2: YOLO BALL DETECTION")
    print("="*55)

    # Load kedua model
    model_best = YOLO(YOLO_BEST)
    model_last = YOLO(YOLO_LAST)
    print("  ✓ YOLO best model di-load")
    print("  ✓ YOLO last model di-load")

    # Cek apakah gambar input tersedia
    if not os.path.exists(INPUT_IMAGE):
        print(f"  [!] Gambar input tidak ditemukan: {INPUT_IMAGE}")
        print(f"  [!] Menggunakan gambar dari dataset validasi sebagai gantinya...")
        with open(DATA_JSON, 'r') as f:
            val_data = json.load(f)
        test_img = os.path.join(DATA_IMAGES, val_data[0]['id'] + '.png')
    else:
        test_img = INPUT_IMAGE

    print(f"  Gambar input : {test_img}")

    # Prediksi dengan kedua model
    results_best = model_best.predict(test_img, conf=0.2, verbose=False)
    results_last = model_last.predict(test_img, conf=0.2, verbose=False)

    img_orig = cv2.imread(test_img)

    # Buat canvas side-by-side
    h, w = img_orig.shape[:2]
    canvas = np.zeros((h, w * 2 + 20, 3), dtype=np.uint8)

    # ── Kiri: BEST model ──
    vis_best = img_orig.copy()
    for box in results_best[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cv2.rectangle(vis_best, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(vis_best, f"Ball {conf:.2f}",
                    (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.rectangle(vis_best, (0, 0), (w-1, 49), (0, 0, 0), -1)
    cv2.putText(vis_best, f"YOLO BEST | Deteksi: {len(results_best[0].boxes)}",
                (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    canvas[:h, :w] = vis_best

    # ── Kanan: LAST model ──
    vis_last = img_orig.copy()
    for box in results_last[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cv2.rectangle(vis_last, (x1, y1), (x2, y2), (0, 100, 255), 3)
        cv2.putText(vis_last, f"Ball {conf:.2f}",
                    (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 255), 2)
    cv2.rectangle(vis_last, (0, 0), (w-1, 49), (0, 0, 0), -1)
    cv2.putText(vis_last, f"YOLO LAST | Deteksi: {len(results_last[0].boxes)}",
                (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 100, 255), 2)
    canvas[:h, w+20:] = vis_last

    # Garis pemisah
    canvas[:, w:w+20] = [50, 50, 50]

    # Simpan
    out_path = os.path.join(OUTPUT_DIR, 'yolo_best_vs_last.jpg')
    cv2.imwrite(out_path, canvas)
    print(f"  ✓ Tersimpan: {out_path}")
    print(f"  YOLO BEST  → {len(results_best[0].boxes)} deteksi")
    print(f"  YOLO LAST  → {len(results_last[0].boxes)} deteksi")

    return out_path


# ─────────────────────────────────────────────────
# BAGIAN 3: GABUNGAN - Keypoints + YOLO di 1 gambar
# ─────────────────────────────────────────────────
def visualize_combined():
    print("\n" + "="*55)
    print("  BAGIAN 3: VISUALISASI GABUNGAN")
    print("="*55)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load keypoints model
    model_kp = models.resnet50(weights=None)
    model_kp.fc = nn.Linear(model_kp.fc.in_features, 14 * 2)
    model_kp.load_state_dict(torch.load(KEYPOINTS_MODEL, map_location=device))
    model_kp.to(device)
    model_kp.eval()

    # Load YOLO best
    model_yolo = YOLO(YOLO_BEST)

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Pilih gambar dari dataset
    with open(DATA_JSON, 'r') as f:
        val_data = json.load(f)

    img_path = os.path.join(DATA_IMAGES, val_data[5]['id'] + '.png')
    if not os.path.exists(img_path):
        img_path = os.path.join(DATA_IMAGES, val_data[0]['id'] + '.png')

    img_bgr = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]

    vis = img_bgr.copy()

    # — Keypoints —
    img_tensor = transform(img_rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model_kp(img_tensor)
    kps = pred.cpu().numpy().reshape(14, 2)
    kps[:, 0] *= w
    kps[:, 1] *= h

    for idx, (x, y) in enumerate(kps):
        cx, cy = int(x), int(y)
        cv2.circle(vis, (cx, cy), 7, (0, 255, 120), -1)
        cv2.circle(vis, (cx, cy), 7, (0, 0, 0), 2)

    # — YOLO Deteksi —
    results = model_yolo.predict(img_path, conf=0.15, verbose=False)
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 50, 255), 3)
        cv2.circle(vis, ((x1+x2)//2, (y1+y2)//2), 5, (0, 50, 255), -1)
        cv2.putText(vis, f"{conf:.2f}", (x1, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 50, 255), 2)

    # Tambah legenda
    cv2.rectangle(vis, (0, 0), (w, 70), (0, 0, 0), -1)
    cv2.circle(vis, (20, 20), 8, (0, 255, 120), -1)
    cv2.putText(vis, "Keypoints Lapangan (14 titik)", (35, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 120), 1)
    cv2.rectangle(vis, (10, 40), (30, 60), (0, 50, 255), 3)
    cv2.putText(vis, "Deteksi Bola Tennis (YOLO)", (35, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 50, 255), 1)

    out_path = os.path.join(OUTPUT_DIR, 'combined_visualization.jpg')
    cv2.imwrite(out_path, vis)
    print(f"  ✓ Tersimpan: {out_path}")

    return out_path


# ─────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n" + "█"*55)
    print("  TENNIS ANALYSIS — VISUALISASI MODEL")
    print("█"*55)

    # 1) Keypoints lapangan
    kp_files = visualize_keypoints()

    # 2) YOLO ball detection (best vs last)
    yolo_file = visualize_yolo()

    # 3) Gabungan
    combined_file = visualize_combined()

    print("\n" + "="*55)
    print("  SELESAI! File output:")
    print(f"  Folder : {OUTPUT_DIR}")
    for f in (kp_files + [yolo_file, combined_file]):
        if f:
            print(f"  → {os.path.basename(f)}")
    print("="*55)
    print("\n  Buka folder 'visualizations' untuk melihat hasilnya!")
