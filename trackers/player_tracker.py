import cv2
import pickle
import os
from ultralytics import YOLO
import sys
sys.path.append('../')
from utils import get_center_of_bbox, measure_distance

class PlayerTracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def choose_and_filter_players(self, court_keypoints, player_detections):
        chosen_players = self.choose_players(court_keypoints, player_detections)
        # chosen_players diurutkan berdasarkan movement (tertinggi = pemain utama)
        # Rank 0 → Player 1 (movement tertinggi)
        # Rank 1 → Player 2
        # Rank 2+ → alt ID dari Player 1 (tracker kehilangan lalu dapat ID baru)

        # Buat pemetaan: original track_id → normalized player number (1 atau 2)
        id_to_player = {}
        if len(chosen_players) >= 1:
            id_to_player[chosen_players[0]] = 1   # ID 17 → Player 1
        if len(chosen_players) >= 2:
            id_to_player[chosen_players[1]] = 2   # ID 3  → Player 2
        for extra_id in chosen_players[2:]:
            id_to_player[extra_id] = 1             # ID 1  → Player 1 (alt ID)

        print(f"ID mapping: { {k: f'Player {v}' for k, v in id_to_player.items()} }")

        filtered_player_detections = []
        for player_dict in player_detections:
            filtered = {}
            for track_id, bbox in player_dict.items():
                if track_id in id_to_player:
                    player_num = id_to_player[track_id]
                    if player_num not in filtered:  # hindari overwrite jika 2 alt ID muncul bersamaan
                        filtered[player_num] = bbox
            filtered_player_detections.append(filtered)

        return filtered_player_detections

    def choose_players(self, court_keypoints, player_detections):
        from collections import Counter

        # Hitung frekuensi dan kumpulkan semua posisi tiap track ID
        id_counter = Counter()
        id_positions = {}
        for player_dict in player_detections:
            for track_id, bbox in player_dict.items():
                id_counter[track_id] += 1
                center = get_center_of_bbox(bbox)
                if track_id not in id_positions:
                    id_positions[track_id] = []
                id_positions[track_id].append(center)

        # Hitung batas lapangan dari court keypoints
        kp_x = [court_keypoints[i] for i in range(0, len(court_keypoints), 2)]
        kp_y = [court_keypoints[i] for i in range(1, len(court_keypoints), 2)]
        court_min_x, court_max_x = min(kp_x), max(kp_x)
        court_min_y, court_max_y = min(kp_y), max(kp_y)
        margin_x = (court_max_x - court_min_x) * 0.1
        margin_y = (court_max_y - court_min_y) * 0.2

        # Ambil kandidat: muncul di >10% frame dan posisi rata-rata dalam court
        min_appearances = max(5, len(player_detections) * 0.1)
        candidate_ids = []
        for track_id, count in id_counter.items():
            if count < min_appearances:
                continue
            positions = id_positions[track_id]
            avg_x = sum(p[0] for p in positions) / len(positions)
            avg_y = sum(p[1] for p in positions) / len(positions)
            if (court_min_x - margin_x <= avg_x <= court_max_x + margin_x and
                    court_min_y - margin_y <= avg_y <= court_max_y + margin_y):
                candidate_ids.append(track_id)

        # Hitung movement score (variance posisi) — pemain tenis bergerak BANYAK
        # Wasit diam di kursi → variance rendah → tersaring
        movement_scores = []
        for track_id in candidate_ids:
            positions = id_positions[track_id]
            if len(positions) < 2:
                continue
            xs = [p[0] for p in positions]
            ys = [p[1] for p in positions]
            mean_x = sum(xs) / len(xs)
            mean_y = sum(ys) / len(ys)
            var_x = sum((x - mean_x) ** 2 for x in xs) / len(xs)
            var_y = sum((y - mean_y) ** 2 for y in ys) / len(ys)
            total_variance = var_x + var_y
            movement_scores.append((track_id, total_variance))
            print(f"  ID {track_id}: movement score = {total_variance:.1f} (muncul {id_counter[track_id]} frame)")

        # Pilih top 3 ID dengan pergerakan terbesar (untuk menangani transisi ID di awal video)
        # ID 1 dan ID 17 kemungkinan pemain yang sama — tracker kehilangan lalu dapat ID baru
        movement_scores.sort(key=lambda x: x[1], reverse=True)

        n = min(3, len(movement_scores))
        chosen_players = [movement_scores[i][0] for i in range(n)]

        return chosen_players

    def detect_frames(self, frames, read_from_stub=False, stub_path=None):
        player_detections = []

        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path, 'rb') as f:
                player_detections = pickle.load(f)
            return player_detections

        for frame in frames:
            player_dict = self.detect_frame(frame)
            player_detections.append(player_dict)

        if stub_path is not None:
            with open(stub_path, 'wb') as f:
                pickle.dump(player_detections, f)

        return player_detections

    def detect_frame(self, frame):
        results = self.model.track(frame, persist=True)[0]
        id_name_dict = results.names

        player_dict = {}
        for box in results.boxes:
            track_id = int(box.id.tolist()[0])
            result = box.xyxy.tolist()[0]
            object_cls_id = box.cls.tolist()[0]
            object_cls_name = id_name_dict[object_cls_id]
            if object_cls_name == "person":
                player_dict[track_id] = result

        return player_dict

    def draw_bboxes(self, video_frames, player_detections):
        output_video_frames = []
        for frame, player_dict in zip(video_frames, player_detections):
            for track_id, bbox in player_dict.items():
                x1, y1, x2, y2 = bbox
                cv2.putText(frame, f"Player ID: {track_id}", (int(bbox[0]), int(bbox[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            output_video_frames.append(frame)

        return output_video_frames