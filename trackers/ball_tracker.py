from ultralytics import YOLO
import cv2
import pickle
import pandas as pd
import os

class BallTracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def interpolate_ball_positions(self, ball_positions):
        # Ambil posisi atau None (bukan list kosong []) agar pandas otomatis mendeteksi NaN
        ball_positions = [x.get(1, [None, None, None, None]) for x in ball_positions]
        ball_positions = [x if len(x) > 0 else [None, None, None, None] for x in ball_positions]
        
        # convert the list into pandas data frame
        df_ball_positions = pd.DataFrame(ball_positions, columns=['x1', 'y1', 'x2', 'y2'])
        
        # Konversi paksa ke numerik (float) untuk menghindari ValueError downcasting
        df_ball_positions = df_ball_positions.astype(float)

        # ── Filter Outlier ──────────────────────────────────────────────────────
        # Hitung posisi tengah bola (cx, cy)
        df_ball_positions['cx'] = (df_ball_positions['x1'] + df_ball_positions['x2']) / 2
        df_ball_positions['cy'] = (df_ball_positions['y1'] + df_ball_positions['y2']) / 2

        # Gunakan threshold lompatan maksimal 90 pixel/frame (berdasarkan uji coba maks speed bola adalah 58px/frame)
        max_jump = 90.0  

        # Evaluasi secara iteratif membandingkan dengan posisi valid terakhir
        last_valid_idx = df_ball_positions['cx'].first_valid_index()
        if last_valid_idx is not None:
            last_valid_cx = df_ball_positions.loc[last_valid_idx, 'cx']
            last_valid_cy = df_ball_positions.loc[last_valid_idx, 'cy']

            for i in range(last_valid_idx + 1, len(df_ball_positions)):
                if pd.isna(df_ball_positions.loc[i, 'cx']):
                    continue
                
                cx = df_ball_positions.loc[i, 'cx']
                cy = df_ball_positions.loc[i, 'cy']
                
                dist = ((cx - last_valid_cx)**2 + (cy - last_valid_cy)**2)**0.5
                frame_gap = i - last_valid_idx
                dist_per_frame = dist / frame_gap
                
                if dist_per_frame > max_jump:
                    # Outlier! Jangan update referensi valid, dan hapus deteksi ini
                    df_ball_positions.loc[i, ['x1', 'y1', 'x2', 'y2', 'cx', 'cy']] = float('nan')
                else:
                    # Posisi normal, update referensi posisi valid terakhir
                    last_valid_cx = cx
                    last_valid_cy = cy
                    last_valid_idx = i

        # Hapus kolom bantu
        df_ball_positions.drop(columns=['cx', 'cy'], inplace=True)
        # ────────────────────────────────────────────────────────────────────────

        # Hanya interpolasi untuk gap (maks 15 frame berturut-turut)
        # Frame dengan gap lebih panjang dibiarkan NaN (bola dianggap keluar lapangan/mati)
        df_ball_positions = df_ball_positions.interpolate(limit=15, limit_direction='both')

        # Konversi: baris NaN → dict kosong {}, baris valid → {1: [x1,y1,x2,y2]}
        ball_positions = []
        for _, row in df_ball_positions.iterrows():
            if row.isnull().any():
                ball_positions.append({})  # tidak ada bola di frame ini
            else:
                ball_positions.append({1: row.tolist()})

        return ball_positions


    def get_ball_shot_frames(self, ball_positions):
        import numpy as np
        # 1. Pastikan kita menangani data kosong menjadi NaN agar bisa di-interpolasi
        ball_positions = [x.get(1, [np.nan, np.nan, np.nan, np.nan]) for x in ball_positions]
        ball_positions = [x if len(x) > 0 else [np.nan, np.nan, np.nan, np.nan] for x in ball_positions]
        
        df_ball_positions = pd.DataFrame(ball_positions, columns=['x1','y1','x2','y2'])
        df_ball_positions = df_ball_positions.astype(float)
        df_ball_positions = df_ball_positions.interpolate(limit=3, limit_direction='both')

        # 2. Persiapan kolom untuk mendeteksi hit (pantulan)
        df_ball_positions['ball_hit'] = 0
        df_ball_positions['mid_y'] = (df_ball_positions['y1'] + df_ball_positions['y2']) / 2
        df_ball_positions['mid_y_rolling_mean'] = df_ball_positions['mid_y'].rolling(window=5, min_periods=1, center=False).mean()
        df_ball_positions['delta_y'] = df_ball_positions['mid_y_rolling_mean'].diff()
        
        minimum_change_frames_for_hit = 10
        
        # 3. Loop deteksi dengan indentasi yang TEPAT
        for i in range(1, len(df_ball_positions) - int(minimum_change_frames_for_hit * 1.2)):
            negative_position_change = df_ball_positions['delta_y'].iloc[i] > 0 and df_ball_positions['delta_y'].iloc[i+1] < 0
            positive_position_change = df_ball_positions['delta_y'].iloc[i] < 0 and df_ball_positions['delta_y'].iloc[i+1] > 0

            if negative_position_change or positive_position_change:
                change_count = 0 
                for change_frame in range(i+1, i + int(minimum_change_frames_for_hit * 1.2) + 1):
                    negative_position_change_following_frame = df_ball_positions['delta_y'].iloc[i] > 0 and df_ball_positions['delta_y'].iloc[change_frame] < 0
                    positive_position_change_following_frame = df_ball_positions['delta_y'].iloc[i] < 0 and df_ball_positions['delta_y'].iloc[change_frame] > 0

                    if negative_position_change and negative_position_change_following_frame:
                        change_count += 1
                    elif positive_position_change and positive_position_change_following_frame:
                        change_count += 1
            
                if change_count > minimum_change_frames_for_hit - 1:
                    df_ball_positions.loc[i, 'ball_hit'] = 1

        frame_nums_with_ball_hits = df_ball_positions[df_ball_positions['ball_hit'] == 1].index.tolist()
        return frame_nums_with_ball_hits


    def detect_frames(self, frames, read_from_stub=False, stub_path=None):
        ball_detections = []

        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path, 'rb') as f:
                ball_detections = pickle.load(f)
            return ball_detections

        for frame in frames:
            ball_dict = self.detect_frame(frame)
            ball_detections.append(ball_dict)

        if stub_path is not None:
            with open(stub_path, 'wb') as f:
                pickle.dump(ball_detections, f)

        return ball_detections

    def detect_frame(self, frame):
        results = self.model.predict(frame, conf=0.5)[0]

        ball_dict = {}
        best_conf = -1

        for box in results.boxes:
            result = box.xyxy.tolist()[0]
            x1, y1, x2, y2 = result
            conf = float(box.conf[0])

            width = x2 - x1
            height = y2 - y1

            # Filter 1: abaikan bbox yang terlalu besar
            if width > 80 or height > 80:
                continue

            # Filter 2: aspect ratio harus mendekati bulat (0.5 - 2.0)
            if height == 0:
                continue
            if (width / height) < 0.5 or (width / height) > 2.0:
                continue

            # Ambil hanya deteksi dengan confidence tertinggi
            if conf > best_conf:
                best_conf = conf
                ball_dict[1] = result

        return ball_dict


    def draw_bboxes(self, video_frames, ball_detections):
        output_video_frames = []
        for frame, ball_dict in zip(video_frames, ball_detections):
            for track_id, bbox in ball_dict.items():
                x1, y1, x2, y2 = bbox
                cv2.putText(frame, f"Ball ID: {track_id}", (int(x1), int(y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
            output_video_frames.append(frame)

        return output_video_frames