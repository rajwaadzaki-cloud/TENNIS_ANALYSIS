import cv2
import sys
import numpy as np
sys.path.append('../')
import constants
from utils import (
    convert_meters_to_pixel_distance,
    convert_pixel_distance_to_meters,
    get_center_of_bbox,
    measure_distance
)

class MiniCourt():
    def __init__(self, frame):
        self.drawing_rectangle_width = 250
        self.drawing_rectangle_height = 500
        self.buffer = 50
        self.padding_court = 20

        self.set_canvas_background_box_position(frame)
        self.set_mini_court_position()
        self.set_court_drawing_key_points()
        self.set_court_lines()

    # --- Conversion helpers (separate X and Y scale) ---
    def convert_meters_to_pixels_x(self, meters):
        return convert_meters_to_pixel_distance(
            meters,
            constants.DOUBLE_LINE_WIDTH,
            self.court_drawing_width
        )

    def convert_meters_to_pixels_y(self, meters):
        return convert_meters_to_pixel_distance(
            meters,
            constants.HALF_COURT_LINE_HEIGHT * 2,
            self.court_drawing_height
        )

    # --- Key points ---
    def set_court_drawing_key_points(self):
        drawing_key_points = [0] * 28

        singles_margin = self.convert_meters_to_pixels_x(constants.DOUBLE_ALLY_DIFFERENCE)
        no_mans_land   = self.convert_meters_to_pixels_y(constants.NO_MANS_LAND_HEIGHT)

        # Y coordinates (symmetric from top and bottom)
        y_top          = int(self.court_start_y)
        y_bottom       = int(self.court_end_y)
        y_service_far  = int(self.court_start_y + no_mans_land)
        y_service_near = int(self.court_end_y   - no_mans_land)

        # X coordinates (symmetric from left and right)
        x_left_doubles  = int(self.court_start_x)
        x_right_doubles = int(self.court_end_x)
        x_left_singles  = int(self.court_start_x + singles_margin)
        x_right_singles = int(self.court_end_x   - singles_margin)
        x_center        = int((x_left_singles + x_right_singles) / 2)

        # point 0: singles top-left
        drawing_key_points[0]  = x_left_singles;  drawing_key_points[1]  = y_top
        # point 1: singles top-right
        drawing_key_points[2]  = x_right_singles; drawing_key_points[3]  = y_top
        # point 2: singles bottom-left
        drawing_key_points[4]  = x_left_singles;  drawing_key_points[5]  = y_bottom
        # point 3: singles bottom-right
        drawing_key_points[6]  = x_right_singles; drawing_key_points[7]  = y_bottom
        # point 4: far service line left
        drawing_key_points[8]  = x_left_singles;  drawing_key_points[9]  = y_service_far
        # point 5: far service line right
        drawing_key_points[10] = x_right_singles; drawing_key_points[11] = y_service_far
        # point 6: near service line left
        drawing_key_points[12] = x_left_singles;  drawing_key_points[13] = y_service_near
        # point 7: near service line right
        drawing_key_points[14] = x_right_singles; drawing_key_points[15] = y_service_near
        # point 8: center service line top
        drawing_key_points[16] = x_center;        drawing_key_points[17] = y_service_far
        # point 9: center service line bottom
        drawing_key_points[18] = x_center;        drawing_key_points[19] = y_service_near
        # point 10: doubles top-left
        drawing_key_points[20] = x_left_doubles;  drawing_key_points[21] = y_top
        # point 11: doubles top-right
        drawing_key_points[22] = x_right_doubles; drawing_key_points[23] = y_top
        # point 12: doubles bottom-left
        drawing_key_points[24] = x_left_doubles;  drawing_key_points[25] = y_bottom
        # point 13: doubles bottom-right
        drawing_key_points[26] = x_right_doubles; drawing_key_points[27] = y_bottom

        self.drawing_key_points = drawing_key_points

    def set_court_lines(self):
        self.lines = [
            (0, 2),   # singles left sideline
            (1, 3),   # singles right sideline
            (0, 1),   # singles top baseline
            (2, 3),   # singles bottom baseline
            (4, 5),   # far service line
            (6, 7),   # near service line
            (10, 12), # doubles left sideline
            (11, 13), # doubles right sideline
            (10, 11), # doubles top baseline
            (12, 13), # doubles bottom baseline
        ]



    def set_mini_court_position(self):
        self.court_start_x = self.start_x + self.padding_court
        self.court_start_y = self.start_y + self.padding_court
        self.court_end_x   = self.end_x - self.padding_court
        self.court_end_y   = self.end_y - self.padding_court
        self.court_drawing_width  = self.court_end_x - self.court_start_x
        self.court_drawing_height = self.court_end_y - self.court_start_y

    def set_canvas_background_box_position(self, frame):
        frame = frame.copy()
        frame_h, frame_w = frame.shape[:2]

        # Clamp rectangle size to fit within the video frame
        rect_width  = min(self.drawing_rectangle_width,  frame_w - 2 * self.buffer)
        rect_height = min(self.drawing_rectangle_height, frame_h - 2 * self.buffer)

        self.end_x   = frame_w - self.buffer
        self.start_x = self.end_x - rect_width
        self.start_y = self.buffer
        self.end_y   = self.start_y + rect_height

    # --- Drawing ---

    def draw_court(self, frame):
        # Gambar titik (dots) merah di setiap keypoint
        for i in range(0, len(self.drawing_key_points), 2):
            x = int(self.drawing_key_points[i])
            y = int(self.drawing_key_points[i + 1])
            cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)

        # Draw Lines
        for line in self.lines:
            start_point = (int(self.drawing_key_points[line[0]*2]), int(self.drawing_key_points[line[0]*2+1]))
            end_point = (int(self.drawing_key_points[line[1]*2]), int(self.drawing_key_points[line[1]*2+1]))
            cv2.line(frame, start_point, end_point, (0, 0, 0), 2)

        # Draw Net (garis biru di tengah lapangan)
        net_y = int((self.drawing_key_points[1] + self.drawing_key_points[5]) / 2)
        net_start_point = (int(self.drawing_key_points[20]), net_y)
        net_end_point   = (int(self.drawing_key_points[22]), net_y)
        cv2.line(frame, net_start_point, net_end_point, (255, 0, 0), 2)

        return frame

    def draw_background_rectangle(self, frame):
        shapes = frame.copy()
        cv2.rectangle(shapes,
            (self.start_x, self.start_y),
            (self.end_x, self.end_y),
            (255, 255, 255), cv2.FILLED)
        return cv2.addWeighted(frame, 0.5, shapes, 0.5, 0)

    def draw_mini_court(self, frames):
        output_frames = []
        for frame in frames:
            frame = self.draw_background_rectangle(frame)
            frame = self.draw_court(frame)
            output_frames.append(frame)
        return output_frames

    def get_start_point_of_mini_court(self):
        return (self.start_x, self.start_y)

    def get_width_of_mini_court(self):
        return self.court_drawing_width

    def get_court_drawing_keypoints(self):
        return self.drawing_key_points

    # ---  Coordinate Conversion ---

    def get_mini_court_coordinates(self, object_position, closest_keypoint, closest_keypoint_index, player_height_in_pixels, player_height_in_meters):
        """
        Mengkonversi posisi objek (pemain/bola) di frame asli
        ke koordinat di mini court.
        """
        # Jarak dari objek ke keypoint referensi (dalam piksel frame asli)
        distance_from_keypoint_x_pixels = object_position[0] - closest_keypoint[0]
        distance_from_keypoint_y_pixels = object_position[1] - closest_keypoint[1]

        # Konversi ke meter menggunakan tinggi pemain sebagai referensi skala
        distance_from_keypoint_x_meters = convert_pixel_distance_to_meters(
            distance_from_keypoint_x_pixels,
            player_height_in_meters,
            player_height_in_pixels
        )
        distance_from_keypoint_y_meters = convert_pixel_distance_to_meters(
            distance_from_keypoint_y_pixels,
            player_height_in_meters,
            player_height_in_pixels
        )

        # Konversi meter ke piksel di mini court
        mini_court_x_distance = self.convert_meters_to_pixels_x(distance_from_keypoint_x_meters)
        mini_court_y_distance = self.convert_meters_to_pixels_y(distance_from_keypoint_y_meters)

        # Posisi keypoint referensi di mini court
        closest_mini_court_keypoint = (
            self.drawing_key_points[closest_keypoint_index * 2],
            self.drawing_key_points[closest_keypoint_index * 2 + 1]
        )

        # Posisi akhir di mini court
        mini_court_player_position = (
            int(closest_mini_court_keypoint[0] + mini_court_x_distance),
            int(closest_mini_court_keypoint[1] + mini_court_y_distance)
        )

        return mini_court_player_position

    def convert_bounding_boxes_to_mini_court_coordinates(self, player_boxes, ball_boxes, original_court_keypoints):
        """
        Konversi posisi pemain & bola dari frame asli ke koordinat mini court
        menggunakan Homography Transform (perspektif-aware, akurat).
        """
        # Mapping yang BENAR antara keypoint model dan mini court drawing keypoints:
        #
        #  Real KP 4  (x=665,  y=305) → Mini KP 0  (singles top-left)
        #  Real KP 1  (x=1310, y=305) → Mini KP 1  (singles top-right)
        #  Real KP 2  (x=379,  y=857) → Mini KP 12 (doubles bottom-left)
        #  Real KP 3  (x=1578, y=858) → Mini KP 13 (doubles bottom-right)
        #
        # real_indices[i] ↔ mini_indices[i]
        real_kp_indices = [4, 1, 2, 3]
        mini_kp_indices = [0, 1, 12, 13]

        src_pts = np.array([
            [original_court_keypoints[i * 2], original_court_keypoints[i * 2 + 1]]
            for i in real_kp_indices
        ], dtype=np.float32)

        dst_pts = np.array([
            [self.drawing_key_points[i * 2], self.drawing_key_points[i * 2 + 1]]
            for i in mini_kp_indices
        ], dtype=np.float32)

        # Hitung matriks homography sekali untuk semua frame
        H, _ = cv2.findHomography(src_pts, dst_pts)

        player_mini_court_detections = []
        ball_mini_court_detections   = []

        for frame_num, player_bbox in enumerate(player_boxes):
            ball_box = ball_boxes[frame_num]

            # ---- Konversi Pemain ----
            player_mini_court_dict = {}
            for player_id, bbox in player_bbox.items():
                # Titik kaki pemain: center-bottom bounding box
                foot_x = (bbox[0] + bbox[2]) / 2
                foot_y = bbox[3]
                pt = np.array([[[foot_x, foot_y]]], dtype=np.float32)
                mini_pt = cv2.perspectiveTransform(pt, H)[0][0]
                player_mini_court_dict[player_id] = (int(mini_pt[0]), int(mini_pt[1]))

            player_mini_court_detections.append(player_mini_court_dict)

            # ---- Konversi Bola ----
            ball_mini_court_dict = {}
            if 1 in ball_box and ball_box[1] is not None:
                ball_bbox = ball_box[1]
                cx = (ball_bbox[0] + ball_bbox[2]) / 2
                cy = (ball_bbox[1] + ball_bbox[3]) / 2
                pt = np.array([[[cx, cy]]], dtype=np.float32)
                mini_pt = cv2.perspectiveTransform(pt, H)[0][0]
                ball_mini_court_dict[1] = (int(mini_pt[0]), int(mini_pt[1]))

            ball_mini_court_detections.append(ball_mini_court_dict)

        return player_mini_court_detections, ball_mini_court_detections


    def draw_points_on_mini_court(self, frames, positions, color=(0, 255, 0)):
        for frame_num, frame in enumerate(frames):
            for _, position in positions[frame_num].items():
                x, y = position
                x = int(x)
                y = int(y)
                
                # Radius titik
                radius = 5
                
                # Batasi (clamp) agar titik tidak keluar dari batas background putih
                x = max(self.start_x + radius, min(x, self.end_x - radius))
                y = max(self.start_y + radius, min(y, self.end_y - radius))
                
                cv2.circle(frame, (x, y), radius, color, -1)
        return frames