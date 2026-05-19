import torch
import torchvision.transforms as transforms
import torchvision.models as models
import cv2
import numpy as np

class CourtLineDetector:
    def __init__(self, model_path):
        self.model = models.resnet50(weights=None)
        self.model.fc = torch.nn.Linear(self.model.fc.in_features, 14 * 2)
        self.model.load_state_dict(torch.load(model_path, map_location='cpu'))
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def predict(self, image):
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_tensor = self.transform(img_rgb).unsqueeze(0)

        with torch.no_grad():
            outputs = self.model(image_tensor)

        keypoints = outputs.squeeze().cpu().numpy()
        original_h, original_w = image.shape[:2]

        keypoints[::2] *= original_w
        keypoints[1::2] *= original_h

        # Manual fine-tuning untuk merapikan prediksi AI agar pas di sudut lapangan
        # (Model AI terkadang memiliki bias beberapa piksel, karena kamera statis kita bisa menyesuaikan)
        
        # Manual fine-tuning (x, y) offset untuk masing-masing 14 titik
        # Disesuaikan persis dengan sudut lapangan di video ini
        offsets = {
            0: (5, 0),    # Top left singles
            1: (30, 0),   # Top right singles (geser kanan lebih jauh, dan turun sedikit)
            2: (-10, 0),  # Bottom left singles 
            3: (-12, 0),  # Bottom right singles
            4: (5, 0),    
            5: (5, 0),    
            6: (30, 0),   # Top right doubles (geser kanan lebih jauh, dan turun sedikit)
            7: (-10, 0),  
            8: (5, 0),    
            9: (5, -3),   # Far service right 
            10: (5, 0),   
            11: (-10, 0), 
            12: (5, -3),  # Near service center 
            13: (-4, 0)   
        }

        for i, (dx, dy) in offsets.items():
            keypoints[i*2] += dx
            keypoints[i*2 + 1] += dy

        return keypoints

    def draw_keypoints(self, image, keypoints):
        for i in range(0, len(keypoints), 2):
            x = int(keypoints[i])
            y = int(keypoints[i + 1])
            cv2.circle(image, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(image, str(i // 2), (x + 5, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        return image

    def draw_keypoints_on_video(self, video_frames, keypoints):
        output_video_frames = []
        for frame in video_frames:
            frame = self.draw_keypoints(frame, keypoints)
            output_video_frames.append(frame)
        return output_video_frames
