import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 21 eklem noktası arasındaki bağlantı çizgileri
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
]


class HandDetector:
    def __init__(self, max_hands=1, detection_con=0.7, track_con=0.5, model_path="hand_landmarker.task"):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_con,
            min_tracking_confidence=track_con
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.results = None

    def find_hands(self, frame, draw=True):
        # MediaPipe için RGB dönüşümü 
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        self.results = self.detector.detect(mp_image)

        if draw and self.results.hand_landmarks:
            h, w, _ = frame.shape
            for hand_lms in self.results.hand_landmarks:
                points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]
                for start_idx, end_idx in HAND_CONNECTIONS:
                    cv2.line(frame, points[start_idx], points[end_idx], (255, 255, 255), 2)
                for cx, cy in points:
                    cv2.circle(frame, (cx, cy), 4, (0, 0, 255), cv2.FILLED)
        return frame

    def find_positions(self, frame, hand_no=0):
        lm_list = []
        if self.results and self.results.hand_landmarks and len(self.results.hand_landmarks) > hand_no:
            my_hand = self.results.hand_landmarks[hand_no]
            h, w, _ = frame.shape
            for lm_id, lm in enumerate(my_hand):
                lm_list.append([lm_id, int(lm.x * w), int(lm.y * h)])
        return lm_list