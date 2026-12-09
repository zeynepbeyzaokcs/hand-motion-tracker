import math
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
]


class HandDetector:
    def __init__(
        self,
        max_hands=1,
        detection_con=0.4,
        presence_con=0.3,
        track_con=0.3,
        model_path="hand_landmarker.task"
    ):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_con,
            min_hand_presence_confidence=presence_con,
            min_tracking_confidence=track_con
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.results = None
        self.last_ts = 0

    def find_hands(self, frame, draw=True):
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

        # VIDEO modu her karede kesin artan (monotonic) ms zaman damgası ister
        ts = int(time.perf_counter() * 1000)
        if ts <= self.last_ts:
            ts = self.last_ts + 1
        self.last_ts = ts

        self.results = self.detector.detect_for_video(mp_image, ts)

        if draw:
            self.draw_hands(frame)
        return frame

    def draw_hands(self, frame):
        if self.results and self.results.hand_landmarks:
            h, w, _ = frame.shape
            for hand_lms in self.results.hand_landmarks:
                points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]
                for start_idx, end_idx in HAND_CONNECTIONS:
                    cv2.line(frame, points[start_idx], points[end_idx], (230, 230, 230), 2, cv2.LINE_AA)
                for cx, cy in points:
                    cv2.circle(frame, (cx, cy), 4, (60, 185, 245), cv2.FILLED, cv2.LINE_AA)
        return frame

    def find_positions(self, frame, hand_no=0):
        lm_list = []
        if self.results and self.results.hand_landmarks and len(self.results.hand_landmarks) > hand_no:
            my_hand = self.results.hand_landmarks[hand_no]
            h, w, _ = frame.shape
            for lm_id, lm in enumerate(my_hand):
                lm_list.append([lm_id, int(lm.x * w), int(lm.y * h)])
        return lm_list

    def fingers_up(self, lm_list):
        if not lm_list:
            return []

        tip_ids = [4, 8, 12, 16, 20]
        fingers = []

        # Y ekseni yerine 2D Öklid mesafesi kullanarak el eğiminden ve sağ/sol farkından bağımsız ölçüm yapılır
        thumb_tip = math.hypot(lm_list[4][1] - lm_list[17][1], lm_list[4][2] - lm_list[17][2])
        thumb_joint = math.hypot(lm_list[3][1] - lm_list[17][1], lm_list[3][2] - lm_list[17][2])
        fingers.append(1 if thumb_tip > thumb_joint * 1.10 else 0)

        wrist_x, wrist_y = lm_list[0][1], lm_list[0][2]
        for i in range(1, 5):
            tip_id = tip_ids[i]
            pip_id = tip_id - 2
            tip_dist = math.hypot(lm_list[tip_id][1] - wrist_x, lm_list[tip_id][2] - wrist_y)
            pip_dist = math.hypot(lm_list[pip_id][1] - wrist_x, lm_list[pip_id][2] - wrist_y)
            fingers.append(1 if tip_dist > pip_dist * 1.12 else 0)

        return fingers