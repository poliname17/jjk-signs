import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def ensure_model():
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Скачиваю модель в {MODEL_PATH} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH

class HandTracker:
    def __init__(self, num_hands=2):
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(ensure_model())),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._t0 = time.perf_counter()
        self._last_ts = -1

    def process(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data = rgb)

        ts = int((time.perf_counter() - self._t0)*1000)
        ts = max(ts, self._last_ts+1)
        self._last_ts = ts

        result = self._landmarker.detect_for_video(mp_image, ts)
        h, w = frame_bgr.shape[:2]
        hands = []
        for lms in result.hand_landmarks:
            hands.append(np.array([[lm.x*w, lm.y*h, lm.z*w] for lm in lms], dtype = np.float32))
        hands.sort(key = lambda p : p[0,0])
        return hands

def draw_hands(frame, hands):
    for pts in hands:
        xy = [(int(x), int(y)) for x, y in pts[:, :2]]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, xy[a], xy[b], (0,255,0), 2)
        for p in xy:
            cv2.circle(frame, p, 4, (0, 0, 255), -1)
