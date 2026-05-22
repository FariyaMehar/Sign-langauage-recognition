import csv
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
    VisionTaskRunningMode,
)


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"
DATA_PATH = Path(__file__).parent / "data" / "landmarks.csv"
TARGET_LABELS = ["yes", "no", "hello", "iloveyou", "thanks"]
CAPTURE_KEY = "c"


def ensure_model_file() -> Path:
    if MODEL_PATH.exists():
        return MODEL_PATH
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, str(MODEL_PATH))
    return MODEL_PATH


def create_hand_tracker() -> vision.HandLandmarker:
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_model_file())),
        running_mode=VisionTaskRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def extract_landmark_array(result: vision.HandLandmarkerResult) -> np.ndarray | None:
    if not result.hand_landmarks:
        return None
    hand_landmarks = result.hand_landmarks[0]
    landmarks = np.array(
        [[landmark.x, landmark.y, landmark.z] for landmark in hand_landmarks],
        dtype=np.float32,
    )
    return landmarks.flatten()


def process_frame(frame, tracker, frame_index: int):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    timestamp_ms = frame_index * 33
    return tracker.detect_for_video(mp_image, timestamp_ms)


def append_sample(label: str, landmark_array: np.ndarray) -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    is_new_file = not DATA_PATH.exists()
    with DATA_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new_file:
            header = ["label"] + [f"f{i}" for i in range(63)]
            writer.writerow(header)
        writer.writerow([label, *landmark_array.tolist()])


def draw_landmarks(frame, result: vision.HandLandmarkerResult) -> None:
    if not result.hand_landmarks:
        return
    h, w = frame.shape[:2]
    connections = vision.HandLandmarksConnections.HAND_CONNECTIONS
    for hand_landmarks in result.hand_landmarks:
        points = []
        for landmark in hand_landmarks:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            points.append((x, y))
            cv2.circle(frame, (x, y), 3, (0, 255, 255), -1)
        for c in connections:
            cv2.line(frame, points[c.start], points[c.end], (255, 0, 255), 2)


def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")
    tracker = create_hand_tracker()
    label_index = 0
    frame_index = 0
    previous_time = time.time()
    saved_count = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = process_frame(frame, tracker, frame_index)
            frame_index += 1
            landmarks = extract_landmark_array(result)
            draw_landmarks(frame, result)

            fps = 1.0 / max(time.time() - previous_time, 1e-6)
            previous_time = time.time()

            active_label = TARGET_LABELS[label_index]
            cv2.putText(frame, f"Label: {active_label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, f"Saved: {saved_count}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"Press '{CAPTURE_KEY}' to save sample", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, "n: next label | p: prev label | q: quit", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Collect Sign Data", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("n"):
                label_index = (label_index + 1) % len(TARGET_LABELS)
            if key == ord("p"):
                label_index = (label_index - 1) % len(TARGET_LABELS)
            if key == ord(CAPTURE_KEY) and landmarks is not None:
                append_sample(active_label, landmarks)
                saved_count += 1
                print(f"Saved sample {saved_count} for label '{active_label}'")
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
