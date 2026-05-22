import time
import urllib.request
from collections import deque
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
SEQUENCE_DIR = Path(__file__).parent / "data" / "sequences"
TARGET_LABELS = ["yes", "no", "hello", "iloveyou", "thanks"]
SEQUENCE_LENGTH = 30
TARGET_SAMPLES_PER_LABEL = 150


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


def process_frame(frame, tracker, frame_index: int):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    return tracker.detect_for_video(mp_image, frame_index * 33)


def extract_landmark_array(result: vision.HandLandmarkerResult) -> np.ndarray | None:
    if not result.hand_landmarks:
        return None
    hand_landmarks = result.hand_landmarks[0]
    arr = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32)
    return normalize_landmarks(arr).flatten()


def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    centered = landmarks - landmarks[0]
    max_norm = np.max(np.linalg.norm(centered[:, :2], axis=1))
    scale = max(max_norm, 1e-6)
    return centered / scale


def draw_landmarks(frame, result: vision.HandLandmarkerResult) -> None:
    if not result.hand_landmarks:
        return
    h, w = frame.shape[:2]
    connections = vision.HandLandmarksConnections.HAND_CONNECTIONS
    for hand_landmarks in result.hand_landmarks:
        points = []
        for lm in hand_landmarks:
            x, y = int(lm.x * w), int(lm.y * h)
            points.append((x, y))
            cv2.circle(frame, (x, y), 3, (0, 255, 255), -1)
        for c in connections:
            cv2.line(frame, points[c.start], points[c.end], (255, 0, 255), 2)


def save_sequence(label: str, sequence: np.ndarray) -> None:
    label_dir = SEQUENCE_DIR / label
    label_dir.mkdir(parents=True, exist_ok=True)
    file_name = f"{int(time.time() * 1000)}.npy"
    np.save(label_dir / file_name, sequence)


def get_label_counts() -> dict[str, int]:
    """Return number of saved sequences per label."""
    counts = {}
    for label in TARGET_LABELS:
        label_dir = SEQUENCE_DIR / label
        counts[label] = len(list(label_dir.glob("*.npy"))) if label_dir.exists() else 0
    return counts


def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")
    tracker = create_hand_tracker()
    frame_index = 0
    label_index = 0
    label_counts = get_label_counts()
    saved_count = sum(label_counts.values())
    previous_time = time.time()
    landmark_buffer: deque[np.ndarray] = deque(maxlen=SEQUENCE_LENGTH)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            result = process_frame(frame, tracker, frame_index)
            frame_index += 1
            draw_landmarks(frame, result)

            landmarks = extract_landmark_array(result)
            if landmarks is not None:
                landmark_buffer.append(landmarks)

            fps = 1.0 / max(time.time() - previous_time, 1e-6)
            previous_time = time.time()

            active_label = TARGET_LABELS[label_index]
            min_count = min(label_counts.values())
            cv2.putText(frame, f"Label: {active_label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, f"Saved total: {saved_count}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"{active_label}: {label_counts[active_label]}/{TARGET_SAMPLES_PER_LABEL}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Lowest label count: {min_count}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Frames in buffer: {len(landmark_buffer)}/{SEQUENCE_LENGTH}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, "c: save | n/p: change label | q: quit", (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Collect Sequence Data", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("n"):
                label_index = (label_index + 1) % len(TARGET_LABELS)
            if key == ord("p"):
                label_index = (label_index - 1) % len(TARGET_LABELS)
            if key == ord("c"):
                if len(landmark_buffer) == SEQUENCE_LENGTH:
                    sequence = np.array(landmark_buffer, dtype=np.float32)
                    save_sequence(active_label, sequence)
                    saved_count += 1
                    label_counts[active_label] += 1
                    print(
                        f"Saved sequence {saved_count} for '{active_label}' "
                        f"({label_counts[active_label]}/{TARGET_SAMPLES_PER_LABEL})"
                    )
                else:
                    print("Need full buffer before saving sequence.")
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
