import time
import urllib.request
from collections import deque
from collections import Counter
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
from tensorflow import keras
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
CLASSIFIER_PATH = Path(__file__).parent / "models" / "sign_classifier.joblib"
SEQUENCE_MODEL_PATH = Path(__file__).parent / "models" / "sign_sequence_model.keras"
SEQUENCE_LABELS_PATH = Path(__file__).parent / "models" / "sequence_labels.npy"
PREDICTION_CONFIDENCE_THRESHOLD = 0.70
SMOOTHING_WINDOW = 7


def ensure_model_file() -> Path:
    """Ensure hand landmarker model exists locally."""
    if MODEL_PATH.exists():
        return MODEL_PATH

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, str(MODEL_PATH))
    return MODEL_PATH


def open_camera(camera_index: int = 0) -> cv2.VideoCapture:
    """Open and return a webcam capture object."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")
    return cap


def create_hand_tracker() -> vision.HandLandmarker:
    """Create and return a MediaPipe HandLandmarker (Tasks API)."""
    model_path = ensure_model_file()
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=VisionTaskRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def calculate_fps(previous_time: float) -> tuple[float, float]:
    """Return current FPS and updated timestamp."""
    current_time = time.time()
    elapsed = current_time - previous_time
    fps = 1.0 / elapsed if elapsed > 0 else 0.0
    return fps, current_time


def draw_fps(frame, fps: float) -> None:
    """Draw FPS text on frame."""
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


def draw_ui_panel(
    frame,
    *,
    sign_label: str,
    confidence: float,
    mode_text: str,
    status_text: str,
    fps: float,
) -> None:
    """Draw a clean UI overlay with prediction and system status."""
    panel_x, panel_y = 12, 12
    panel_w, panel_h = 430, 190

    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (panel_x, panel_y),
        (panel_x + panel_w, panel_y + panel_h),
        (25, 25, 25),
        -1,
    )
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    cv2.rectangle(
        frame,
        (panel_x, panel_y),
        (panel_x + panel_w, panel_y + panel_h),
        (70, 70, 70),
        2,
    )

    cv2.putText(
        frame,
        "Sign Language Detector",
        (panel_x + 14, panel_y + 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Mode: {mode_text}",
        (panel_x + 14, panel_y + 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (120, 220, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Sign: {sign_label}",
        (panel_x + 14, panel_y + 92),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Status: {status_text}",
        (panel_x + 14, panel_y + 122),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (panel_x + 14, panel_y + 152),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (90, 255, 90),
        2,
        cv2.LINE_AA,
    )

    bar_x, bar_y = panel_x + 14, panel_y + 165
    bar_w, bar_h = panel_w - 28, 16
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (90, 90, 90), 1)
    fill_w = int(max(0.0, min(1.0, confidence)) * bar_w)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), (0, 220, 90), -1)
    cv2.putText(
        frame,
        f"Confidence: {confidence:.2f}",
        (bar_x + 6, bar_y - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )


    cv2.putText(
        frame,
        "Press Q to quit",
        (14, frame.shape[0] - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (230, 230, 230),
        2,
        cv2.LINE_AA,
    )


def draw_hand_landmarks(frame, result: vision.HandLandmarkerResult) -> None:
    """Draw all hand landmarks and their connections."""
    if not result.hand_landmarks:
        return

    frame_h, frame_w = frame.shape[:2]
    connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

    for hand_landmarks in result.hand_landmarks:
        points = []
        for landmark in hand_landmarks:
            x = int(landmark.x * frame_w)
            y = int(landmark.y * frame_h)
            points.append((x, y))
            cv2.circle(frame, (x, y), 3, (0, 255, 255), -1)

        for connection in connections:
            start = points[connection.start]
            end = points[connection.end]
            cv2.line(frame, start, end, (255, 0, 255), 2)


def process_frame(frame, hand_tracker, frame_index: int):
    """Run hand detection on a frame and return detection result."""
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    timestamp_ms = frame_index * 33
    return hand_tracker.detect_for_video(mp_image, timestamp_ms)


def extract_landmark_array(result: vision.HandLandmarkerResult) -> np.ndarray | None:
    """Extract 21 (x, y, z) landmarks and flatten to 63 values."""
    if not result.hand_landmarks:
        return None

    hand_landmarks = result.hand_landmarks[0]
    landmark_array = np.array(
        [[landmark.x, landmark.y, landmark.z] for landmark in hand_landmarks],
        dtype=np.float32,
    )
    return normalize_landmarks(landmark_array).flatten()


def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Normalize landmarks to reduce sensitivity to position and scale."""
    centered = landmarks - landmarks[0]  # Wrist as origin
    max_norm = np.max(np.linalg.norm(centered[:, :2], axis=1))
    scale = max(max_norm, 1e-6)
    return centered / scale


def load_classifier():
    """Load trained sign classifier from disk."""
    if not CLASSIFIER_PATH.exists():
        return None
    return joblib.load(CLASSIFIER_PATH)


def load_sequence_model():
    """Load sequence model and labels if available."""
    if not (SEQUENCE_MODEL_PATH.exists() and SEQUENCE_LABELS_PATH.exists()):
        return None, None
    model = keras.models.load_model(SEQUENCE_MODEL_PATH)
    labels = np.load(SEQUENCE_LABELS_PATH, allow_pickle=False)
    return model, labels


def predict_sign(classifier, landmark_array: np.ndarray) -> tuple[str, float]:
    """Predict sign label and confidence from flattened landmarks."""
    probabilities = classifier.predict_proba([landmark_array])[0]
    best_index = int(np.argmax(probabilities))
    label = classifier.classes_[best_index]
    confidence = float(probabilities[best_index])
    return label, confidence


def predict_sign_sequence(
    sequence_model, sequence_labels: np.ndarray, sequence_frames: deque[np.ndarray]
) -> tuple[str, float] | None:
    """Predict sign using a sequence model from landmark history."""
    if sequence_model is None:
        return None
    seq_len = sequence_model.input_shape[1]
    if seq_len is None or len(sequence_frames) < seq_len:
        return None
    sequence_array = np.array(list(sequence_frames)[-seq_len:], dtype=np.float32)
    probabilities = sequence_model.predict(
        np.expand_dims(sequence_array, axis=0), verbose=0
    )[0]
    best_index = int(np.argmax(probabilities))
    return str(sequence_labels[best_index]), float(probabilities[best_index])


def smooth_prediction(
    history: deque[tuple[str, float]], label: str, confidence: float
) -> tuple[str, float]:
    """Smooth predictions using majority vote and best confidence."""
    history.append((label, confidence))
    majority_label = Counter(item[0] for item in history).most_common(1)[0][0]
    majority_conf = max(c for l, c in history if l == majority_label)
    return majority_label, majority_conf


def apply_confidence_threshold(label: str, confidence: float) -> tuple[str, float]:
    """Use Unknown when confidence is below threshold."""
    if confidence < PREDICTION_CONFIDENCE_THRESHOLD:
        return "Unknown", confidence
    return label, confidence


def run_webcam_feed() -> None:
    """Open webcam, detect one hand, and run real-time sign prediction."""
    cap = open_camera()
    hand_tracker = create_hand_tracker()
    classifier = load_classifier()
    sequence_model, sequence_labels = load_sequence_model()
    sequence_frames: deque[np.ndarray] = deque(maxlen=90)
    prediction_history: deque[tuple[str, float]] = deque(maxlen=SMOOTHING_WINDOW)
    previous_time = time.time()
    frame_index = 0

    try:
        while True:
            success, frame = cap.read()
            if not success:
                print("Failed to read frame from webcam.")
                break

            result = process_frame(frame, hand_tracker, frame_index)
            frame_index += 1
            landmark_array = extract_landmark_array(result)
            draw_hand_landmarks(frame, result)

            if landmark_array is not None:
                sequence_frames.append(landmark_array)
            else:
                sequence_frames.clear()
                prediction_history.clear()

            sequence_prediction = None
            if sequence_model is not None and sequence_labels is not None:
                sequence_prediction = predict_sign_sequence(
                    sequence_model, sequence_labels, sequence_frames
                )

            mode_text = "none"
            status_text = "Waiting for hand"
            sign_label = "--"
            confidence = 0.0

            if sequence_prediction is not None:
                label, confidence = sequence_prediction
                label, confidence = smooth_prediction(prediction_history, label, confidence)
                label, confidence = apply_confidence_threshold(label, confidence)
                sign_label = label
                mode_text = "sequence"
                status_text = "Sequence model active"
            elif classifier is None:
                mode_text = "none"
                status_text = "Train a model first"
            elif landmark_array is not None:
                label, confidence = predict_sign(classifier, landmark_array)
                label, confidence = smooth_prediction(prediction_history, label, confidence)
                label, confidence = apply_confidence_threshold(label, confidence)
                sign_label = label
                mode_text = "single-frame"
                status_text = "Single-frame fallback"
            else:
                status_text = "No hand detected"

            fps, previous_time = calculate_fps(previous_time)
            draw_ui_panel(
                frame,
                sign_label=sign_label,
                confidence=confidence,
                mode_text=mode_text,
                status_text=status_text,
                fps=fps,
            )

            cv2.imshow("MediaPipe Hand Tracking", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        hand_tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_webcam_feed()
