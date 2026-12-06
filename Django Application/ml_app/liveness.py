"""
Face Liveness Detection module integrated from sakethbachu/Face-Liveness-Detection.

Implements the repository's architecture using FakeCheck's existing stack
(PyTorch, OpenCV, dlib, and face_recognition_models):
  - LivenessNet: 32x32 CNN classifier (Conv -> ReLU -> BatchNorm -> MaxPool -> Dropout)
  - Eye Aspect Ratio (EAR) blink detector using dlib's 68-point facial landmarks
  - Face ROI detector (OpenCV Caffe SSD when available, dlib HOG fallback)
"""

import logging
import os
import secrets
from functools import lru_cache

import cv2
import dlib
import numpy as np
import torch
from django.conf import settings
from torch import nn

logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LIVENESS_CLASSES = ("FAKE", "REAL")
FACE_ROI_SIZE = 32

# 68-point facial landmark indices (matching demo.py)
RIGHT_EYE_POINTS = list(range(36, 42))
LEFT_EYE_POINTS = list(range(42, 48))

EYE_AR_THRESH = 0.25
EYE_AR_OPEN_THRESH = 0.26
EYE_AR_CONSEC_FRAMES = 1
EYE_AR_MAX_BLINK_FRAMES = 8
BLINK_VALID_FRAMES = 30
NO_FACE_RESET_FRAMES = 5
DEFAULT_FACE_CONFIDENCE = 0.5

# Randomized liveness challenges (ported from FakeCheck v1.1 challenge_response.py)
ALLOWED_CHALLENGE_TYPES = ("left", "right", "up", "down", "blink", "smile")
DEFAULT_CHALLENGE_LENGTH = 3
CHALLENGE_PROMPTS = {
    "left": "Turn Head Left",
    "right": "Turn Head Right",
    "up": "Look Up",
    "down": "Look Down",
    "blink": "Blink Naturally",
    "smile": "Smile",
}
_SYSTEM_RANDOM = secrets.SystemRandom()


class LivenessNet(nn.Module):
    """
    PyTorch port of LivenessNet from sakethbachu/Face-Liveness-Detection.

    Architecture:
      - Block 1: Conv(3->16, 3x3) -> ReLU -> BN -> Conv(16->16, 3x3) -> ReLU -> BN -> MaxPool(2) -> Dropout(0.25)
      - Block 2: Conv(16->32, 3x3) -> ReLU -> BN -> Conv(32->32, 3x3) -> ReLU -> BN -> MaxPool(2) -> Dropout(0.25)
      - Head:    Flatten -> Linear(32*8*8, 64) -> ReLU -> BN -> Dropout(0.5) -> Linear(64, classes)
    """

    def __init__(self, width=FACE_ROI_SIZE, height=FACE_ROI_SIZE, depth=3, classes=2):
        super().__init__()
        self.width = width
        self.height = height
        self.depth = depth
        self.classes = classes

        self.features = nn.Sequential(
            # First CONV => RELU => CONV => RELU => POOL layer set
            nn.Conv2d(depth, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(16),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(16),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),

            # Second CONV => RELU => CONV => RELU => POOL layer set
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),
        )

        flat_dim = 32 * (height // 4) * (width // 4)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 64),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(64),
            nn.Dropout(0.5),
            nn.Linear(64, classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def eye_aspect_ratio(eye):
    """Compute Eye Aspect Ratio (EAR) from 6 (x, y) eye landmark coordinates."""
    pts = np.asarray(eye, dtype=np.float32)
    if pts.shape[0] < 6:
        return 0.0
    a = np.linalg.norm(pts[1] - pts[5])
    b = np.linalg.norm(pts[2] - pts[4])
    c = np.linalg.norm(pts[0] - pts[3])
    if c <= 1e-6:
        return 0.0
    return float((a + b) / (2.0 * c))


def _resolve_landmark_model_path():
    custom_path = os.path.join(
        settings.PROJECT_DIR, "models", "shape_predictor_68_face_landmarks.dat"
    )
    if os.path.isfile(custom_path):
        return custom_path

    import face_recognition_models

    return face_recognition_models.pose_predictor_model_location()


@lru_cache(maxsize=1)
def get_landmark_predictor():
    """Load dlib frontal face detector and 68-point shape predictor once per worker."""
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(_resolve_landmark_model_path())
    return detector, predictor


@lru_cache(maxsize=1)
def get_caffe_face_detector():
    """Load OpenCV Caffe SSD face detector if model files are present in models/."""
    models_dir = os.path.join(settings.PROJECT_DIR, "models")
    proto_path = os.path.join(models_dir, "deploy.prototxt")
    weights_path = os.path.join(models_dir, "res10_300x300_ssd_iter_140000.caffemodel")
    if os.path.isfile(proto_path) and os.path.isfile(weights_path):
        try:
            return cv2.dnn.readNetFromCaffe(proto_path, weights_path)
        except Exception:
            logger.exception("Failed to load Caffe SSD face detector; using dlib fallback.")
    return None


@lru_cache(maxsize=1)
def get_liveness_model():
    """
    Load trained PyTorch LivenessNet checkpoint if available at models/liveness_model.pt.
    Returns (model, is_trained_checkpoint).
    """
    model = LivenessNet(width=FACE_ROI_SIZE, height=FACE_ROI_SIZE, depth=3, classes=2).to(DEVICE)
    checkpoint_path = os.path.join(settings.PROJECT_DIR, "models", "liveness_model.pt")
    if os.path.isfile(checkpoint_path):
        state = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
        if isinstance(state, dict) and "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"], strict=True)
        else:
            model.load_state_dict(state, strict=True)
        model.eval()
        return model, True

    model.eval()
    return model, False


def detect_face_boxes(frame_bgr, confidence_threshold=DEFAULT_FACE_CONFIDENCE):
    """
    Detect face bounding boxes [(startX, startY, endX, endY, confidence), ...].
    Uses OpenCV Caffe SSD if available, otherwise dlib frontal face detector.
    """
    h, w = frame_bgr.shape[:2]
    net = get_caffe_face_detector()
    boxes = []

    if net is not None:
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame_bgr, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0),
        )
        net.setInput(blob)
        detections = net.forward()
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf > confidence_threshold:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                start_x, start_y, end_x, end_y = box.astype("int")
                start_x = max(0, start_x)
                start_y = max(0, start_y)
                end_x = min(w, end_x)
                end_y = min(h, end_y)
                if end_x > start_x and end_y > start_y:
                    boxes.append((start_x, start_y, end_x, end_y, conf))
        if boxes:
            return boxes

    dlib_detector, _ = get_landmark_predictor()
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    for rect in dlib_detector(gray, 0):
        start_x = max(0, rect.left())
        start_y = max(0, rect.top())
        end_x = min(w, rect.right())
        end_y = min(h, rect.bottom())
        if end_x > start_x and end_y > start_y:
            boxes.append((start_x, start_y, end_x, end_y, 1.0))
    return boxes


def _preprocess_face_roi(face_bgr):
    """Resize face ROI to 32x32 and normalize to [0, 1] CHW tensor."""
    resized = cv2.resize(face_bgr, (FACE_ROI_SIZE, FACE_ROI_SIZE))
    arr = resized.astype(np.float32) / 255.0
    tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1))).unsqueeze(0)
    return tensor


def _heuristic_liveness_score(face_bgr):
    """
    Anti-spoofing fallback when no trained liveness_model.pt checkpoint is present.
    Combines:
      - FFT high-frequency moire/pixel-grid detection (catches phone/monitor screens)
      - Specular glare ratio (catches glossy phone glass & laminated prints)
      - YCrCb skin-chroma richness & Laplacian micro-texture
    """
    resized = cv2.resize(face_bgr, (128, 128))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # 1. 2D FFT high-frequency energy ratio (moire / screen subpixel grid)
    f = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
    mag = np.log1p(np.abs(f))
    cy, cx = 64, 64
    yy, xx = np.ogrid[:128, :128]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    mid_band = float(np.mean(mag[(dist >= 8) & (dist < 28)]))
    high_band = float(np.mean(mag[dist >= 34]))
    moire_ratio = high_band / max(mid_band, 1e-5)
    # Screens tend to have elevated high-frequency grid energy (moire_ratio > 0.68)
    moire_penalty = float(np.clip((moire_ratio - 0.62) / 0.25, 0.0, 1.0))

    # 2. Specular glare / clipped highlight ratio on phone glass
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    glare_mask = (hsv[:, :, 2] > 242) & (hsv[:, :, 1] < 35)
    glare_ratio = float(np.mean(glare_mask))
    glare_penalty = float(np.clip(glare_ratio / 0.08, 0.0, 1.0))

    # 3. Natural skin chroma & focus texture
    ycrcb = cv2.cvtColor(resized, cv2.COLOR_BGR2YCrCb)
    cr_std = float(np.std(ycrcb[:, :, 1]))
    cb_std = float(np.std(ycrcb[:, :, 2]))
    chroma_score = min(1.0, (cr_std + cb_std) / 28.0)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Both overly blurry prints (<35) and overly sharp/aliased screens (>650) are penalized
    if lap_var < 35.0:
        texture_score = lap_var / 35.0 * 0.5
    elif lap_var > 650.0:
        texture_score = max(0.2, 1.0 - (lap_var - 650.0) / 800.0)
    else:
        texture_score = 0.85

    raw_score = 0.55 * texture_score + 0.45 * chroma_score - 0.55 * moire_penalty - 0.45 * glare_penalty
    real_prob = float(np.clip(raw_score, 0.05, 0.95))
    return real_prob


def score_face_roi(face_bgr):
    """
    Predict liveness probabilities (fake_prob, real_prob, used_trained_model) for a face crop.
    """
    model, is_trained = get_liveness_model()
    if is_trained:
        tensor = _preprocess_face_roi(face_bgr).to(DEVICE)
        with torch.inference_mode():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            # LabelEncoder sorts alphabetically: 0='fake', 1='real'
            fake_prob = float(probs[0].item())
            real_prob = float(probs[1].item())
        return fake_prob, real_prob, True

    real_prob = _heuristic_liveness_score(face_bgr)
    return 1.0 - real_prob, real_prob, False


def _resize_max_width(frame_bgr, width=600):
    h, w = frame_bgr.shape[:2]
    if w <= width or w == 0:
        return frame_bgr
    ratio = width / float(w)
    return cv2.resize(frame_bgr, (width, int(h * ratio)))


def _default_blink_state():
    return {
        "counter_left": 0,
        "counter_right": 0,
        "total_left": 0,
        "total_right": 0,
        "no_face_frames": 0,
        "frames_since_blink": 0,
    }


def generate_liveness_challenge(length=DEFAULT_CHALLENGE_LENGTH):
    """Generate a randomized challenge sequence and nonce (FakeCheck v1.1 pattern)."""
    count = max(1, min(int(length), len(ALLOWED_CHALLENGE_TYPES)))
    sequence = list(_SYSTEM_RANDOM.sample(ALLOWED_CHALLENGE_TYPES, count))
    return {
        "nonce": secrets.token_urlsafe(16),
        "sequence": sequence,
        "current_index": 0,
        "completed_steps": [],
        "all_completed": False,
    }


def _compute_pose_metrics(landmarks):
    """Extract normalized yaw, pitch, and smile ratios from 68-point landmarks."""
    left_eye_center = np.mean(landmarks[RIGHT_EYE_POINTS], axis=0)
    right_eye_center = np.mean(landmarks[LEFT_EYE_POINTS], axis=0)
    eye_mid = (left_eye_center + right_eye_center) / 2.0
    inter_ocular = max(1.0, float(np.linalg.norm(right_eye_center - left_eye_center)))

    nose_tip = landmarks[30]
    mouth_left = landmarks[48]
    mouth_right = landmarks[54]
    mouth_mid_y = float((mouth_left[1] + mouth_right[1]) / 2.0)

    yaw_ratio = float((nose_tip[0] - eye_mid[0]) / inter_ocular)
    v_span = max(1.0, mouth_mid_y - float(eye_mid[1]))
    pitch_ratio = float((nose_tip[1] - eye_mid[1]) / v_span)
    smile_ratio = float(np.linalg.norm(mouth_right - mouth_left) / inter_ocular)
    return {
        "yaw_ratio": yaw_ratio,
        "pitch_ratio": pitch_ratio,
        "smile_ratio": smile_ratio,
    }


def evaluate_challenge_step(landmarks, blinked_this_frame, active_challenge, baseline=None):
    """
    Evaluate whether 68-point facial landmarks satisfy the active challenge
    ('left', 'right', 'up', 'down', 'blink', or 'smile'), using both
    absolute thresholds and relative deltas from the user's neutral baseline.
    """
    if active_challenge == "blink":
        return bool(blinked_this_frame)

    m = _compute_pose_metrics(landmarks)
    yaw_ratio = m["yaw_ratio"]
    pitch_ratio = m["pitch_ratio"]
    smile_ratio = m["smile_ratio"]

    base_yaw = baseline.get("yaw_ratio") if baseline else None
    base_pitch = baseline.get("pitch_ratio") if baseline else None
    base_smile = baseline.get("smile_ratio") if baseline else None

    if active_challenge == "left":
        return yaw_ratio > 0.12 or (base_yaw is not None and (yaw_ratio - base_yaw) > 0.10)
    if active_challenge == "right":
        return yaw_ratio < -0.12 or (base_yaw is not None and (yaw_ratio - base_yaw) < -0.10)
    if active_challenge == "up":
        return pitch_ratio < 0.46 or (base_pitch is not None and (pitch_ratio - base_pitch) < -0.07)
    if active_challenge == "down":
        return pitch_ratio > 0.65 or (base_pitch is not None and (pitch_ratio - base_pitch) > 0.07)
    if active_challenge == "smile":
        return smile_ratio >= 0.82 or (base_smile is not None and (smile_ratio - base_smile) >= 0.09)
    return False


def analyze_frame_liveness(frame_bgr, blink_state=None, challenge_state=None):
    """
    Run single-frame face liveness + EAR blink + randomized challenge detection.
    Updates and returns blink_state and challenge_state alongside bounding box, EAR, and prediction.
    """
    state = _default_blink_state()
    if blink_state:
        state.update(blink_state)
    blink_state = state

    if challenge_state is None:
        challenge_state = generate_liveness_challenge()
    else:
        challenge_state = {
            "nonce": challenge_state.get("nonce", ""),
            "sequence": list(challenge_state.get("sequence", [])),
            "current_index": int(challenge_state.get("current_index", 0)),
            "completed_steps": list(challenge_state.get("completed_steps", [])),
            "all_completed": bool(challenge_state.get("all_completed", False)),
            "baseline": challenge_state.get("baseline"),
        }

    frame = _resize_max_width(frame_bgr, width=600)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dlib_detector, predictor = get_landmark_predictor()
    rects = dlib_detector(gray, 0)

    ear_left = None
    ear_right = None
    blinked_this_frame = False
    landmarks = None
    if rects:
        blink_state["no_face_frames"] = 0
        rect = max(rects, key=lambda r: (r.right() - r.left()) * (r.bottom() - r.top()))
        shape = predictor(gray, rect)
        landmarks = np.array([[p.x, p.y] for p in shape.parts()], dtype=np.float32)

        ear_left = eye_aspect_ratio(landmarks[LEFT_EYE_POINTS])
        ear_right = eye_aspect_ratio(landmarks[RIGHT_EYE_POINTS])

        if ear_left < EYE_AR_THRESH:
            blink_state["counter_left"] += 1
        elif ear_left >= EYE_AR_OPEN_THRESH:
            if EYE_AR_CONSEC_FRAMES <= blink_state["counter_left"] <= EYE_AR_MAX_BLINK_FRAMES:
                blink_state["total_left"] += 1
                blinked_this_frame = True
            blink_state["counter_left"] = 0

        if ear_right < EYE_AR_THRESH:
            blink_state["counter_right"] += 1
        elif ear_right >= EYE_AR_OPEN_THRESH:
            if EYE_AR_CONSEC_FRAMES <= blink_state["counter_right"] <= EYE_AR_MAX_BLINK_FRAMES:
                blink_state["total_right"] += 1
                blinked_this_frame = True
            blink_state["counter_right"] = 0

        if blinked_this_frame:
            blink_state["frames_since_blink"] = 0
        elif (blink_state["total_left"] + blink_state["total_right"]) > 0:
            blink_state["frames_since_blink"] += 1
    else:
        blink_state["no_face_frames"] += 1
        if blink_state["no_face_frames"] >= NO_FACE_RESET_FRAMES:
            blink_state = _default_blink_state()

    total_blinks = blink_state["total_left"] + blink_state["total_right"]
    boxes = detect_face_boxes(frame)

    def _challenge_summary():
        seq = challenge_state["sequence"]
        idx = challenge_state["current_index"]
        active = seq[idx] if (not challenge_state["all_completed"] and idx < len(seq)) else None
        return {
            "nonce": challenge_state["nonce"],
            "sequence": seq,
            "current_index": idx,
            "current_challenge": active,
            "current_prompt": CHALLENGE_PROMPTS.get(active, "All Challenges Completed") if active else "All Challenges Completed",
            "completed_steps": challenge_state["completed_steps"],
            "all_completed": challenge_state["all_completed"],
            "prompts": CHALLENGE_PROMPTS,
        }

    if not boxes:
        return {
            "face_detected": False,
            "label": "NO FACE",
            "confidence": 0.0,
            "real_probability": 0.0,
            "fake_probability": 0.0,
            "ear_left": round(ear_left, 3) if ear_left is not None else None,
            "ear_right": round(ear_right, 3) if ear_right is not None else None,
            "total_blinks": total_blinks,
            "left_blinks": blink_state["total_left"],
            "right_blinks": blink_state["total_right"],
            "box": None,
            "model_trained": get_liveness_model()[1],
            "blink_state": blink_state,
            "challenge_state": challenge_state,
            "challenge": _challenge_summary(),
            "frame_width": frame.shape[1],
            "frame_height": frame.shape[0],
        }

    start_x, start_y, end_x, end_y, _ = max(
        boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])
    )
    face_roi = frame[start_y:end_y, start_x:end_x]
    fake_prob, real_prob, model_trained = score_face_roi(face_roi)

    # Capture neutral baseline on the first valid face frame, then advance challenge steps
    seq = challenge_state["sequence"]
    if real_prob >= 0.5 and landmarks is not None and not challenge_state["all_completed"]:
        if challenge_state.get("baseline") is None:
            challenge_state["baseline"] = _compute_pose_metrics(landmarks)
        idx = challenge_state["current_index"]
        if idx < len(seq):
            active = seq[idx]
            if evaluate_challenge_step(
                landmarks,
                blinked_this_frame,
                active,
                baseline=challenge_state.get("baseline"),
            ):
                challenge_state["completed_steps"].append(active)
                challenge_state["current_index"] = idx + 1
                if challenge_state["current_index"] >= len(seq):
                    challenge_state["all_completed"] = True

    if real_prob < 0.5:
        label = "SPOOF"
        confidence = fake_prob
    elif challenge_state["all_completed"]:
        label = "REAL"
        confidence = real_prob
    else:
        label = "CHALLENGE"
        confidence = real_prob

    return {
        "face_detected": True,
        "label": label,
        "confidence": round(confidence * 100, 2),
        "real_probability": round(real_prob * 100, 2),
        "fake_probability": round(fake_prob * 100, 2),
        "ear_left": round(ear_left, 3) if ear_left is not None else None,
        "ear_right": round(ear_right, 3) if ear_right is not None else None,
        "total_blinks": total_blinks,
        "left_blinks": blink_state["total_left"],
        "right_blinks": blink_state["total_right"],
        "blink_verified": total_blinks >= 1,
        "box": [int(start_x), int(start_y), int(end_x), int(end_y)],
        "model_trained": model_trained,
        "blink_state": blink_state,
        "challenge_state": challenge_state,
        "challenge": _challenge_summary(),
        "frame_width": frame.shape[1],
        "frame_height": frame.shape[0],
    }
