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

EYE_AR_THRESH = 0.23
EYE_AR_OPEN_THRESH = 0.26
EYE_AR_CONSEC_FRAMES = 2
EYE_AR_MAX_BLINK_FRAMES = 8
BLINK_VALID_FRAMES = 25
NO_FACE_RESET_FRAMES = 3
DEFAULT_FACE_CONFIDENCE = 0.5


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


def analyze_frame_liveness(frame_bgr, blink_state=None):
    """
    Run single-frame face liveness + EAR blink detection (for real-time webcam mode).
    Updates and returns blink_state alongside bounding box, EAR, and prediction.
    """
    state = _default_blink_state()
    if blink_state:
        state.update(blink_state)
    blink_state = state

    frame = _resize_max_width(frame_bgr, width=600)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dlib_detector, predictor = get_landmark_predictor()
    rects = dlib_detector(gray, 0)

    ear_left = None
    ear_right = None
    blinked_this_frame = False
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
            "frame_width": frame.shape[1],
            "frame_height": frame.shape[0],
        }

    start_x, start_y, end_x, end_y, _ = max(
        boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])
    )
    face_roi = frame[start_y:end_y, start_x:end_x]
    fake_prob, real_prob, model_trained = score_face_roi(face_roi)

    # Require both anti-spoof ROI score AND a recent natural blink to mark REAL
    blink_verified = total_blinks >= 1 and blink_state["frames_since_blink"] <= BLINK_VALID_FRAMES
    if real_prob >= 0.5 and blink_verified:
        label = "REAL"
        confidence = real_prob
    elif real_prob >= 0.5 and not blink_verified:
        label = "PENDING BLINK"
        confidence = real_prob
    else:
        label = "SPOOF"
        confidence = fake_prob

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
        "blink_verified": blink_verified,
        "box": [int(start_x), int(start_y), int(end_x), int(end_y)],
        "model_trained": model_trained,
        "blink_state": blink_state,
        "frame_width": frame.shape[1],
        "frame_height": frame.shape[0],
    }
