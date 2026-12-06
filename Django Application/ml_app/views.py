import os
import io
import glob
import time
import base64
import logging
from functools import lru_cache

import cv2
import numpy as np
import torch
from torch import nn
from torchvision import transforms, models
from torch.utils.data import Dataset
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from django.conf import settings
from django.shortcuts import render, redirect
from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.models import User

from .forms import VideoUploadForm


logger = logging.getLogger(__name__)

CLASS_LABELS = ("FAKE", "REAL")
IMAGE_SIZE = 112
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Keep this at 0.5 until it is calibrated on a held-out validation set.
# For a precision target, set it to the threshold selected using validation data.
FAKE_THRESHOLD = float(getattr(settings, "DEEPFAKE_FAKE_THRESHOLD", 0.5))

# IMPORTANT:
# The original inference pipeline fed OpenCV BGR frames to ToPILImage.
# Keep that behavior for compatibility with checkpoints trained the same way.
# Set to True only if the training pipeline also used RGB.
INPUT_IS_RGB = False

# Keep sequential sampling for compatibility with models trained on the first N frames.
# Change to True only after retraining/validating with the same uniform sampling strategy.
UNIFORM_FRAME_SAMPLING = False

ALLOWED_VIDEO_EXTENSIONS = {
    "mp4", "gif", "webm", "avi", "3gp", "wmv", "flv", "mkv"
}

IMAGE_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class Model(nn.Module):
    """
    Checkpoint-compatible ResNeXt50 + LSTM model.

    This deliberately retains the original layer names and dimensions so that
    existing state_dict checkpoints can be loaded. The original LSTM uses
    batch_first=False while receiving [batch, time, features]. Do not change
    that behavior for existing checkpoints without retraining.
    """

    def __init__(
        self,
        num_classes=2,
        latent_dim=2048,
        lstm_layers=1,
        hidden_dim=2048,
        bidirectional=False,
    ):
        super().__init__()

        backbone = models.resnext50_32x4d(weights=None)
        self.model = nn.Sequential(*list(backbone.children())[:-2])
        # self.lstm = nn.LSTM(
        #     latent_dim,
        #     hidden_dim,
        #     lstm_layers,
        #     bidirectional=bidirectional,
        # )
        self.lstm = nn.LSTM(
            latent_dim,
            hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=bidirectional,
            bias=False
        )
        self.relu = nn.LeakyReLU()
        self.dp = nn.Dropout(0.4)
        self.linear1 = nn.Linear(2048, num_classes)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        batch_size, seq_length, channels, height, width = x.shape
        x = x.reshape(batch_size * seq_length, channels, height, width)

        fmap = self.model(x)
        pooled = self.avgpool(fmap)
        pooled = pooled.reshape(batch_size, seq_length, 2048)

        lstm_out, _ = self.lstm(pooled, None)
        logits = self.dp(self.linear1(torch.mean(lstm_out, dim=1)))

        return fmap, logits


def _checkpoint_sequence_length(filename):
    """Read sequence length from the original model_<score>_..._<length>.pt name."""
    parts = os.path.basename(filename).split("_")
    try:
        return int(parts[3])
    except (IndexError, ValueError):
        return None


def get_model_path(sequence_length):
    model_dir = os.path.join(settings.PROJECT_DIR, "models")
    candidates = glob.glob(os.path.join(model_dir, "*.pt"))

    matching = [
        path for path in candidates
        if _checkpoint_sequence_length(path) == int(sequence_length)
    ]

    if not matching:
        raise FileNotFoundError(
            f"No checkpoint found for sequence length {sequence_length} "
            f"in {model_dir}"
        )

    # Preserve the original filename-based selection convention.
    # This score is only trustworthy if the filename was generated from
    # an actual validation metric.
    def filename_score(path):
        parts = os.path.basename(path).split("_")
        try:
            return float(parts[1])
        except (IndexError, ValueError):
            return float("-inf")

    return max(matching, key=filename_score)


@lru_cache(maxsize=4)
def load_model_cached(model_path, modified_time):
    """Load each checkpoint once per worker process."""
    model = Model(num_classes=2).to(DEVICE)
    state = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def get_model(sequence_length):
    path = get_model_path(sequence_length)
    model = load_model_cached(path, os.path.getmtime(path))
    return model, path


class VideoFrameDataset(Dataset):
    """Extract exactly N frames without loading the entire video into RAM."""

    def __init__(self, video_path, sequence_length, transform=IMAGE_TRANSFORM):
        self.video_path = video_path
        self.sequence_length = int(sequence_length)
        self.transform = transform

    def __len__(self):
        return 1

    def __getitem__(self, index):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {self.video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            raise ValueError("Video contains no readable frames.")

        if UNIFORM_FRAME_SAMPLING:
            frame_indices = np.linspace(
                0, total_frames - 1,
                num=min(self.sequence_length, total_frames),
                dtype=np.int64,
            )
        else:
            frame_indices = np.arange(
                min(self.sequence_length, total_frames),
                dtype=np.int64,
            )

        frames = []
        for frame_index in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = cap.read()
            if not ok:
                continue

            if INPUT_IS_RGB:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            frames.append(self.transform(frame))

        cap.release()

        if not frames:
            raise ValueError("Could not extract any frames from the video.")

        # The original model expects a fixed temporal length.
        # Repeat the final frame if the uploaded video is shorter.
        while len(frames) < self.sequence_length:
            frames.append(frames[-1].clone())

        return torch.stack(frames[:self.sequence_length]).unsqueeze(0)


def predict(model, video_tensor, fake_threshold=FAKE_THRESHOLD):
    """
    Returns class index, predicted-class probability, and FAKE probability.
    Threshold is applied to P(FAKE), not to the maximum softmax probability.
    """
    model.eval()
    with torch.inference_mode():
        _, logits = model(video_tensor.to(DEVICE, non_blocking=True))
        probabilities = torch.softmax(logits, dim=1)[0]

        fake_probability = float(probabilities[0].item())
        prediction = 0 if fake_probability >= fake_threshold else 1
        confidence = float(probabilities[prediction].item())

    return {
        "class_index": prediction,
        "label": CLASS_LABELS[prediction],
        "confidence": confidence,
        "fake_probability": fake_probability,
        "real_probability": float(probabilities[1].item()),
    }


def _safe_face_crop(rgb_frame, padding=40):
    """Return the largest detected face crop, or None if no face is found."""
    try:
        import face_recognition
        locations = face_recognition.face_locations(rgb_frame)
    except Exception:
        logger.exception("Face detection failed.")
        return None

    if not locations:
        return None

    height, width = rgb_frame.shape[:2]
    top, right, bottom, left = max(
        locations,
        key=lambda box: (box[2] - box[0]) * (box[1] - box[3]),
    )

    top = max(0, top - padding)
    left = max(0, left - padding)
    bottom = min(height, bottom + padding)
    right = min(width, right + padding)

    if bottom <= top or right <= left:
        return None

    return rgb_frame[top:bottom, left:right]


def save_preview_images(video_path, video_stem, sequence_length):
    """
    Saves sampled source frames and face crops for the existing templates.
    Note: face crops are previews only; the current checkpoint still predicts
    from full frames, as in the original implementation.
    """
    output_dir = os.path.join(settings.PROJECT_DIR, "uploaded_images")
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Unable to open uploaded video.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise ValueError("Uploaded video has no readable frames.")

    if UNIFORM_FRAME_SAMPLING:
        indices = np.linspace(
            0, total_frames - 1,
            num=min(sequence_length, total_frames),
            dtype=np.int64,
        )
    else:
        indices = np.arange(min(sequence_length, total_frames), dtype=np.int64)

    preview_names = []
    face_names = []

    for number, frame_index in enumerate(indices, start=1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, bgr_frame = cap.read()
        if not ok:
            continue

        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

        preview_name = f"{video_stem}_preprocessed_{number}.png"
        Image.fromarray(rgb_frame).save(os.path.join(output_dir, preview_name))
        preview_names.append(preview_name)

        face_crop = _safe_face_crop(rgb_frame)
        if face_crop is not None:
            face_name = f"{video_stem}_cropped_faces_{number}.png"
            Image.fromarray(face_crop).save(os.path.join(output_dir, face_name))
            face_names.append(face_name)

    cap.release()
    return preview_names, face_names


def make_gradcam_like_heatmap(model, video_tensor, frame_number, video_stem):
    """
    Produces the original classifier-weight feature-map visualization.
    This is a class activation visualization, not a validated forensic
    explanation and should not be treated as proof of manipulation.
    """
    output_dir = os.path.join(settings.PROJECT_DIR, "uploaded_images")
    os.makedirs(output_dir, exist_ok=True)

    model.eval()
    with torch.inference_mode():
        fmap, logits = model(video_tensor.to(DEVICE))
        predicted_class = int(logits.argmax(dim=1).item())

        # fmap is [batch * time, channels, height, width].
        if frame_number >= fmap.shape[0]:
            return None

        feature_map = fmap[frame_number]
        weights = model.linear1.weight[predicted_class]

        activation = torch.einsum("c,chw->hw", weights, feature_map)
        activation = torch.relu(activation)
        activation = activation.cpu().numpy()

    max_value = float(activation.max()) if activation.size else 0.0
    if max_value <= 1e-8:
        return None

    activation = activation - activation.min()
    activation = activation / max(float(activation.max()), 1e-8)
    heatmap = cv2.applyColorMap(
        np.uint8(activation * 255),
        cv2.COLORMAP_JET,
    )
    heatmap = cv2.resize(heatmap, (IMAGE_SIZE, IMAGE_SIZE))

    # Use the corresponding normalized input frame for the overlay.
    frame = video_tensor[0, frame_number].detach().cpu()
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    image = (frame * std + mean).clamp(0, 1).detach().cpu().numpy()
    image = np.transpose(image, (1, 2, 0))
    image = np.uint8(image * 255)

    if not INPUT_IS_RGB:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    overlay = cv2.addWeighted(
        heatmap, 0.45,
        cv2.cvtColor(image, cv2.COLOR_RGB2BGR), 0.55,
        0,
    )

    heatmap_name = f"{video_stem}_heatmap_{frame_number + 1}.png"
    heatmap_path = os.path.join(output_dir, heatmap_name)
    cv2.imwrite(heatmap_path, overlay)
    return heatmap_path


def create_heatmap_gif(image_paths, gif_path):
    images = []
    for path in image_paths:
        if path and os.path.exists(path):
            with Image.open(path) as image:
                images.append(image.convert("P"))

    if not images:
        return None

    images[0].save(
        gif_path,
        save_all=True,
        append_images=images[1:],
        optimize=False,
        duration=400,
        loop=0,
    )
    return gif_path


def generate_visualizations(confidence, output):
    """Generate confidence bar and class-probability pie chart as base64 PNGs."""
    import matplotlib.pyplot as plt

    graph_buffer = io.BytesIO()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Predicted class"], [confidence * 100])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Probability (%)")
    ax.set_title("Predicted-class probability")
    fig.tight_layout()
    fig.savefig(graph_buffer, format="png")
    plt.close(fig)
    graph_image = base64.b64encode(graph_buffer.getvalue()).decode("utf-8")

    pie_buffer = io.BytesIO()
    fake_probability = confidence if output == "FAKE" else 1 - confidence
    real_probability = 1 - fake_probability
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.pie(
        [fake_probability, real_probability],
        labels=["FAKE", "REAL"],
        autopct="%1.1f%%",
        startangle=90,
    )
    ax.axis("equal")
    ax.set_title("Class probability breakdown")
    fig.tight_layout()
    fig.savefig(pie_buffer, format="png")
    plt.close(fig)
    pie_image = base64.b64encode(pie_buffer.getvalue()).decode("utf-8")

    return graph_image, pie_image


def allowed_video_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_VIDEO_EXTENSIONS
    )


def index(request):
    if request.method == "GET":
        request.session.pop("preprocessed_images", None)
        request.session.pop("faces_cropped_images", None)
        return render(request, "index.html", {"form": VideoUploadForm()})

    form = VideoUploadForm(request.POST, request.FILES)
    if not form.is_valid():
        return render(request, "index.html", {"form": form})

    video_file = form.cleaned_data["upload_video_file"]
    sequence_length = int(form.cleaned_data["sequence_length"])

    if not allowed_video_file(video_file.name):
        form.add_error("upload_video_file", "Only supported video files are allowed.")
        return render(request, "index.html", {"form": form})

    if sequence_length <= 0:
        form.add_error("sequence_length", "Sequence length must be positive.")
        return render(request, "index.html", {"form": form})

    max_upload_size = int(getattr(settings, "MAX_UPLOAD_SIZE", 100 * 1024 * 1024))
    if video_file.size > max_upload_size:
        form.add_error("upload_video_file", "Maximum upload size exceeded.")
        return render(request, "index.html", {"form": form})

    try:
        get_model_path(sequence_length)
    except FileNotFoundError as exc:
        form.add_error("sequence_length", str(exc))
        return render(request, "index.html", {"form": form})

    upload_dir = (
        os.path.join(settings.PROJECT_DIR, "uploaded_videos")
        if settings.DEBUG
        else os.path.join(
            settings.PROJECT_DIR, "uploaded_videos", "app", "uploaded_videos"
        )
    )
    os.makedirs(upload_dir, exist_ok=True)

    extension = video_file.name.rsplit(".", 1)[1].lower()
    filename = f"uploaded_file_{int(time.time() * 1000)}.{extension}"
    video_path = os.path.join(upload_dir, filename)

    with open(video_path, "wb") as destination:
        for chunk in video_file.chunks():
            destination.write(chunk)

    request.session["file_name"] = video_path
    request.session["sequence_length"] = sequence_length
    return redirect("ml_app:predict")


def report_page(request):
    required = ("output", "confidence", "file_name")
    if not all(key in request.session for key in required):
        messages.warning(request, "Session expired. Please analyze a video again.")
        return redirect("ml_app:home")

    output = request.session["output"]
    confidence = float(request.session["confidence"])
    graph_image, pie_chart_image = generate_visualizations(confidence, output)

    video_stem = os.path.splitext(os.path.basename(request.session["file_name"]))[0]

    context = {
        "selected_frame": f"{video_stem}_preprocessed_1.png",
        "heatmap_image": request.session.get("heatmap_image"),
        "heatmap_gif": request.session.get("heatmap_gif"),
        "output": output,
        "confidence": confidence * 100,
        "fake_probability": request.session.get("fake_probability", 0) * 100,
        "real_probability": request.session.get("real_probability", 0) * 100,
        "accuracy_score": request.session.get("accuracy_score"),
        "confi_of_pred": confidence,
        "num_frames": request.session.get("num_frames"),
        "video_splitting_time": request.session.get("video_splitting_time"),
        "face_cropping_time": request.session.get("face_cropping_time"),
        "prediction_time": request.session.get("prediction_time"),
        "graph_image": graph_image,
        "pie_chart_image": pie_chart_image,
    }
    return render(request, "report.html", context)


def predict_page(request):
    if request.method != "GET":
        return redirect("ml_app:index")

    video_path = request.session.get("file_name")
    sequence_length = request.session.get("sequence_length")

    if not video_path or not os.path.isfile(video_path) or not sequence_length:
        messages.warning(request, "Please upload a video before prediction.")
        return redirect("ml_app:home")

    started = time.perf_counter()

    try:
        video_stem = os.path.splitext(os.path.basename(video_path))[0]

        split_started = time.perf_counter()
        dataset = VideoFrameDataset(video_path, sequence_length)
        video_tensor = dataset[0]
        video_splitting_time = round(time.perf_counter() - split_started, 3)

        model, model_path = get_model(sequence_length)

        face_started = time.perf_counter()
        preview_images, face_images = save_preview_images(
            video_path, video_stem, sequence_length
        )
        face_cropping_time = round(time.perf_counter() - face_started, 3)

        result = predict(model, video_tensor)

        # Generate only a few representative heatmaps to avoid unnecessary
        # CPU/GPU work and disk writes for every frame.
        frame_count = int(video_tensor.shape[1])
        candidate_indices = sorted(set([
            0,
            frame_count // 2,
            frame_count - 1,
        ]))

        heatmap_paths = []
        for frame_index in candidate_indices:
            path = make_gradcam_like_heatmap(
                model, video_tensor, frame_index, video_stem
            )
            if path:
                heatmap_paths.append(path)

        output_dir = os.path.join(settings.PROJECT_DIR, "uploaded_images")
        gif_path = os.path.join(
            output_dir, f"{video_stem}_heatmap_animation.gif"
        )
        saved_gif = create_heatmap_gif(heatmap_paths, gif_path)

        request.session["output"] = result["label"]
        request.session["confidence"] = result["confidence"]
        request.session["confi_of_pred"] = result["confidence"]
        request.session["fake_probability"] = result["fake_probability"]
        request.session["real_probability"] = result["real_probability"]
        request.session["confidence_percent"] = result["confidence"] * 100
        request.session["accuracy_score"] = None
        request.session["num_frames"] = frame_count
        request.session["video_splitting_time"] = video_splitting_time
        request.session["face_cropping_time"] = face_cropping_time
        request.session["prediction_time"] = round(
            time.perf_counter() - started, 3
        )
        request.session["heatmap_image"] = (
            os.path.basename(heatmap_paths[0]) if heatmap_paths else None
        )
        request.session["heatmap_gif"] = (
            os.path.basename(saved_gif) if saved_gif else None
        )

        # Preserve the existing template context keys.
        context = {
            "preprocessed_images": preview_images,
            "faces_cropped_images": face_images,
            "heatmap_images": [os.path.basename(p) for p in heatmap_paths],
            "original_video": os.path.basename(video_path),
            "models_location": os.path.join(settings.PROJECT_DIR, "models"),
            "output": result["label"],
            "confidence": result["confidence"] * 100,
            "confidence_percent": result["confidence"] * 100,
            "fake_probability": result["fake_probability"] * 100,
            "real_probability": result["real_probability"] * 100,
        }
        return render(request, "predict.html", context)

    except Exception as exc:
        logger.exception("Deepfake prediction failed: %s", exc)
        messages.error(
            request,
            "Prediction failed. Check the server logs for the detailed error.",
        )
        return render(request, "cuda_full.html")


def about(request):
    return render(request, "about.html")


def handler404(request, exception):
    return render(request, "404.html", status=404)


def cuda_full(request):
    return render(request, "cuda_full.html")


def homepage(request):
    active_tab = "login"

    if request.method == "POST":
        form_type = request.POST.get("form_type", "login")

        if form_type == "signup":
            active_tab = "signup"
            username = request.POST.get("username", "").strip()
            email = request.POST.get("email", "").strip()
            password = request.POST.get("password", "")
            confirm_password = (
                request.POST.get("confirm_password")
                or request.POST.get("confirm-password", "")
            )

            if not username or not password:
                messages.error(request, "Username and password are required.")
            elif len(username) < 3:
                messages.error(request, "Username must be at least 3 characters.")
            elif password != confirm_password:
                messages.error(request, "Passwords do not match.")
            elif len(password) < 6:
                messages.error(request, "Password must be at least 6 characters.")
            elif User.objects.filter(username=username).exists():
                messages.error(request, "Username already exists.")
            elif email and User.objects.filter(email=email).exists():
                messages.error(request, "Email is already registered.")
            else:
                user = User.objects.create_user(
                    username=username,
                    email=email,
                    password=password,
                )
                login(request, user)
                messages.success(request, f"Account created! Welcome, {username}.")
                return redirect("ml_app:index")

        else:
            username = request.POST.get("username", "").strip()
            password = request.POST.get("password", "")

            if not username or not password:
                messages.error(request, "Please enter both username and password.")
            else:
                user = authenticate(
                    request,
                    username=username,
                    password=password,
                )
                if user is not None and user.is_active:
                    login(request, user)
                    return redirect("ml_app:index")
                messages.error(request, "Invalid username or password.")

    return render(request, "home.html", {"active_tab": active_tab})


def logout_view(request):
    logout(request)
    messages.info(request, "You have been logged out successfully.")
    return redirect("ml_app:home")
