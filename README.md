# FakeCheck

FakeCheck is a Django and PyTorch web application for **Deepfake Video Detection** and **Real-Time Face Liveness Detection**.

## Features

- **Deepfake Video Detection (`/index/`, `/predict/`, `/predict/report/`)**
  - Uses a **ResNeXt50 + LSTM** PyTorch model to classify uploaded or webcam-recorded videos as `REAL` or `FAKE`.
  - Extracts face crops (`face_recognition`), generates class activation heatmaps and animated GIFs, and renders detailed confidence reports.
- **Real-Time Face Liveness Detection (`/liveness/`, `/liveness/analyze-frame/`)**
  - Integrated from [sakethbachu/Face-Liveness-Detection](https://github.com/sakethbachu/Face-Liveness-Detection.git) using FakeCheck's **PyTorch + OpenCV + dlib** stack.
  - **`LivenessNet`**: PyTorch `32×32` CNN classifier (`Conv2d → ReLU → BatchNorm2d → MaxPool2d → Dropout`).
  - **Eye Aspect Ratio (EAR) Blink Verification**: 68-point facial landmark tracking via `dlib` and `face_recognition_models` (`EYE_AR_THRESH = 0.23`, `EYE_AR_CONSEC_FRAMES = 2`), resetting automatically when no face is present.
  - **Screen & Photo Anti-Spoofing**: Combines `LivenessNet` (when `models/liveness_model.pt` is present) with 2D FFT moiré/pixel-grid detection, specular glare checks, and YCrCb skin-chroma scoring.

## Tech Stack

- **Backend**: Django 6.x (`Django Application/`)
- **Deep Learning & Vision**: PyTorch, Torchvision, OpenCV, `dlib`, `face_recognition`, `face_recognition_models`, Pillow, NumPy, Matplotlib
- **Frontend**: HTML5, Bootstrap 5, JavaScript (MediaRecorder / WebRTC webcam capture & canvas overlays)

## Project Structure

```text
FakeCheck-main-v1.2/
├── Django Application/
│   ├── manage.py
│   ├── project_settings/        # Django settings and root URL routing
│   ├── ml_app/
│   │   ├── views.py             # Deepfake upload, inference, and report views
│   │   ├── liveness.py          # PyTorch LivenessNet, EAR blink & anti-spoof logic
│   │   ├── liveness_views.py    # Real-time webcam liveness page & frame API
│   │   ├── test_liveness.py     # Unit and endpoint tests for liveness detection
│   │   ├── urls.py              # App URL routes
│   │   └── templates/           # home.html, index.html, liveness.html, predict.html, etc.
│   ├── models/                  # Trained PyTorch checkpoints (.pt)
│   ├── static/                  # Static CSS, JS, and face-api.js models
│   └── templates/               # Shared base templates and report.html
└── Model Creation/
    ├── train_liveness.py        # PyTorch training script for LivenessNet
    ├── preprocessing.ipynb
    ├── Model_and_train_csv.ipynb
    └── Predict.ipynb
```

## Setup & Running Locally

1. **Activate the virtual environment** (from `Django Application/`):
   ```powershell
   cd "Django Application"
   .\.venv\Scripts\Activate.ps1
   ```

2. **Apply migrations and start the server**:
   ```powershell
   python manage.py migrate
   python manage.py runserver
   ```

3. **Open in browser**:
   - Home / Auth: `http://127.0.0.1:8000/`
   - Deepfake Detection: `http://127.0.0.1:8000/index/`
   - Face Liveness Detection: `http://127.0.0.1:8000/liveness/`

## Training `LivenessNet` (Optional Checkpoint)

To train `LivenessNet` on your own dataset of `fake/` and `real/` face images and generate `Django Application/models/liveness_model.pt`:

```powershell
python "Model Creation/train_liveness.py" --dataset path/to/dataset --model "Django Application/models/liveness_model.pt"
```

## Verification

Run Django system checks and liveness unit tests from `Django Application/`:

```powershell
python manage.py check
python manage.py test ml_app.test_liveness -v 2
```
