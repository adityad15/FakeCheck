# FakeCheck

<p align="center">
  <strong>AI-powered deepfake video detection and real-time face liveness verification.</strong>
</p>

<p align="center">
  <a href="https://github.com/adityad15/FakeCheck"><img src="https://img.shields.io/badge/GitHub-FakeCheck-181717?style=for-the-badge&logo=github" alt="GitHub repository"></a>
  <img src="https://img.shields.io/badge/Django-092E20?style=for-the-badge&logo=django&logoColor=white" alt="Django">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV">
</p>

<p align="center">
  <a href="#quick-start"><strong>Quick Start</strong></a> |
  <a href="#try-it">Try It</a> |
  <a href="#how-it-works">How It Works</a> |
  <a href="#project-structure">Project Structure</a> |
  <a href="#troubleshooting">Troubleshooting</a>
</p>

---

## Overview

FakeCheck combines two verification workflows in a Django web application:

| Feature | What it does | Main route |
|---|---|---|
| **Deepfake detection** | Analyzes uploaded or recorded video frames and predicts `REAL` or `FAKE` | [`/index/`](http://127.0.0.1:8000/index/) |
| **Liveness detection** | Checks webcam frames for face presence, blinks, glare, skin characteristics, and texture patterns | [`/liveness/`](http://127.0.0.1:8000/liveness/) |
| **Detection report** | Presents confidence, frame visualization, heatmaps, and a detailed result | [`/predict/report/`](http://127.0.0.1:8000/predict/report/) |

> [!IMPORTANT]
> Predictions are an assistive signal, not definitive proof of authenticity. Deepfake models can produce false positives and false negatives.

## At a glance

<details open>
<summary><strong>Deepfake detection pipeline</strong></summary>

```mermaid
flowchart LR
    A[Upload or record video] --> B[Extract video frames]
    B --> C[Detect and crop faces]
    C --> D[Resize and normalize]
    D --> E[ResNeXt50 feature extractor]
    E --> F[LSTM sequence analysis]
    F --> G[REAL or FAKE with confidence]
    G --> H[Report and visualizations]
```

</details>

<details>
<summary><strong>Liveness detection pipeline</strong></summary>

```mermaid
flowchart LR
    A[Webcam frames] --> B[Detect face landmarks]
    B --> C[Blink and EAR analysis]
    B --> D[LivenessNet classifier]
    B --> E[Glare, skin, and FFT checks]
    C --> F[Combined liveness decision]
    D --> F
    E --> F
```

</details>

## Quick Start

### Prerequisites

- Python 3.10 or newer
- A C/C++ build environment for `dlib` if it is not available as a wheel
- Webcam access for liveness testing
- CUDA GPU with a compatible PyTorch build for optional GPU acceleration

### 1. Clone the repository

```powershell
git clone https://github.com/adityad15/FakeCheck.git
cd FakeCheck
```

### 2. Create and activate a virtual environment

<details open>
<summary><strong>Windows PowerShell</strong></summary>

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

</details>

<details>
<summary><strong>Windows Command Prompt</strong></summary>

```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
```

</details>

### 3. Install Python dependencies

No dependency manifest is currently included, so install the packages used by the application:

```powershell
python -m pip install django torch torchvision opencv-python numpy pillow matplotlib dlib face-recognition face-recognition-models
```

If Django reports a migration or template compatibility issue, confirm the environment is using the virtual environment and retry the package installation inside it.

### 4. Prepare the Django application

```powershell
cd "Django Application"
python manage.py migrate
python manage.py check
python manage.py runserver
```

Open <http://127.0.0.1:8000/>.

<details>
<summary><strong>Need another host or port?</strong></summary>

```powershell
python manage.py runserver 0.0.0.0:8080
```

Then open `http://127.0.0.1:8080/` on the same computer. Development settings allow all hosts, but production deployment should use an explicit `ALLOWED_HOSTS` configuration.

</details>

## Try It

<details open>
<summary><strong>Detect a deepfake video</strong></summary>

1. Open <http://127.0.0.1:8000/index/>.
2. Choose an MP4, AVI, MOV, MKV, or other supported video file.
3. Start the prediction.
4. Review the confidence score and visualizations.
5. Open the detailed report for frame-level results.

Use clear, representative footage for better results. Short clips, poor lighting, heavy compression, and unusual crops may reduce reliability.

</details>

<details>
<summary><strong>Check face liveness</strong></summary>

1. Open <http://127.0.0.1:8000/liveness/>.
2. Allow browser camera access.
3. Keep one face clearly visible and well-lit.
4. Blink naturally so eye aspect ratio (EAR) verification can run.
5. Review the combined liveness result.

</details>

<details>
<summary><strong>Example API route</strong></summary>

The liveness page sends frame data to:

```text
POST /liveness/analyze-frame/
```

It is used by the browser and is not intended to replace a formal production authentication API.

</details>

## How It Works

### Deepfake detection

- Extracts frames from the uploaded or webcam-recorded video
- Detects and crops faces with `face_recognition`
- Resizes crops to `112 × 112`
- Uses a ResNeXt50 backbone to extract visual features
- Uses an LSTM to analyze temporal relationships between frames
- Predicts `REAL` or `FAKE` and generates visual explanations

### Liveness detection

The liveness layer combines several signals:

- 68-point facial landmarks through `dlib`
- Eye Aspect Ratio (EAR) blink verification
- A 32 × 32 PyTorch `LivenessNet` CNN
- 2D FFT checks for moiré or repeated pixel patterns
- Specular glare and YCrCb skin-chroma checks

<details>
<summary><strong>LivenessNet architecture</strong></summary>

```text
32 x 32 x 3 input
  -> Convolution + ReLU + BatchNorm
  -> MaxPool
  -> Convolution + ReLU + BatchNorm
  -> MaxPool
  -> Convolution + ReLU + BatchNorm
  -> Pool / Flatten
  -> Dropout
  -> 2-class output
```

The output is a binary decision: `REAL` or `FAKE`.

</details>

## Model Checkpoints

Place PyTorch checkpoints in `Django Application/models/`:

```text
Django Application/
└── models/
    ├── model_*.pt                         # Deepfake video checkpoints
    └── liveness_model.pt                  # Optional LivenessNet checkpoint
```

Some deepfake checkpoints may be large or omitted when cloning. If the application cannot load a checkpoint, confirm that the expected model file exists and update the model path used by `ml_app/views.py`.

## Train LivenessNet

The dataset should use this structure:

```text
dataset/
├── fake/
│   ├── image-001.jpg
│   └── ...
└── real/
    ├── image-001.jpg
    └── ...
```

Run training from the repository root:

```powershell
python "Model Creation/train_liveness.py" `
  --dataset "path/to/dataset" `
  --model "Django Application/models/liveness_model.pt" `
  --plot "liveness_plot.png" `
  --epochs 50
```

<details>
<summary><strong>What the training script produces</strong></summary>

- `liveness_model.pt` — trained checkpoint
- `liveness_plot.png` — training and validation loss/accuracy plot
- Automatic CPU or CUDA device selection
- 75/25 train/validation split by default

</details>

## Project Structure

```text
FakeCheck/
├── Django Application/
│   ├── manage.py
│   ├── project_settings/        # Django settings and root routing
│   ├── ml_app/
│   │   ├── views.py             # Video prediction and report logic
│   │   ├── liveness.py          # LivenessNet and anti-spoof logic
│   │   ├── liveness_views.py    # Webcam page and frame endpoint
│   │   ├── test_liveness.py     # Liveness unit and endpoint tests
│   │   ├── urls.py              # Application routes
│   │   └── templates/           # Detection and liveness templates
│   ├── models/                  # Trained PyTorch checkpoints
│   ├── static/                  # CSS, JavaScript, and browser models
│   └── templates/               # Shared templates
├── Model Creation/
│   ├── train_liveness.py
│   ├── preprocessing.ipynb
│   ├── Model_and_train_csv.ipynb
│   ├── Predict.ipynb
│   └── Helpers/
├── README.md
└── .gitignore
```

## Verification

Run Django checks and liveness tests from `Django Application/`:

```powershell
python manage.py check
python manage.py test ml_app.test_liveness -v 2
```

Before pushing changes, also review the staged file list:

```powershell
git status
git diff --stat
```

## Troubleshooting

<details>
<summary><strong><code>dlib</code>, <code>face-recognition</code>, or OpenCV cannot be installed</strong></summary>

- Use a 64-bit Python installation supported by the packages.
- Upgrade pip and setuptools:

  ```powershell
  python -m pip install --upgrade pip setuptools wheel
  ```

- If a dlib wheel is unavailable, install the Visual C++ build tools and CMake before retrying.
- Confirm that `pip` belongs to the active virtual environment:

  ```powershell
  python -m pip --version
  ```

</details>

<details>
<summary><strong>The browser cannot access the webcam</strong></summary>

- Use `localhost` or HTTPS; browsers restrict camera access on insecure network origins.
- Allow camera permission in the browser address-bar controls.
- Close applications that already use the webcam.
- Test the webcam in another application before testing FakeCheck.

</details>

<details>
<summary><strong>CUDA out-of-memory errors occur</strong></summary>

- Close GPU-intensive applications.
- Process shorter videos or fewer frames.
- Use CPU mode if a compatible CUDA environment is unavailable.
- Restart Django after a CUDA process becomes unavailable.

</details>

<details>
<summary><strong>The server starts but static files or model files are missing</strong></summary>

- Start Django from `Django Application/`, where `manage.py` is located.
- Run `python manage.py check`.
- Confirm model files exist under `Django Application/models/`.
- For uploaded and generated assets, keep `DEBUG = True` only for local development.

</details>

## Security and Production

Before deploying publicly:

- Replace the Django `SECRET_KEY` in `project_settings/settings.py`
- Set `DEBUG = False`
- Configure explicit `ALLOWED_HOSTS`
- Serve HTTPS
- Restrict upload sizes and accepted file types
- Configure persistent media storage
- Use Gunicorn and a production static-file server
- Add authentication and rate limiting when applicable

## Contributing

Contributions are welcome. A typical workflow is:

```powershell
git checkout -b feature/my-change
# Make and test your changes
git add .
git commit -m "Describe the change"
git push origin feature/my-change
```

Then open a pull request on GitHub.

## License

Add a license file or update this section with the license terms before redistributing the project.
