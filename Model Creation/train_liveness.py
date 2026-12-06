"""
PyTorch training script for LivenessNet (ported from sakethbachu/Face-Liveness-Detection).

Usage:
    python train_liveness.py --dataset path/to/dataset --model "../Django Application/models/liveness_model.pt"

Dataset structure:
    dataset/
        fake/   (*.png, *.jpg, ...)
        real/   (*.png, *.jpg, ...)
"""

import argparse
import os
import sys

import cv2
import matplotlib
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DJANGO_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", "Django Application"))
if DJANGO_DIR not in sys.path:
    sys.path.insert(0, DJANGO_DIR)

from ml_app.liveness import FACE_ROI_SIZE, LivenessNet  # noqa: E402

INIT_LR = 1e-4
BATCH_SIZE = 8
EPOCHS = 50
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


class LivenessImageDataset(Dataset):
    """Loads 32x32 face ROI images from class subdirectories ('fake'=0, 'real'=1)."""

    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        bgr = cv2.imread(path)
        if bgr is None:
            raise ValueError(f"Unable to read image: {path}")
        bgr = cv2.resize(bgr, (FACE_ROI_SIZE, FACE_ROI_SIZE))

        if self.transform is not None:
            pil_img = Image.fromarray(bgr)
            tensor = self.transform(pil_img)
        else:
            arr = bgr.astype(np.float32) / 255.0
            tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1)))

        return tensor, torch.tensor(label, dtype=torch.long)


def collect_samples(dataset_dir):
    class_map = {"fake": 0, "real": 1}
    samples = []
    for class_name, label in class_map.items():
        class_dir = os.path.join(dataset_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        for root, _, files in os.walk(class_dir):
            for fname in sorted(files):
                if fname.lower().endswith(IMAGE_EXTS):
                    samples.append((os.path.join(root, fname), label))
    return samples


def train(dataset_dir, model_out, plot_out, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=INIT_LR):
    samples = collect_samples(dataset_dir)
    if len(samples) < 4:
        raise ValueError(f"Expected at least 4 images across fake/ and real/ in {dataset_dir}.")

    rng = np.random.default_rng(42)
    indices = rng.permutation(len(samples))
    split = max(1, int(0.75 * len(samples)))
    train_samples = [samples[i] for i in indices[:split]]
    val_samples = [samples[i] for i in indices[split:]] or train_samples

    train_tf = transforms.Compose([
        transforms.RandomRotation(20),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=0, translate=(0.2, 0.2), shear=15, scale=(0.85, 1.15)),
        transforms.ToTensor(),
    ])
    val_tf = transforms.ToTensor()

    train_loader = DataLoader(
        LivenessImageDataset(train_samples, transform=train_tf),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        LivenessImageDataset(val_samples, transform=val_tf),
        batch_size=batch_size,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LivenessNet(width=FACE_ROI_SIZE, height=FACE_ROI_SIZE, depth=3, classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=lr / max(1, epochs))

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)

        model.eval()
        val_loss_sum, val_correct, val_total = 0.0, 0, 0
        with torch.inference_mode():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                loss = criterion(logits, labels)
                val_loss_sum += loss.item() * images.size(0)
                val_correct += (logits.argmax(dim=1) == labels).sum().item()
                val_total += labels.size(0)

        val_loss = val_loss_sum / max(1, val_total)
        val_acc = val_correct / max(1, val_total)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        print(
            f"Epoch {epoch + 1}/{epochs} - "
            f"loss: {train_loss:.4f} acc: {train_acc:.4f} - "
            f"val_loss: {val_loss:.4f} val_acc: {val_acc:.4f}"
        )

    os.makedirs(os.path.dirname(os.path.abspath(model_out)), exist_ok=True)
    torch.save(
        {"model_state_dict": model.state_dict(), "classes": ["FAKE", "REAL"]},
        model_out,
    )
    print(f"[INFO] Saved PyTorch LivenessNet checkpoint to '{model_out}'")

    plt.style.use("ggplot")
    plt.figure()
    xs = np.arange(0, epochs)
    plt.plot(xs, history["train_loss"], label="train_loss")
    plt.plot(xs, history["val_loss"], label="val_loss")
    plt.plot(xs, history["train_acc"], label="train_acc")
    plt.plot(xs, history["val_acc"], label="val_acc")
    plt.title("LivenessNet Training Loss and Accuracy")
    plt.xlabel("Epoch #")
    plt.ylabel("Loss/Accuracy")
    plt.legend(loc="lower left")
    plt.savefig(plot_out)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset", required=True, help="Path to dataset with fake/ and real/ folders")
    parser.add_argument(
        "-m",
        "--model",
        default=os.path.join(DJANGO_DIR, "models", "liveness_model.pt"),
        help="Output path for trained PyTorch model",
    )
    parser.add_argument("-p", "--plot", default="liveness_plot.png", help="Output path for training plot")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    train(args.dataset, args.model, args.plot, epochs=args.epochs)
