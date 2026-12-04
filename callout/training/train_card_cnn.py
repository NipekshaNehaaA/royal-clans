"""Train a lightweight PyTorch CardCNN with split-by-match evaluation and export gate."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Optional

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MIN_EXPORT_ACCURACY = 0.97


class CardCNN(nn.Module):
    """Compact 3-layer CNN for 64x64 RGB card slot classification."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


@dataclass(slots=True)
class TrainReport:
    """Training summary with held-out accuracy and confusion matrix."""

    classes: list[str]
    val_accuracy: float
    confusion_matrix: list[list[int]]
    pt_path: Path
    classes_path: Path
    cm_png_path: Path


def _read_folder_images(
    root_dir: Path,
    class_to_idx: dict[str, int],
) -> tuple[list[np.ndarray], list[int]]:
    images: list[np.ndarray] = []
    labels: list[int] = []
    for cls_name, class_idx in class_to_idx.items():
        cls_dir = root_dir / cls_name
        if not cls_dir.is_dir():
            continue
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA)
            chw = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
            images.append(chw)
            labels.append(class_idx)
    return images, labels


def load_dataset_dir(data_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load <data_dir>/<class_name>/*.(png|jpg) into (N, 3, 64, 64) float32 arrays."""
    classes = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    if not classes:
        raise ValueError(f"No class subdirectories found in {data_dir}")
    class_to_idx = {c: i for i, c in enumerate(classes)}
    images, labels = _read_folder_images(data_dir, class_to_idx)
    if not images:
        raise ValueError(f"No valid images found in {data_dir}")
    return np.stack(images), np.array(labels, dtype=np.int64), classes


def load_split_by_match(
    data_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Use the last match_XX folder as held-out test set and earlier matches for train."""
    match_dirs = sorted(
        [d for d in data_dir.iterdir() if d.is_dir() and re.match(r"^match_\d+$", d.name)],
        key=lambda p: p.name,
    )
    if len(match_dirs) < 2:
        raise ValueError(
            f"Need at least 2 match_XX folders in {data_dir} to split by match (found {len(match_dirs)})"
        )

    class_set: set[str] = set()
    for mdir in match_dirs:
        for sub in mdir.iterdir():
            if sub.is_dir():
                class_set.add(sub.name)
    classes = sorted(class_set)
    if not classes:
        raise ValueError(f"No class subdirectories found in {match_dirs}")
    class_to_idx = {c: i for i, c in enumerate(classes)}

    train_imgs: list[np.ndarray] = []
    train_lbls: list[int] = []
    for mdir in match_dirs[:-1]:
        imgs, lbls = _read_folder_images(mdir, class_to_idx)
        train_imgs.extend(imgs)
        train_lbls.extend(lbls)

    test_imgs, test_lbls = _read_folder_images(match_dirs[-1], class_to_idx)
    if not train_imgs or not test_imgs:
        raise ValueError("Both train matches and held-out last match must contain images.")

    return (
        np.stack(train_imgs),
        np.array(train_lbls, dtype=np.int64),
        np.stack(test_imgs),
        np.array(test_lbls, dtype=np.int64),
        classes,
    )


def save_confusion_matrix_png(
    cm: list[list[int]],
    classes: list[str],
    out_path: Path,
) -> Path:
    """Render a confusion matrix table as a PNG image using OpenCV."""
    n = len(classes)
    cell = 54
    margin_l = 130
    margin_t = 50
    w = margin_l + n * cell + 20
    h = margin_t + n * cell + 20
    canvas = np.full((h, w, 3), 24, dtype=np.uint8)

    max_val = max((v for row in cm for v in row), default=1) or 1
    for i, cls_name in enumerate(classes):
        cv2.putText(
            canvas,
            cls_name[:11],
            (8, margin_t + i * cell + 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (220, 220, 220),
            1,
        )
        cv2.putText(
            canvas,
            cls_name[:5],
            (margin_l + i * cell + 4, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (220, 220, 220),
            1,
        )
        for j in range(n):
            val = cm[i][j]
            intensity = int(40 + 180 * (val / max_val))
            color = (40, intensity, 40) if i == j else (40, 40, intensity if val > 0 else 45)
            x0 = margin_l + j * cell
            y0 = margin_t + i * cell
            cv2.rectangle(canvas, (x0, y0), (x0 + cell - 2, y0 + cell - 2), color, -1)
            cv2.putText(
                canvas,
                str(val),
                (x0 + 14, y0 + 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path


def _augment_batch(x: torch.Tensor) -> torch.Tensor:
    """Apply lightweight brightness/contrast jitter for training robustness."""
    b = x.shape[0]
    scale = 0.85 + 0.30 * torch.rand(b, 1, 1, 1, device=x.device)
    shift = -0.08 + 0.16 * torch.rand(b, 1, 1, 1, device=x.device)
    return torch.clamp(x * scale + shift, 0.0, 1.0)


def train_card_cnn(
    x: np.ndarray,
    y: np.ndarray,
    classes: list[str],
    out_dir: Path = DEFAULT_MODELS_DIR,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1e-3,
    val_split: float = 0.2,
    seed: int = 42,
    x_test: Optional[np.ndarray] = None,
    y_test: Optional[np.ndarray] = None,
) -> TrainReport:
    """Train CardCNN, evaluate confusion matrix, save PNG, and save weights + class list."""
    if x_test is not None and y_test is not None:
        x_train = torch.from_numpy(x)
        y_train = torch.from_numpy(y)
        x_val = torch.from_numpy(x_test)
        y_val = torch.from_numpy(y_test)
    else:
        rng = np.random.default_rng(seed)
        indices = np.arange(len(x))
        rng.shuffle(indices)
        val_count = max(1, int(round(len(x) * val_split)))
        val_idx = indices[:val_count]
        train_idx = indices[val_count:] if len(indices) > val_count else indices
        x_train = torch.from_numpy(x[train_idx])
        y_train = torch.from_numpy(y[train_idx])
        x_val = torch.from_numpy(x[val_idx])
        y_val = torch.from_numpy(y[val_idx])

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)

    torch.manual_seed(seed)
    model = CardCNN(num_classes=len(classes))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(_augment_batch(bx))
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        val_logits = model(x_val)
        preds = torch.argmax(val_logits, dim=1).numpy()

    y_true = y_val.numpy()
    num_c = len(classes)
    cm = [[0 for _ in range(num_c)] for _ in range(num_c)]
    for t_val, p_val in zip(y_true, preds):
        cm[int(t_val)][int(p_val)] += 1
    acc = float(np.mean(preds == y_true))

    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / "card_cnn.pt"
    classes_path = out_dir / "card_classes.json"
    cm_png_path = out_dir / "confusion_matrix.png"
    torch.save(model.state_dict(), pt_path)
    classes_path.write_text(json.dumps(classes, indent=2), encoding="utf-8")
    save_confusion_matrix_png(cm, classes, cm_png_path)

    return TrainReport(
        classes=classes,
        val_accuracy=acc,
        confusion_matrix=cm,
        pt_path=pt_path,
        classes_path=classes_path,
        cm_png_path=cm_png_path,
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train CardCNN on labeled slot crops.")
    parser.add_argument("--data", type=Path, required=True, help="Dataset directory")
    parser.add_argument("--out", type=Path, default=DEFAULT_MODELS_DIR, help="Output models directory")
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs")
    parser.add_argument("--force", action="store_true", help="Export ONNX even if accuracy < 0.97")
    args = parser.parse_args(argv)

    has_matches = any(
        d.is_dir() and re.match(r"^match_\d+$", d.name) for d in args.data.iterdir()
    )
    if has_matches:
        x_tr, y_tr, x_te, y_te, classes = load_split_by_match(args.data)
        report = train_card_cnn(x_tr, y_tr, classes, out_dir=args.out, epochs=args.epochs, x_test=x_te, y_test=y_te)
    else:
        x, y, classes = load_dataset_dir(args.data)
        report = train_card_cnn(x, y, classes, out_dir=args.out, epochs=args.epochs)

    print(f"Held-out accuracy: {report.val_accuracy * 100:.2f}%")
    print(f"Confusion matrix PNG: {report.cm_png_path}")
    for row in report.confusion_matrix:
        print(" ", row)

    if report.val_accuracy < MIN_EXPORT_ACCURACY and not args.force:
        print(
            f"Refusing to export ONNX: accuracy {report.val_accuracy:.4f} < {MIN_EXPORT_ACCURACY:.2f} "
            "(pass --force to override)."
        )
        return 2

    from callout.training.export_onnx import export_model_to_onnx

    onnx_out = export_model_to_onnx(
        pt_path=report.pt_path,
        classes_path=report.classes_path,
        onnx_path=args.out / "card_cnn.onnx",
    )
    print(f"Exported ONNX model to {onnx_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
