"""Hand-slot card classification using ONNX CNN with template-matching fallback."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


logger = logging.getLogger("callout.vision.hand")

DEFAULT_ONNX_PATH = Path(__file__).resolve().parent.parent / "models" / "card_cnn.onnx"
DEFAULT_CLASSES_PATH = Path(__file__).resolve().parent.parent / "models" / "card_classes.json"
INPUT_SIZE = (64, 64)


@dataclass(slots=True)
class SlotPrediction:
    """Classification result for a single card slot."""

    label: Optional[str]
    confidence: float
    used_fallback: bool = False
    uncertain: bool = False


class TemplateMatcher:
    """Normalized cross-correlation template matcher for card crops."""

    def __init__(self, size: tuple[int, int] = INPUT_SIZE) -> None:
        """Initialize empty template store."""
        self.size = size
        self._templates: dict[str, list[np.ndarray]] = {}

    def add_template(self, label: str, bgr_image: np.ndarray) -> None:
        """Register a BGR template image for a card label."""
        resized = cv2.resize(bgr_image, self.size, interpolation=cv2.INTER_AREA)
        self._templates.setdefault(label, []).append(resized)

    def load_dir(self, directory: Path) -> int:
        """Load templates from <dir>/<label>/*.png or <dir>/<label>.png."""
        if not directory.exists():
            return 0
        count = 0
        for item in sorted(directory.iterdir()):
            if item.is_dir():
                for img_path in sorted(item.glob("*.png")):
                    img = cv2.imread(str(img_path))
                    if img is not None:
                        self.add_template(item.name, img)
                        count += 1
            elif item.suffix.lower() in (".png", ".jpg", ".jpeg"):
                img = cv2.imread(str(item))
                if img is not None:
                    label = item.stem
                    for suffix in ("_dim", "_dimmed", "_affordable"):
                        if label.endswith(suffix):
                            label = label[: -len(suffix)]
                            break
                    self.add_template(label, img)
                    count += 1
        return count

    def predict(self, crop_bgr: np.ndarray) -> tuple[Optional[str], float]:
        """Return (best_label, score) in [-1..1] for a BGR slot crop."""
        if not self._templates or crop_bgr.size == 0:
            return (None, 0.0)
        resized = cv2.resize(crop_bgr, self.size, interpolation=cv2.INTER_AREA)
        best_label: Optional[str] = None
        best_score = -1.0
        for label, imgs in self._templates.items():
            for tmpl in imgs:
                res = cv2.matchTemplate(resized, tmpl, cv2.TM_CCOEFF_NORMED)
                score = float(res[0, 0])
                if score > best_score:
                    best_score = score
                    best_label = label
        return (best_label, max(0.0, best_score))


class OnnxCardClassifier:
    """ONNX Runtime wrapper for the trained card CNN."""

    def __init__(
        self,
        onnx_path: Path = DEFAULT_ONNX_PATH,
        classes_path: Path = DEFAULT_CLASSES_PATH,
    ) -> None:
        """Load ONNX session and class list if available."""
        self.session = None
        self.input_name: str = ""
        self.classes: list[str] = []

        if not onnx_path.exists() or not classes_path.exists():
            return
        try:
            import onnxruntime as ort  # type: ignore

            with classes_path.open("r", encoding="utf-8") as fh:
                self.classes = list(json.load(fh))
            self.session = ort.InferenceSession(
                str(onnx_path),
                providers=["CPUExecutionProvider"],
            )
            self.input_name = self.session.get_inputs()[0].name
        except Exception as exc:
            logger.warning("Could not load ONNX card classifier: %s", exc)
            self.session = None

    @property
    def available(self) -> bool:
        """Return True if the ONNX session is loaded and ready."""
        return self.session is not None and len(self.classes) > 0

    def predict(self, crop_bgr: np.ndarray) -> tuple[Optional[str], float]:
        """Run inference on a single BGR crop and return (label, probability)."""
        if not self.available or crop_bgr.size == 0:
            return (None, 0.0)
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, INPUT_SIZE, interpolation=cv2.INTER_AREA)
        arr = resized.astype(np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))[None, ...]
        logits = self.session.run(None, {self.input_name: chw})[0][0]  # type: ignore[union-attr]
        exp = np.exp(logits - np.max(logits))
        probs = exp / np.sum(exp)
        idx = int(np.argmax(probs))
        return (self.classes[idx], float(probs[idx]))


class HandReader:
    """Classifies hand slots with ONNX CNN and falls back to template matching."""

    def __init__(
        self,
        classifier: Optional[OnnxCardClassifier] = None,
        matcher: Optional[TemplateMatcher] = None,
        onnx_threshold: float = 0.75,
        template_threshold: float = 0.55,
    ) -> None:
        """Initialize the hand reader with primary ONNX and fallback matcher."""
        self.classifier = classifier if classifier is not None else OnnxCardClassifier()
        self.matcher = matcher if matcher is not None else TemplateMatcher()
        self.onnx_threshold = onnx_threshold
        self.template_threshold = template_threshold

    def read_slot(self, crop_bgr: np.ndarray) -> SlotPrediction:
        """Classify a single slot crop, falling back to templates if uncertain."""
        if self.classifier.available:
            label, conf = self.classifier.predict(crop_bgr)
            if conf >= self.onnx_threshold:
                resolved = None if label == "empty" else label
                return SlotPrediction(
                    label=resolved,
                    confidence=conf,
                    used_fallback=False,
                    uncertain=False,
                )

        fb_label, fb_conf = self.matcher.predict(crop_bgr)
        resolved_fb = None if fb_label in (None, "empty") else fb_label
        uncertain = fb_label is None or fb_conf < self.template_threshold
        return SlotPrediction(
            label=resolved_fb,
            confidence=fb_conf,
            used_fallback=True,
            uncertain=uncertain,
        )

    def read_hand(self, slot_crops: list[np.ndarray]) -> list[SlotPrediction]:
        """Classify all 4 hand slot crops."""
        return [self.read_slot(crop) for crop in slot_crops]
