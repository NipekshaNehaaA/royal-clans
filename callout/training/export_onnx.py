"""Export trained PyTorch CardCNN weights to ONNX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import torch

from callout.training.train_card_cnn import CardCNN, DEFAULT_MODELS_DIR


def export_model_to_onnx(
    pt_path: Path = DEFAULT_MODELS_DIR / "card_cnn.pt",
    classes_path: Path = DEFAULT_MODELS_DIR / "card_classes.json",
    onnx_path: Path = DEFAULT_MODELS_DIR / "card_cnn.onnx",
) -> Path:
    """Export a saved CardCNN state_dict to an ONNX model file."""
    classes = json.loads(classes_path.read_text(encoding="utf-8"))
    model = CardCNN(num_classes=len(classes))
    model.load_state_dict(torch.load(pt_path, map_location="cpu"))
    model.eval()

    dummy = torch.randn(1, 3, 64, 64, dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=14,
    )
    return onnx_path


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export CardCNN to ONNX.")
    parser.add_argument("--pt", type=Path, default=DEFAULT_MODELS_DIR / "card_cnn.pt")
    parser.add_argument("--classes", type=Path, default=DEFAULT_MODELS_DIR / "card_classes.json")
    parser.add_argument("--onnx", type=Path, default=DEFAULT_MODELS_DIR / "card_cnn.onnx")
    args = parser.parse_args(argv)

    out = export_model_to_onnx(args.pt, args.classes, args.onnx)
    print(f"Exported ONNX model to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
