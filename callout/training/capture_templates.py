"""Interactive per-card template capture for affordable and dimmed states."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np

from callout.arena.calibrate import CalibrationData
from callout.vision.capture import ScreenCapture, crop_rect


DEFAULT_TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"


def save_card_template(
    crop_bgr: np.ndarray,
    templates_dir: Path,
    card_name: str,
    state: Literal["affordable", "dimmed"] = "affordable",
) -> Path:
    """Resize slot crop to 64x64 and save as <card>.png or <card>_dim.png."""
    templates_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if state == "affordable" else "_dim"
    out_path = templates_dir / f"{card_name}{suffix}.png"
    resized = cv2.resize(crop_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path), resized)
    return out_path


def run_capture_templates(
    calibration: CalibrationData,
    deck: list[str],
    templates_dir: Path = DEFAULT_TEMPLATES_DIR,
) -> list[Path]:
    """Interactively capture affordable and dimmed templates for each deck card."""
    saved: list[Path] = []
    capture = ScreenCapture()
    try:
        for idx, card in enumerate(deck, start=1):
            print(f"\n[{idx}/{len(deck)}] Card: {card}")
            slot_raw = input("  Slot number (1-4, default 1, or 's' to skip card): ").strip().lower()
            if slot_raw == "s":
                continue
            slot_idx = int(slot_raw) - 1 if slot_raw in ("1", "2", "3", "4") else 0
            rect = calibration.hand_slots[slot_idx]

            ans1 = input(f"  Have '{card}' in slot {slot_idx + 1} AFFORDABLE, press Enter (or 's' to skip): ").strip().lower()
            if ans1 != "s":
                frame1 = capture.grab()
                crop1 = crop_rect(frame1, rect)
                p1 = save_card_template(crop1, templates_dir, card, state="affordable")
                saved.append(p1)
                print(f"    Saved affordable -> {p1}")

            ans2 = input(f"  Have '{card}' in slot {slot_idx + 1} UNAFFORDABLE (dimmed), press Enter (or 's' to skip): ").strip().lower()
            if ans2 != "s":
                frame2 = capture.grab()
                crop2 = crop_rect(frame2, rect)
                p2 = save_card_template(crop2, templates_dir, card, state="dimmed")
                saved.append(p2)
                print(f"    Saved dimmed     -> {p2}")
    finally:
        capture.close()
    return saved
