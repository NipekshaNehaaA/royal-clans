"""Auto-crop hand slots into per-match folders with duplicate & animation filtering."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
import time
from typing import Optional

import cv2
import numpy as np

from callout.arena.calibrate import CalibrationData, load_calibration
from callout.core.settings import load_settings
from callout.vision.capture import ScreenCapture, crop_rect


def next_match_dir(base_dir: Path) -> Path:
    """Create and return the next match_XX directory under base_dir."""
    base_dir.mkdir(parents=True, exist_ok=True)
    existing = []
    for item in base_dir.iterdir():
        if item.is_dir():
            m = re.match(r"^match_(\d+)$", item.name)
            if m:
                existing.append(int(m.group(1)))
    next_num = (max(existing) + 1) if existing else 1
    target = base_dir / f"match_{next_num:02d}"
    target.mkdir(parents=True, exist_ok=True)
    return target


def should_keep_slot_crop(
    curr_bgr: np.ndarray,
    prev_bgr: Optional[np.ndarray],
    dup_mad: float = 2.5,
    anim_mad: float = 22.0,
) -> tuple[bool, str]:
    """Return (keep, reason) filtering near-duplicates and mid-draw animations."""
    if curr_bgr.size == 0:
        return (False, "empty")
    if prev_bgr is None:
        return (True, "ok")

    c64 = cv2.resize(curr_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    p64 = cv2.resize(prev_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    mad = float(np.mean(np.abs(c64.astype(np.float32) - p64.astype(np.float32))))

    if mad < dup_mad:
        return (False, "duplicate")
    if mad > anim_mad:
        return (False, "animation")
    return (True, "ok")


def save_slot_crop(crop_bgr: np.ndarray, out_dir: Path, label: str, tag: str) -> Path:
    """Resize crop to 64x64 and save under out_dir/<label>/<tag>.png."""
    label_dir = out_dir / label
    label_dir.mkdir(parents=True, exist_ok=True)
    resized = cv2.resize(crop_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    out_path = label_dir / f"{tag}.png"
    cv2.imwrite(str(out_path), resized)
    return out_path


def extract_slots_from_frame(
    frame_bgr: np.ndarray,
    calibration: CalibrationData,
    out_dir: Path,
    label: str = "unlabeled",
    prefix: Optional[str] = None,
) -> list[Path]:
    """Crop the 4 hand slots + next-card from a frame and save them."""
    tag_base = prefix or str(int(time.time() * 1000))
    saved: list[Path] = []
    for idx, rect in enumerate(calibration.hand_slots):
        crop = crop_rect(frame_bgr, rect)
        saved.append(save_slot_crop(crop, out_dir, label, f"{tag_base}_s{idx}"))
    next_crop = crop_rect(frame_bgr, calibration.next_card)
    saved.append(save_slot_crop(next_crop, out_dir, label, f"{tag_base}_next"))
    return saved


def run_interactive_collection(
    calibration: CalibrationData,
    deck: list[str],
    base_dir: Path,
) -> Path:
    """Capture live slots into match_XX with duplicate/animation filtering and live counts."""
    match_dir = next_match_dir(base_dir)
    print(f"Writing match crops to {match_dir}")
    counts: Counter[str] = Counter()
    prev_slots: list[Optional[np.ndarray]] = [None, None, None, None]

    capture = ScreenCapture()
    try:
        while True:
            frame = capture.grab()
            for idx, rect in enumerate(calibration.hand_slots):
                crop = crop_rect(frame, rect)
                keep, reason = should_keep_slot_crop(crop, prev_slots[idx])
                prev_slots[idx] = crop
                if not keep:
                    continue

                preview = cv2.resize(crop, (192, 192), interpolation=cv2.INTER_NEAREST)
                cv2.putText(
                    preview,
                    f"Slot {idx + 1} | {match_dir.name}",
                    (6, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 0),
                    1,
                )
                cv2.imshow("Label Slot", preview)
                legend = " | ".join(f"{i + 1}:{c[:6]}({counts[c]})" for i, c in enumerate(deck[:8]))
                print(f"[{match_dir.name} Slot {idx + 1}] {legend} | 0:empty({counts['empty']}) | s:skip | q:quit")
                key = cv2.waitKey(0) & 0xFF
                if key == ord("q"):
                    return match_dir
                if key == ord("s"):
                    continue
                if key == ord("0"):
                    save_slot_crop(crop, match_dir, "empty", f"{int(time.time() * 1000)}_s{idx}")
                    counts["empty"] += 1
                elif ord("1") <= key <= ord("8"):
                    card_idx = key - ord("1")
                    if card_idx < len(deck):
                        card = deck[card_idx]
                        save_slot_crop(crop, match_dir, card, f"{int(time.time() * 1000)}_s{idx}")
                        counts[card] += 1
    finally:
        capture.close()
        cv2.destroyAllWindows()
    return match_dir


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Collect and label hand slot crops per match.")
    parser.add_argument("--out", type=Path, default=Path("training_data"), help="Base dataset directory")
    parser.add_argument("--calibration", type=Path, default=None, help="Calibration JSON path")
    args = parser.parse_args(argv)

    settings = load_settings()
    cal = load_calibration(args.calibration)
    run_interactive_collection(cal, settings.deck, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
