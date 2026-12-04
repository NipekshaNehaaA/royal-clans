"""Vision pipeline (~30 Hz) producing GameState and optional debug window."""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Optional

import cv2
import numpy as np

from callout.arena.calibrate import CalibrationData
from callout.core.bus import EventBus
from callout.core.models import GameState
from callout.core.settings import load_settings
from callout.vision.capture import ScreenCapture, crop_rect
from callout.vision.cycle import CycleTracker
from callout.vision.elixir import ElixirReader
from callout.vision.hand import HandReader, SlotPrediction


DEFAULT_TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"


class VisionPipeline:
    """Reads hand slots, next card, and elixir bar at ~30 Hz."""

    def __init__(
        self,
        calibration: CalibrationData,
        deck: list[str],
        bus: Optional[EventBus] = None,
        hand_reader: Optional[HandReader] = None,
        elixir_reader: Optional[ElixirReader] = None,
        hz: int = 30,
        templates_dir: Optional[Path] = DEFAULT_TEMPLATES_DIR,
        template_threshold: Optional[float] = None,
    ) -> None:
        """Initialize the vision pipeline components."""
        self.calibration = calibration
        self.bus = bus
        thresh = (
            template_threshold
            if template_threshold is not None
            else load_settings().template_threshold
        )
        self.hand_reader = hand_reader or HandReader(template_threshold=thresh)
        if templates_dir is not None and templates_dir.exists():
            self.hand_reader.matcher.load_dir(templates_dir)
        self.elixir_reader = elixir_reader or ElixirReader()
        self.cycle = CycleTracker(deck)
        self.period_s = 1.0 / max(1, hz)
        self.last_predictions: list[SlotPrediction] = []

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        t_frame: Optional[float] = None,
    ) -> GameState:
        """Process a single BGR frame into a GameState and publish on EventBus."""
        ts = t_frame if t_frame is not None else time.perf_counter()

        slot_crops = [crop_rect(frame_bgr, rect) for rect in self.calibration.hand_slots]
        preds = self.hand_reader.read_hand(slot_crops)
        self.last_predictions = preds
        hand = [p.label for p in preds]

        next_crop = crop_rect(frame_bgr, self.calibration.next_card)
        next_pred = self.hand_reader.read_slot(next_crop)
        next_card = self.cycle.update(hand, observed_next=next_pred.label)

        elixir_crop = crop_rect(frame_bgr, self.calibration.elixir_bar)
        elixir_val, elixir_conf = self.elixir_reader.read(elixir_crop)

        state = GameState(
            hand=hand,
            next_card=next_card,
            elixir=elixir_val,
            elixir_confidence=elixir_conf,
            t_frame=ts,
        )
        if self.bus is not None:
            self.bus.publish(
                "vision.state",
                {
                    "state": state,
                    "slot_confidences": [p.confidence for p in preds],
                    "slot_fallbacks": [p.used_fallback for p in preds],
                    "slot_uncertain": [p.uncertain for p in preds],
                },
                t=ts,
            )
        return state

    def run_loop(self, stop_event: threading.Event) -> None:
        """Continuously capture and process frames until stop_event is set."""
        capture = ScreenCapture()
        try:
            while not stop_event.is_set():
                t0 = time.perf_counter()
                frame = capture.grab()
                self.process_frame(frame, t_frame=t0)
                elapsed = time.perf_counter() - t0
                sleep_s = self.period_s - elapsed
                if sleep_s > 0:
                    time.sleep(sleep_s)
        finally:
            capture.close()


def draw_debug_overlay(
    frame_bgr: np.ndarray,
    calibration: CalibrationData,
    state: GameState,
    predictions: list[SlotPrediction],
) -> np.ndarray:
    """Draw hand slot labels/confidences, next card, and elixir onto a frame copy."""
    canvas = frame_bgr.copy()
    for idx, rect in enumerate(calibration.hand_slots):
        x, y, w, h = rect
        pred = predictions[idx] if idx < len(predictions) else None
        color = (0, 220, 0)
        label = "?"
        if pred is not None:
            if pred.uncertain:
                color = (0, 140, 255)
            elif pred.used_fallback:
                color = (0, 220, 220)
            name = pred.label or "empty"
            label = f"{name} ({pred.confidence:.2f})"
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        cv2.putText(canvas, label, (x, max(16, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    nx, ny, nw, nh = calibration.next_card
    cv2.rectangle(canvas, (nx, ny), (nx + nw, ny + nh), (255, 180, 0), 2)
    cv2.putText(
        canvas,
        f"Next: {state.next_card or '?'}",
        (nx, max(16, ny - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 180, 0),
        1,
    )

    ex, ey, ew, eh = calibration.elixir_bar
    cv2.rectangle(canvas, (ex, ey), (ex + ew, ey + eh), (255, 0, 220), 2)
    cv2.putText(
        canvas,
        f"Elixir: {state.elixir:.1f} (c={state.elixir_confidence:.2f})",
        (ex, max(16, ey - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 0, 220),
        2,
    )
    return canvas


def run_debug_window(
    calibration: CalibrationData,
    deck: list[str],
    templates_dir: Optional[str] = None,
) -> None:
    """Open an OpenCV debug window showing live vision detections (q to quit)."""
    from pathlib import Path

    hand_reader = HandReader()
    if templates_dir:
        hand_reader.matcher.load_dir(Path(templates_dir))
    pipeline = VisionPipeline(calibration=calibration, deck=deck, hand_reader=hand_reader)
    capture = ScreenCapture()
    win = "CallOut Vision Debug (q=quit)"
    try:
        while True:
            frame = capture.grab()
            state = pipeline.process_frame(frame)
            vis = draw_debug_overlay(frame, calibration, state, pipeline.last_predictions)
            cv2.imshow(win, vis)
            if (cv2.waitKey(30) & 0xFF) in (ord("q"), 27):
                break
    finally:
        capture.close()
        cv2.destroyAllWindows()
