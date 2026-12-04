"""Interactive arena & HUD calibration and resolution-drift detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np


logger = logging.getLogger("callout.calibrate")

DEFAULT_CALIBRATION_PATH = (
    Path(__file__).resolve().parent.parent / "config" / "calibration.json"
)


@dataclass(slots=True)
class CalibrationData:
    """Calibrated screen regions and arena homography corners."""

    arena_corners: list[list[int]]
    hand_slots: list[list[int]]
    next_card: list[int]
    elixir_bar: list[int]
    screen_size: list[int]
    window_title: str = ""
    window_rect: Optional[list[int]] = None

    def hand_slot_center(self, slot: int) -> tuple[int, int]:
        """Return the center (x, y) pixel of hand slot 0..3."""
        if not 0 <= slot < len(self.hand_slots):
            raise IndexError(f"Hand slot must be 0..{len(self.hand_slots) - 1}, got {slot}")
        x, y, w, h = self.hand_slots[slot]
        return (int(round(x + w / 2.0)), int(round(y + h / 2.0)))

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibration data to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationData:
        """Deserialize calibration data from a dictionary."""
        return cls(
            arena_corners=[[int(p[0]), int(p[1])] for p in data["arena_corners"]],
            hand_slots=[[int(v) for v in r] for r in data["hand_slots"]],
            next_card=[int(v) for v in data["next_card"]],
            elixir_bar=[int(v) for v in data["elixir_bar"]],
            screen_size=[int(v) for v in data["screen_size"]],
            window_title=str(data.get("window_title", "")),
            window_rect=(
                [int(v) for v in data["window_rect"]]
                if data.get("window_rect") is not None
                else None
            ),
        )


def save_calibration(
    data: CalibrationData,
    path: Optional[Path] = None,
) -> Path:
    """Save CalibrationData to JSON."""
    target = Path(path) if path is not None else DEFAULT_CALIBRATION_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(data.to_dict(), fh, indent=2)
    return target


def load_calibration(path: Optional[Path] = None) -> CalibrationData:
    """Load CalibrationData from JSON."""
    target = Path(path) if path is not None else DEFAULT_CALIBRATION_PATH
    if not target.exists():
        raise FileNotFoundError(
            f"Calibration file not found at {target}. Run 'callout calibrate' first."
        )
    with target.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return CalibrationData.from_dict(raw)


def get_emulator_window_rect(
    title_hint: str = "",
) -> Optional[tuple[str, list[int]]]:
    """Find a visible emulator window on Windows and return (title, [left, top, w, h])."""
    import ctypes

    user32 = getattr(ctypes, "windll", None)
    if user32 is None:
        return None
    user32 = user32.user32

    hints = [title_hint.lower()] if title_hint else ["bluestacks", "ldplayer"]
    matches: list[tuple[str, list[int]]] = []
    WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    class RECT(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        ]

    def _callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value
        low = title.lower()
        if any(h in low for h in hints if h):
            rect = RECT()
            if user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                w = max(0, rect.right - rect.left)
                h = max(0, rect.bottom - rect.top)
                if w > 100 and h > 100:
                    matches.append((title, [int(rect.left), int(rect.top), int(w), int(h)]))
        return True

    user32.EnumWindows(WNDENUMPROC(_callback), 0)
    return matches[0] if matches else None


def check_window_drift(
    calibration: CalibrationData,
    current_rect: list[int] | tuple[int, int, int, int],
) -> Optional[str]:
    """Return a warning if emulator window size or position differs from calibration."""
    if calibration.window_rect is None:
        return None
    cal_l, cal_t, cal_w, cal_h = [int(v) for v in calibration.window_rect]
    cur_l, cur_t, cur_w, cur_h = [int(v) for v in current_rect]
    if (cal_l, cal_t, cal_w, cal_h) != (cur_l, cur_t, cur_w, cur_h):
        msg = (
            f"Emulator window drift detected: calibrated at ({cal_l}, {cal_t}, {cal_w}x{cal_h}), "
            f"current is ({cur_l}, {cur_t}, {cur_w}x{cur_h}). Re-run 'python -m callout calibrate'."
        )
        logger.warning(msg)
        return msg
    return None


def check_resolution_drift(
    calibration: CalibrationData,
    current_size: tuple[int, int],
) -> Optional[str]:
    """Return a warning message if current_size differs from calibrated screen_size."""
    cal_w, cal_h = int(calibration.screen_size[0]), int(calibration.screen_size[1])
    cur_w, cur_h = int(current_size[0]), int(current_size[1])
    if (cal_w, cal_h) != (cur_w, cur_h):
        msg = (
            f"Resolution drift detected: calibrated at {cal_w}x{cal_h}, "
            f"current size is {cur_w}x{cur_h}. Re-run 'callout calibrate'."
        )
        logger.warning(msg)
        return msg
    return None


def grab_screen_bgr() -> np.ndarray:
    """Capture the primary screen as a BGR numpy array."""
    try:
        import mss  # type: ignore

        with mss.mss() as sct:
            monitor = sct.monitors[1]
            shot = np.array(sct.grab(monitor))
            return cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)
    except ImportError:
        from PIL import ImageGrab

        img = ImageGrab.grab()
        rgb = np.array(img)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def run_interactive_calibration(
    output_path: Optional[Path] = None,
    window_title: str = "",
    screen_bgr: Optional[np.ndarray] = None,
) -> CalibrationData:
    """Launch an OpenCV window to capture 4 arena corners and 6 HUD regions."""
    frame = screen_bgr if screen_bgr is not None else grab_screen_bgr()
    height, width = frame.shape[:2]

    corners: list[list[int]] = []
    boxes: list[list[int]] = []
    drag_start: Optional[tuple[int, int]] = None
    drag_curr: Optional[tuple[int, int]] = None

    corner_labels = [
        "1/4 Click Arena TOP-LEFT corner",
        "2/4 Click Arena TOP-RIGHT corner",
        "3/4 Click Arena BOTTOM-RIGHT corner",
        "4/4 Click Arena BOTTOM-LEFT corner",
    ]
    box_labels = [
        "Drag Hand Slot 1 (leftmost)",
        "Drag Hand Slot 2",
        "Drag Hand Slot 3",
        "Drag Hand Slot 4 (rightmost)",
        "Drag Next-Card region",
        "Drag Elixir-Bar region",
    ]

    win_name = "CallOut Calibration (r=reset last, q=quit)"

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        nonlocal drag_start, drag_curr
        if len(corners) < 4:
            if event == cv2.EVENT_LBUTTONDOWN:
                corners.append([x, y])
        elif len(boxes) < 6:
            if event == cv2.EVENT_LBUTTONDOWN:
                drag_start = (x, y)
                drag_curr = (x, y)
            elif event == cv2.EVENT_MOUSEMOVE and drag_start is not None:
                drag_curr = (x, y)
            elif event == cv2.EVENT_LBUTTONUP and drag_start is not None:
                x0, y0 = drag_start
                rx, ry = min(x0, x), min(y0, y)
                rw, rh = abs(x - x0), abs(y - y0)
                drag_start = None
                drag_curr = None
                if rw >= 5 and rh >= 5:
                    boxes.append([rx, ry, rw, rh])

    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win_name, on_mouse)

    try:
        while len(corners) < 4 or len(boxes) < 6:
            canvas = frame.copy()
            for idx, pt in enumerate(corners):
                cv2.circle(canvas, (pt[0], pt[1]), 6, (0, 255, 0), -1)
                cv2.putText(
                    canvas,
                    str(idx + 1),
                    (pt[0] + 8, pt[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
            if len(corners) == 4:
                pts = np.array(corners, dtype=np.int32)
                cv2.polylines(canvas, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

            for idx, (bx, by, bw, bh) in enumerate(boxes):
                color = (255, 200, 0) if idx < 4 else (255, 0, 255)
                cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), color, 2)

            if drag_start is not None and drag_curr is not None:
                cv2.rectangle(canvas, drag_start, drag_curr, (0, 255, 255), 2)

            prompt = (
                corner_labels[len(corners)]
                if len(corners) < 4
                else box_labels[len(boxes)]
            )
            cv2.rectangle(canvas, (10, 10), (min(width - 10, 660), 50), (0, 0, 0), -1)
            cv2.putText(
                canvas,
                prompt,
                (20, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
            )

            cv2.imshow(win_name, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                raise RuntimeError("Calibration cancelled by user.")
            if key == ord("r"):
                if boxes:
                    boxes.pop()
                elif corners:
                    corners.pop()
    finally:
        cv2.destroyWindow(win_name)

    emu_info = get_emulator_window_rect(window_title)
    resolved_title = emu_info[0] if emu_info is not None else window_title
    resolved_rect = emu_info[1] if emu_info is not None else None

    data = CalibrationData(
        arena_corners=corners,
        hand_slots=boxes[:4],
        next_card=boxes[4],
        elixir_bar=boxes[5],
        screen_size=[width, height],
        window_title=resolved_title,
        window_rect=resolved_rect,
    )
    saved = save_calibration(data, output_path)
    logger.info("Saved calibration to %s", saved)
    return data


def render_calibration_overlay(
    frame_bgr: np.ndarray,
    calibration: CalibrationData,
) -> np.ndarray:
    """Draw arena quad, 8 named zones, 4 hand slots, next-card, and elixir bar."""
    from callout.arena.zones import DEFAULT_ZONES, ZoneMapper

    canvas = frame_bgr.copy()
    pts = np.array(calibration.arena_corners, dtype=np.int32)
    cv2.polylines(canvas, [pts], isClosed=True, color=(56, 189, 248), thickness=2)

    mapper = ZoneMapper(calibration.arena_corners)
    for zone_name in DEFAULT_ZONES:
        px, py = mapper.zone_to_pixel(zone_name, is_spell=True)
        cv2.circle(canvas, (px, py), 6, (74, 222, 128), -1)
        cv2.putText(
            canvas,
            zone_name,
            (px + 8, py + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (74, 222, 128),
            1,
        )

    for idx, (bx, by, bw, bh) in enumerate(calibration.hand_slots):
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (0, 220, 255), 2)
        cv2.putText(
            canvas,
            f"Slot {idx + 1}",
            (bx, max(16, by - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 220, 255),
            1,
        )

    nx, ny, nw, nh = calibration.next_card
    cv2.rectangle(canvas, (nx, ny), (nx + nw, ny + nh), (255, 180, 0), 2)
    cv2.putText(canvas, "Next", (nx, max(16, ny - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 180, 0), 1)

    ex, ey, ew, eh = calibration.elixir_bar
    cv2.rectangle(canvas, (ex, ey), (ex + ew, ey + eh), (255, 0, 220), 2)
    cv2.putText(canvas, "Elixir", (ex, max(16, ey - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 220), 1)
    return canvas


def verify_calibration(
    calibration: CalibrationData,
    out_path: Path = Path("calibration_verify.png"),
    frame_bgr: Optional[np.ndarray] = None,
) -> Path:
    """Render calibration overlay onto a live (or provided) frame and save as PNG."""
    frame = frame_bgr if frame_bgr is not None else grab_screen_bgr()
    overlay = render_calibration_overlay(frame, calibration)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)
    return out_path
