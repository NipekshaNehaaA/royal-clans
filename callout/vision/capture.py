"""Screen capture and region-of-interest cropping."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


class ScreenCapture:
    """Captures full-screen BGR frames using mss with PIL.ImageGrab fallback."""

    def __init__(self, monitor_index: int = 1) -> None:
        """Initialize capture for the given monitor index."""
        self.monitor_index = monitor_index
        self._sct = None
        try:
            import mss  # type: ignore

            self._sct = mss.mss()
        except ImportError:
            self._sct = None

    def grab(self) -> np.ndarray:
        """Grab the current screen as a BGR numpy array."""
        if self._sct is not None:
            monitor = self._sct.monitors[self.monitor_index]
            raw = np.array(self._sct.grab(monitor))
            return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
        from PIL import ImageGrab

        img = ImageGrab.grab()
        rgb = np.array(img)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def close(self) -> None:
        """Release capture resources."""
        if self._sct is not None:
            self._sct.close()
            self._sct = None


def crop_rect(frame: np.ndarray, rect: list[int] | tuple[int, int, int, int]) -> np.ndarray:
    """Safely crop [x, y, w, h] from a BGR frame."""
    h_img, w_img = frame.shape[:2]
    x, y, w, h = int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])
    x0 = max(0, min(w_img - 1, x))
    y0 = max(0, min(h_img - 1, y))
    x1 = max(x0 + 1, min(w_img, x + w))
    y1 = max(y0 + 1, min(h_img, y + h))
    return frame[y0:y1, x0:x1]
