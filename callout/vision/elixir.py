"""HSV-based elixir bar reader."""

from __future__ import annotations

import cv2
import numpy as np


# Pink/magenta elixir bar range in OpenCV HSV (H: 0..179, S: 0..255, V: 0..255)
DEFAULT_HSV_LOWER = np.array([135, 80, 70], dtype=np.uint8)
DEFAULT_HSV_UPPER = np.array([175, 255, 255], dtype=np.uint8)


class ElixirReader:
    """Reads elixir [0.0..10.0] from an elixir-bar crop using an HSV mask."""

    def __init__(
        self,
        hsv_lower: np.ndarray = DEFAULT_HSV_LOWER,
        hsv_upper: np.ndarray = DEFAULT_HSV_UPPER,
    ) -> None:
        """Initialize HSV thresholds for the elixir bar."""
        self.hsv_lower = hsv_lower
        self.hsv_upper = hsv_upper

    def read(self, elixir_crop_bgr: np.ndarray) -> tuple[float, float]:
        """Return (elixir_estimate, confidence) from a BGR elixir-bar crop."""
        if elixir_crop_bgr.size == 0:
            return (0.0, 0.0)

        hsv = cv2.cvtColor(elixir_crop_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)

        # Column is considered filled if >= 30% of its vertical pixels match the mask
        col_fraction = np.mean(mask > 0, axis=0)
        filled_cols = col_fraction >= 0.30
        if not np.any(filled_cols):
            return (0.0, 0.85)

        fill_ratio = float(np.mean(filled_cols))
        elixir = max(0.0, min(10.0, fill_ratio * 10.0))

        # Confidence is higher when filled columns form a clean contiguous prefix
        last_filled = int(np.max(np.where(filled_cols)[0])) + 1
        contiguity = float(np.sum(filled_cols[:last_filled])) / float(last_filled)
        confidence = max(0.2, min(1.0, contiguity))
        return (elixir, confidence)
