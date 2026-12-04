"""Android phone backend via scrcpy control socket or ADB tap fallback."""

from __future__ import annotations

import logging
import subprocess
from typing import Optional

from callout.arena.calibrate import CalibrationData
from callout.control.executor import Executor


logger = logging.getLogger("callout.control.scrcpy")


class ScrcpyExecutor(Executor):
    """Executes taps on an Android phone behind the Executor interface."""

    def __init__(
        self,
        calibration: Optional[CalibrationData] = None,
        device_serial: Optional[str] = None,
        dry_run: bool = False,
    ) -> None:
        """Initialize the phone executor (ADB/scrcpy)."""
        self.calibration = calibration
        self.device_serial = device_serial
        self.dry_run = dry_run
        self.recorded_taps: list[tuple[int, int]] = []

    def tap(self, x: int, y: int) -> None:
        """Send a tap at (x, y) to the connected Android device."""
        ix, iy = int(x), int(y)
        self.recorded_taps.append((ix, iy))
        if self.dry_run:
            logger.info("[dry-run scrcpy] tap(%d, %d)", ix, iy)
            return
        cmd = ["adb"]
        if self.device_serial:
            cmd.extend(["-s", self.device_serial])
        cmd.extend(["shell", "input", "tap", str(ix), str(iy)])
        subprocess.run(cmd, check=True, timeout=2.0)

    def select_card(self, slot: int) -> None:
        """Tap the calibrated center of hand slot 0..3."""
        if self.calibration is None:
            raise RuntimeError("Calibration is required to select a card slot.")
        cx, cy = self.calibration.hand_slot_center(slot)
        self.tap(cx, cy)

    def screen_size(self) -> tuple[int, int]:
        """Return calibrated screen size or query `adb shell wm size`."""
        if self.dry_run and self.calibration is not None:
            return (
                int(self.calibration.screen_size[0]),
                int(self.calibration.screen_size[1]),
            )
        cmd = ["adb"]
        if self.device_serial:
            cmd.extend(["-s", self.device_serial])
        cmd.extend(["shell", "wm", "size"])
        out = subprocess.check_output(cmd, text=True, timeout=2.0)
        for token in out.strip().split():
            if "x" in token:
                w_str, h_str = token.split("x", 1)
                return (int(w_str), int(h_str))
        raise RuntimeError(f"Could not parse wm size output: {out!r}")
