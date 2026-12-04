"""Windows PC emulator backend using Win32 user32 input APIs."""

from __future__ import annotations

import ctypes
import logging
import time
from typing import Optional

from callout.arena.calibrate import CalibrationData
from callout.control.executor import Executor


logger = logging.getLogger("callout.control.pc_emulator")

MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004


class PcEmulatorExecutor(Executor):
    """Executes taps on a Windows PC Android emulator (BlueStacks/LDPlayer)."""

    def __init__(
        self,
        calibration: Optional[CalibrationData] = None,
        dry_run: bool = False,
        tap_hold_s: float = 0.015,
    ) -> None:
        """Initialize the Windows mouse executor."""
        self.calibration = calibration
        self.dry_run = dry_run
        self.tap_hold_s = tap_hold_s
        self.recorded_taps: list[tuple[int, int]] = []
        self._user32 = getattr(ctypes, "windll", None)
        if self._user32 is not None:
            self._user32 = self._user32.user32
            try:
                self._user32.SetProcessDPIAware()
            except Exception:
                pass

    def tap(self, x: int, y: int) -> None:
        """Move cursor to (x, y) and perform a left click."""
        ix, iy = int(x), int(y)
        self.recorded_taps.append((ix, iy))
        if self.dry_run:
            logger.info("[dry-run] tap(%d, %d)", ix, iy)
            return
        if self._user32 is None:
            raise RuntimeError("PcEmulatorExecutor requires Windows user32")
        self._user32.SetCursorPos(ix, iy)
        self._user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        time.sleep(self.tap_hold_s)
        self._user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)

    def select_card(self, slot: int) -> None:
        """Tap the calibrated center of hand slot 0..3."""
        if self.calibration is None:
            raise RuntimeError("Calibration is required to select a card slot.")
        cx, cy = self.calibration.hand_slot_center(slot)
        self.tap(cx, cy)

    def screen_size(self) -> tuple[int, int]:
        """Return primary Windows screen (width, height) in pixels."""
        if self._user32 is None:
            if self.calibration is not None:
                return (
                    int(self.calibration.screen_size[0]),
                    int(self.calibration.screen_size[1]),
                )
            return (1920, 1080)
        w = int(self._user32.GetSystemMetrics(0))
        h = int(self._user32.GetSystemMetrics(1))
        return (w, h)
