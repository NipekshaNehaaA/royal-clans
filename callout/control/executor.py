"""Abstract executor interface and backend factory."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from callout.arena.calibrate import CalibrationData


class Executor(ABC):
    """Unified input-execution interface for emulator and phone backends."""

    @abstractmethod
    def tap(self, x: int, y: int) -> None:
        """Tap screen coordinates (x, y) in pixels."""

    @abstractmethod
    def select_card(self, slot: int) -> None:
        """Select hand card slot 0..3."""

    @abstractmethod
    def screen_size(self) -> tuple[int, int]:
        """Return current target (width, height) in pixels."""


def create_executor(
    backend: str,
    calibration: Optional[CalibrationData] = None,
    dry_run: bool = False,
) -> Executor:
    """Instantiate an Executor backend by name ('pc_emulator' or 'scrcpy')."""
    key = backend.strip().lower()
    if key == "pc_emulator":
        from callout.control.pc_emulator import PcEmulatorExecutor

        return PcEmulatorExecutor(calibration=calibration, dry_run=dry_run)
    if key == "scrcpy":
        from callout.control.scrcpy_backend import ScrcpyExecutor

        return ScrcpyExecutor(calibration=calibration, dry_run=dry_run)
    raise ValueError(f"Unknown executor backend: {backend!r}")
