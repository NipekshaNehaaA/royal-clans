"""Push-to-talk key state monitor and typed command fallback."""

from __future__ import annotations

import ctypes
import sys
import threading
from typing import Callable, Optional


VK_CODES: dict[str, int] = {
    "f8": 0x77,
    "f9": 0x78,
    "f10": 0x79,
    "space": 0x20,
    "ctrl": 0x11,
    "alt": 0x12,
}


class PushToTalk:
    """Checks whether push-to-talk is active (via Win32 key state or manual override)."""

    def __init__(self, key_name: str = "f9", enabled: bool = False) -> None:
        """Initialize push-to-talk. When enabled=False, mic is open-VAD."""
        self.enabled = enabled
        self.key_name = key_name.lower()
        self.vk_code = VK_CODES.get(self.key_name, 0x78)
        self._manual_active = False
        self._user32 = getattr(ctypes, "windll", None)
        if self._user32 is not None:
            self._user32 = self._user32.user32

    def set_active(self, active: bool) -> None:
        """Manually set PTT active state (used by UI button or tests)."""
        self._manual_active = active

    def is_active(self) -> bool:
        """Return True if audio should be captured/processed right now."""
        if not self.enabled:
            return True
        if self._manual_active:
            return True
        if self._user32 is not None:
            return bool(self._user32.GetAsyncKeyState(self.vk_code) & 0x8000)
        return False


def run_typed_loop(
    stop_event: threading.Event,
    on_command: Callable[[str], None],
    prompt: str = "callout> ",
) -> None:
    """Read typed commands from stdin until EOF, 'quit', or stop_event."""
    while not stop_event.is_set():
        try:
            sys.stdout.write(prompt)
            sys.stdout.flush()
            line = sys.stdin.readline()
        except Exception:
            break
        if not line:
            break
        cmd = line.strip()
        if cmd.lower() in ("quit", "exit"):
            stop_event.set()
            break
        if cmd:
            on_command(cmd)
