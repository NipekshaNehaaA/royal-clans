"""Veto window manager for low-confidence plays."""

from __future__ import annotations

import threading
import time
from typing import Optional

from callout.core.queue import QueuedPlay


class VetoWindow:
    """Holds low-confidence plays briefly so the player can say 'no'/'cancel'."""

    def __init__(self, window_ms: int = 700) -> None:
        """Initialize with veto window duration in milliseconds."""
        self.window_s = max(0.0, float(window_ms) / 1000.0)
        self._lock = threading.Lock()
        self._pending: list[tuple[QueuedPlay, float]] = []

    def add(self, item: QueuedPlay, now: Optional[float] = None) -> float:
        """Place a play in the veto window and return its promotion timestamp."""
        ts = now if now is not None else time.perf_counter()
        item.state = "VETO_WINDOW"
        promote_at = ts + self.window_s
        with self._lock:
            self._pending.append((item, promote_at))
        return promote_at

    def veto_all(self) -> list[QueuedPlay]:
        """Abort all plays currently waiting in the veto window."""
        with self._lock:
            aborted = [item for item, _ in self._pending]
            self._pending.clear()
        for item in aborted:
            item.state = "CANCELLED"
        return aborted

    def pop_ready(self, now: Optional[float] = None) -> list[QueuedPlay]:
        """Release plays whose veto window has elapsed without being vetoed."""
        ts = now if now is not None else time.perf_counter()
        ready: list[QueuedPlay] = []
        still_waiting: list[tuple[QueuedPlay, float]] = []
        with self._lock:
            for item, promote_at in self._pending:
                if ts >= promote_at:
                    item.state = "CHECK"
                    ready.append(item)
                else:
                    still_waiting.append((item, promote_at))
            self._pending = still_waiting
        return ready

    def __len__(self) -> int:
        with self._lock:
            return len(self._pending)
