"""Thread-safe play queue with expiry, undo, and cancel."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Optional

from callout.core.models import Play


@dataclass(slots=True)
class QueuedPlay:
    """Play tracked through the planner state machine."""

    play_id: str
    plan_id: str
    play: Play
    created_at: float
    expires_at: float
    t_speech_end: float
    state: str = "PARSED"
    retries: int = 0


class PlayQueue:
    """Thread-safe FIFO queue of pending QueuedPlay items."""

    def __init__(self, expiry_s: float = 8.0) -> None:
        """Initialize an empty queue with a default play expiry in seconds."""
        self.expiry_s = float(expiry_s)
        self._lock = threading.Lock()
        self._items: list[QueuedPlay] = []

    def enqueue(self, item: QueuedPlay) -> None:
        """Append a QueuedPlay to the back of the queue."""
        with self._lock:
            self._items.append(item)

    def peek(self) -> Optional[QueuedPlay]:
        """Return the front item without removing it, or None if empty."""
        with self._lock:
            return self._items[0] if self._items else None

    def pop_front(self) -> Optional[QueuedPlay]:
        """Remove and return the front item, or None if empty."""
        with self._lock:
            if not self._items:
                return None
            return self._items.pop(0)

    def undo_last(self) -> Optional[QueuedPlay]:
        """Remove and return the most recently queued item."""
        with self._lock:
            if not self._items:
                return None
            return self._items.pop()

    def cancel_all(self) -> list[QueuedPlay]:
        """Clear and return all queued items."""
        with self._lock:
            cleared = list(self._items)
            self._items.clear()
            return cleared

    def prune_expired(self, now: Optional[float] = None) -> list[QueuedPlay]:
        """Remove and return any items whose expires_at <= now."""
        ts = now if now is not None else time.perf_counter()
        expired: list[QueuedPlay] = []
        kept: list[QueuedPlay] = []
        with self._lock:
            for item in self._items:
                if ts >= item.expires_at:
                    item.state = "EXPIRED"
                    expired.append(item)
                else:
                    kept.append(item)
            self._items = kept
        return expired

    def snapshot(self) -> list[QueuedPlay]:
        """Return a shallow copy of current queued items."""
        with self._lock:
            return list(self._items)

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)
