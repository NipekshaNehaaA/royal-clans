"""Non-blocking audio beeps (and optional offline TTS) for confirmations and errors."""

from __future__ import annotations

import queue
import threading
from typing import Callable, Optional

from callout.core.bus import EventBus, Subscription
from callout.core.models import Event


def _default_beep(freq: int, duration_ms: int) -> None:
    try:
        import winsound

        winsound.Beep(freq, duration_ms)
    except Exception:
        pass


class AudioFeedback:
    """Subscribes to bus events and plays non-blocking confirmation/error beeps."""

    EVENT_TYPES: tuple[str, ...] = (
        "planner.action",
        "planner.alias_added",
        "command.status",
        "warning",
        "error",
    )

    def __init__(
        self,
        bus: EventBus,
        enabled: bool = True,
        beep_fn: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        """Initialize feedback subscriber."""
        self.bus = bus
        self.enabled = enabled
        self._beep_fn = beep_fn or _default_beep
        self._sub: Subscription = bus.subscribe(self.EVENT_TYPES, maxsize=128)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start the background audio feedback thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="AudioFeedback", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 1.5) -> None:
        """Stop the feedback thread and unsubscribe."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        self.bus.unsubscribe(self._sub)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                evt = self._sub.get(timeout=0.1)
            except queue.Empty:
                continue
            self.handle_event(evt)

    def handle_event(self, evt: Event) -> None:
        """Play a tone corresponding to the event type."""
        if not self.enabled:
            return
        if evt.type in ("planner.action", "planner.alias_added"):
            self._beep_fn(880, 45)
        elif evt.type == "command.status" and evt.payload.get("status") in ("failed", "expired"):
            self._beep_fn(330, 90)
        elif evt.type in ("warning", "error"):
            self._beep_fn(280, 110)
