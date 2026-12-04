"""Thread-safe, non-blocking in-process event bus."""

from __future__ import annotations

import queue
import threading
import time
from typing import Any, Iterable, Optional

from callout.core.models import Event


class Subscription:
    """Subscriber handle backed by a bounded thread-safe queue."""

    def __init__(
        self,
        event_types: Optional[Iterable[str]] = None,
        maxsize: int = 256,
    ) -> None:
        """Initialize a subscription with an optional set of event type filters."""
        self.event_types: Optional[frozenset[str]] = (
            frozenset(event_types) if event_types is not None else None
        )
        self.queue: queue.Queue[Event] = queue.Queue(maxsize=maxsize)
        self.dropped: int = 0

    def matches(self, event_type: str) -> bool:
        """Return True if this subscription accepts the given event type."""
        if self.event_types is None:
            return True
        return event_type in self.event_types

    def get(self, timeout: Optional[float] = None) -> Event:
        """Pop the next event, blocking up to timeout seconds."""
        return self.queue.get(timeout=timeout)

    def get_nowait(self) -> Optional[Event]:
        """Pop the next event without blocking, or return None if empty."""
        try:
            return self.queue.get_nowait()
        except queue.Empty:
            return None


class EventBus:
    """Thread-safe pub/sub bus that never blocks publishers."""

    def __init__(self) -> None:
        """Create an empty event bus."""
        self._lock = threading.Lock()
        self._subscribers: list[Subscription] = []

    def subscribe(
        self,
        event_types: Optional[Iterable[str]] = None,
        maxsize: int = 256,
    ) -> Subscription:
        """Register a subscriber for all events or a specific set of types."""
        sub = Subscription(event_types=event_types, maxsize=maxsize)
        with self._lock:
            self._subscribers.append(sub)
        return sub

    def unsubscribe(self, sub: Subscription) -> None:
        """Remove a subscriber from the bus."""
        with self._lock:
            self._subscribers = [s for s in self._subscribers if s is not sub]

    def publish_event(self, event: Event) -> Event:
        """Deliver an Event to all matching subscribers without blocking.

        If a subscriber queue is full, the oldest queued event is evicted so
        fast producers (audio, vision) never stall.
        """
        with self._lock:
            subscribers = list(self._subscribers)

        for sub in subscribers:
            if not sub.matches(event.type):
                continue
            try:
                sub.queue.put_nowait(event)
            except queue.Full:
                try:
                    sub.queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    sub.queue.put_nowait(event)
                except queue.Full:
                    pass
                sub.dropped += 1
        return event

    def publish(
        self,
        event_type: str,
        payload: Optional[dict[str, Any]] = None,
        t: Optional[float] = None,
    ) -> Event:
        """Construct and publish an Event."""
        event = Event(
            type=event_type,
            payload=dict(payload) if payload is not None else {},
            t=t if t is not None else time.perf_counter(),
        )
        return self.publish_event(event)
