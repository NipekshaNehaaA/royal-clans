"""Shared data structures for CallOut."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Literal, Optional


PlayMode = Literal["queue", "now_only"]


@dataclass(slots=True)
class Play:
    """Single card deployment intent parsed from a voice or text command."""

    card: str
    zone: str
    offset: tuple[float, float] = (0.0, 0.0)
    condition: Optional[str] = None
    mode: PlayMode = "queue"
    confidence: float = 1.0


@dataclass(slots=True)
class Plan:
    """Ordered sequence of Plays produced from one utterance or command."""

    id: str
    plays: list[Play]
    raw_text: str
    confidence: float
    t_speech_end: float


@dataclass(slots=True)
class GameState:
    """Latest perceived match state from the vision pipeline."""

    hand: list[Optional[str]] = field(default_factory=lambda: [None, None, None, None])
    next_card: Optional[str] = None
    elixir: float = 0.0
    elixir_confidence: float = 0.0
    t_frame: float = 0.0


@dataclass(slots=True)
class Action:
    """Concrete screen-space tap action derived from a Play."""

    slot: int
    x: int
    y: int
    play_id: str


@dataclass(slots=True)
class Event:
    """In-process event bus message."""

    type: str
    payload: dict[str, Any] = field(default_factory=dict)
    t: float = field(default_factory=time.perf_counter)
