"""Event-bus driven HUD state model (framework-independent and unit-testable)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from callout.arena.calibrate import CalibrationData
from callout.core.bus import EventBus, Subscription
from callout.core.models import Event, GameState


STATUS_COLORS: dict[str, str] = {
    "listening": "#38bdf8",  # cyan
    "heard": "#facc15",      # yellow
    "queued": "#a78bfa",     # violet
    "fired": "#4ade80",      # green
    "failed": "#f87171",     # red
    "paused": "#94a3b8",     # slate
}


@dataclass(slots=True)
class HudState:
    """Snapshot of all data rendered on the CallOut HUD."""

    status: str = "listening"
    status_color: str = STATUS_COLORS["listening"]
    last_heard: str = ""
    partial_text: str = ""
    parsed_plan: str = ""
    queue_items: list[str] = field(default_factory=list)
    hand: list[Optional[str]] = field(default_factory=lambda: [None, None, None, None])
    slot_confidences: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    slot_fallbacks: list[bool] = field(default_factory=lambda: [False, False, False, False])
    next_card: Optional[str] = None
    elixir: float = 0.0
    latency_ms: Optional[float] = None
    paused: bool = False
    match_log: deque[str] = field(default_factory=lambda: deque(maxlen=50))


class HudEventAdapter:
    """Drains EventBus events into HudState without blocking the Qt thread."""

    EVENT_TYPES: tuple[str, ...] = (
        "audio.listening",
        "audio.partial",
        "audio.final",
        "command.created",
        "command.status",
        "planner.action",
        "planner.paused",
        "planner.cancelled",
        "planner.undone",
        "planner.alias_added",
        "vision.state",
        "metric.stage",
        "system.thread_restarted",
        "warning",
        "error",
    )

    def __init__(self, bus: EventBus) -> None:
        """Subscribe to relevant HUD events on the EventBus."""
        self.bus = bus
        self.state = HudState()
        self.sub: Subscription = bus.subscribe(self.EVENT_TYPES, maxsize=512)
        self._speech_end_by_plan: dict[str, float] = {}

    def close(self) -> None:
        """Unsubscribe from the EventBus."""
        self.bus.unsubscribe(self.sub)

    def drain(self) -> bool:
        """Process all pending events and return True if state changed."""
        changed = False
        while (evt := self.sub.get_nowait()) is not None:
            self._apply(evt)
            changed = True
        return changed

    def _set_status(self, status: str) -> None:
        self.state.status = status
        self.state.status_color = STATUS_COLORS.get(status, "#94a3b8")

    def _apply(self, evt: Event) -> None:
        p = evt.payload
        if evt.type == "audio.listening":
            if not self.state.paused:
                self._set_status("listening")
        elif evt.type == "audio.partial":
            self.state.partial_text = str(p.get("text", ""))
        elif evt.type == "audio.final":
            self.state.partial_text = ""
            self.state.last_heard = str(p.get("text", ""))
            self._set_status("heard")
            self.state.match_log.append(f"Heard: {self.state.last_heard}")
        elif evt.type == "command.created":
            raw = str(p.get("raw_text", ""))
            self.state.parsed_plan = raw
            self.state.queue_items.append(raw)
            self._set_status("queued")
        elif evt.type == "planner.action":
            card = str(p.get("card", ""))
            x, y = p.get("x", 0), p.get("y", 0)
            self._set_status("fired")
            if self.state.queue_items:
                self.state.queue_items.pop(0)
            self.state.match_log.append(f"Fired: {card} -> ({x}, {y})")
        elif evt.type == "command.status":
            st = str(p.get("status", ""))
            if st in ("failed", "expired"):
                self._set_status("failed")
                if self.state.queue_items:
                    self.state.queue_items.pop(0)
                self.state.match_log.append(f"Command {st}")
        elif evt.type == "planner.paused":
            paused = bool(p.get("paused", False))
            self.state.paused = paused
            self._set_status("paused" if paused else "listening")
            self.state.match_log.append("Paused" if paused else "Resumed")
        elif evt.type == "planner.cancelled":
            self.state.queue_items.clear()
            self.state.match_log.append("Queue cancelled")
        elif evt.type == "planner.undone":
            if self.state.queue_items:
                self.state.queue_items.pop()
            self.state.match_log.append("Undid last play")
        elif evt.type == "planner.alias_added":
            self.state.match_log.append(f"Alias: {p.get('alias')} -> {p.get('card')}")
        elif evt.type == "vision.state":
            gs: Optional[GameState] = p.get("state")
            if gs is not None:
                self.state.hand = list(gs.hand)
                self.state.next_card = gs.next_card
                self.state.elixir = float(gs.elixir)
            self.state.slot_confidences = list(p.get("slot_confidences", [0.0] * 4))
            self.state.slot_fallbacks = list(p.get("slot_fallbacks", [False] * 4))
        elif evt.type == "metric.stage":
            plan_id = str(p.get("plan_id", ""))
            stage = str(p.get("stage", ""))
            t_perf = float(p.get("t_perf", evt.t))
            if stage == "speech_end":
                self._speech_end_by_plan[plan_id] = t_perf
            elif stage == "tapped" and plan_id in self._speech_end_by_plan:
                self.state.latency_ms = (t_perf - self._speech_end_by_plan[plan_id]) * 1000.0
        elif evt.type == "system.thread_restarted":
            name = str(p.get("name", "worker"))
            restarts = p.get("restarts", 1)
            self.state.match_log.append(f"[WARNING] Thread '{name}' restarted (#{restarts})")
        elif evt.type in ("warning", "error"):
            msg = str(p.get("message", ""))
            self.state.match_log.append(f"[{evt.type.upper()}] {msg}")


def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by


def _emulator_bounds(calibration: CalibrationData) -> tuple[int, int, int, int]:
    if calibration.window_rect is not None:
        l, t, w, h = calibration.window_rect
        return (int(l), int(t), int(w), int(h))
    xs = [p[0] for p in calibration.arena_corners]
    ys = [p[1] for p in calibration.arena_corners]
    for rect in list(calibration.hand_slots) + [calibration.next_card, calibration.elixir_bar]:
        xs.extend([rect[0], rect[0] + rect[2]])
        ys.extend([rect[1], rect[1] + rect[3]])
    x0, y0 = min(xs), min(ys)
    return (int(x0), int(y0), int(max(xs) - x0), int(max(ys) - y0))


def hud_overlaps_capture_regions(
    hud_rect: tuple[int, int, int, int],
    calibration: CalibrationData,
) -> bool:
    """Return True if hud_rect overlaps the arena or any vision capture region."""
    xs = [p[0] for p in calibration.arena_corners]
    ys = [p[1] for p in calibration.arena_corners]
    arena_rect = (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
    regions: list[tuple[int, int, int, int]] = [arena_rect]
    for r in list(calibration.hand_slots) + [calibration.next_card, calibration.elixir_bar]:
        regions.append((int(r[0]), int(r[1]), int(r[2]), int(r[3])))
    return any(_rects_overlap(hud_rect, reg) for reg in regions)


def compute_hud_position(
    calibration: CalibrationData,
    hud_size: tuple[int, int],
    screen_size: tuple[int, int],
    outside_emulator: bool = True,
    margin: int = 16,
) -> tuple[int, int]:
    """Compute (x, y) placing the HUD outside the emulator bounds when possible."""
    hud_w, hud_h = hud_size
    scr_w, scr_h = screen_size
    if not outside_emulator:
        return (margin, margin)

    ex, ey, ew, _eh = _emulator_bounds(calibration)
    # Prefer right of emulator
    right_x = ex + ew + margin
    if right_x + hud_w <= scr_w:
        return (right_x, max(0, min(ey, scr_h - hud_h)))
    # Otherwise left of emulator
    left_x = ex - hud_w - margin
    if left_x >= 0:
        return (left_x, max(0, min(ey, scr_h - hud_h)))
    # Fallback: top-right corner of screen
    return (max(0, scr_w - hud_w - margin), margin)
