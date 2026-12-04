"""Unit tests for M6 HudState and HudEventAdapter."""

from __future__ import annotations

import pytest

from callout.core.bus import EventBus
from callout.core.models import GameState
from callout.ui.state import STATUS_COLORS, HudEventAdapter


def test_hud_adapter_status_transitions_and_latency() -> None:
    bus = EventBus()
    adapter = HudEventAdapter(bus)

    bus.publish("audio.partial", {"text": "valkyrie"})
    assert adapter.drain() is True
    assert adapter.state.partial_text == "valkyrie"

    bus.publish("audio.final", {"text": "valkyrie center", "confidence": 0.95})
    bus.publish("metric.stage", {"plan_id": "p1", "stage": "speech_end", "t_perf": 10.000})
    bus.publish("command.created", {"plan_id": "p1", "raw_text": "valkyrie center"})
    adapter.drain()
    assert adapter.state.status == "queued"
    assert adapter.state.status_color == STATUS_COLORS["queued"]
    assert adapter.state.queue_items == ["valkyrie center"]

    bus.publish("planner.action", {"play_id": "p1-0", "card": "Valkyrie", "x": 360, "y": 665})
    bus.publish("metric.stage", {"plan_id": "p1", "stage": "tapped", "t_perf": 10.180})
    adapter.drain()
    assert adapter.state.status == "fired"
    assert adapter.state.status_color == STATUS_COLORS["fired"]
    assert adapter.state.queue_items == []
    assert adapter.state.latency_ms == pytest.approx(180.0)


def test_hud_adapter_vision_pause_and_failure() -> None:
    bus = EventBus()
    adapter = HudEventAdapter(bus)

    gs = GameState(
        hand=["Hog Rider", "Valkyrie", "Fireball", "The Log"],
        next_card="Cannon",
        elixir=7.5,
    )
    bus.publish(
        "vision.state",
        {
            "state": gs,
            "slot_confidences": [0.99, 0.95, 0.60, 0.91],
            "slot_fallbacks": [False, False, True, False],
        },
    )
    bus.publish("planner.paused", {"paused": True})
    adapter.drain()

    assert adapter.state.hand == ["Hog Rider", "Valkyrie", "Fireball", "The Log"]
    assert adapter.state.next_card == "Cannon"
    assert adapter.state.elixir == pytest.approx(7.5)
    assert adapter.state.slot_fallbacks[2] is True
    assert adapter.state.paused is True
    assert adapter.state.status == "paused"

    bus.publish("command.status", {"plan_id": "p2", "status": "failed"})
    adapter.drain()
    assert adapter.state.status == "failed"
    assert adapter.state.status_color == STATUS_COLORS["failed"]
    adapter.close()


def test_hud_thread_restart_warning_and_placement() -> None:
    from callout.arena.calibrate import CalibrationData
    from callout.ui.state import compute_hud_position, hud_overlaps_capture_regions

    bus = EventBus()
    adapter = HudEventAdapter(bus)
    bus.publish("system.thread_restarted", {"name": "vision", "restarts": 1})
    adapter.drain()
    assert any("Thread 'vision' restarted" in line for line in adapter.state.match_log)
    adapter.close()

    cal = CalibrationData(
        arena_corners=[[100, 100], [640, 100], [640, 900], [100, 900]],
        hand_slots=[[150, 950, 80, 100]] * 4,
        next_card=[50, 950, 60, 80],
        elixir_bar=[150, 1080, 400, 24],
        screen_size=[1920, 1080],
        window_rect=[80, 40, 600, 1000],
    )
    hx, hy = compute_hud_position(cal, hud_size=(440, 410), screen_size=(1920, 1080), outside_emulator=True)
    assert hx >= 680
    assert hud_overlaps_capture_regions((hx, hy, 440, 410), cal) is False
    assert hud_overlaps_capture_regions((150, 200, 440, 410), cal) is True
