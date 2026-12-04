"""Unit tests for M1 core modules: bus, settings, metrics, db, supervisor."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time

import pytest

from callout.core.bus import EventBus
from callout.core.metrics import LatencyTracker, percentile
from callout.core.models import Action, Event, GameState, Plan, Play
from callout.core.settings import DEFAULT_DECK, Settings, load_settings
from callout.data.db import Database, DbEventLogger
from callout.main import ThreadSupervisor


def test_event_bus_pub_sub_and_filtering() -> None:
    bus = EventBus()
    sub_all = bus.subscribe()
    sub_cmd = bus.subscribe(event_types=["command.created"])

    bus.publish("command.created", {"plan_id": "p1"})
    bus.publish("vision.frame", {"elixir": 5.0})

    e1 = sub_all.get_nowait()
    e2 = sub_all.get_nowait()
    assert e1 is not None and e1.type == "command.created"
    assert e2 is not None and e2.type == "vision.frame"
    assert sub_all.get_nowait() is None

    c1 = sub_cmd.get_nowait()
    assert c1 is not None and c1.payload["plan_id"] == "p1"
    assert sub_cmd.get_nowait() is None


def test_event_bus_never_blocks_when_queue_full() -> None:
    bus = EventBus()
    sub = bus.subscribe(maxsize=2)

    bus.publish("tick", {"i": 1})
    bus.publish("tick", {"i": 2})
    bus.publish("tick", {"i": 3})

    assert sub.dropped == 1
    first = sub.get_nowait()
    second = sub.get_nowait()
    assert first is not None and first.payload["i"] == 2
    assert second is not None and second.payload["i"] == 3


def test_settings_load_default_and_override(tmp_path: Path) -> None:
    default_cfg = load_settings(tmp_path / "missing.json")
    assert default_cfg == Settings()
    assert len(default_cfg.deck) == 8
    assert default_cfg.deck == DEFAULT_DECK

    custom_path = tmp_path / "settings.json"
    custom_path.write_text(
        json.dumps({"executor_backend": "scrcpy", "veto_window_ms": 500}),
        encoding="utf-8",
    )
    loaded = load_settings(custom_path)
    assert loaded.executor_backend == "scrcpy"
    assert loaded.veto_window_ms == 500
    assert loaded.vision_hz == 30


def test_latency_tracker_and_percentile() -> None:
    bus = EventBus()
    sub = bus.subscribe(["metric.stage"])
    tracker = LatencyTracker(bus=bus)

    tracker.stamp("plan-1", "speech_end", t_perf=10.000)
    tracker.stamp("plan-1", "stt_final", t_perf=10.120)
    tracker.stamp("plan-1", "parsed", t_perf=10.130)
    tracker.stamp("plan-1", "checked", t_perf=10.150)
    tracker.stamp("plan-1", "tapped", t_perf=10.250)

    summary = tracker.summarize("plan-1")
    assert summary.total_ms == pytest.approx(250.0)
    assert summary.stages_ms["speech_end->stt_final"] == pytest.approx(120.0)
    assert summary.stages_ms["stt_final->parsed"] == pytest.approx(10.0)
    assert summary.stages_ms["checked->tapped"] == pytest.approx(100.0)

    events = [sub.get_nowait() for _ in range(5)]
    assert all(e is not None for e in events)

    assert percentile([], 50) is None
    assert percentile([100.0, 200.0, 300.0, 400.0], 50) == pytest.approx(250.0)
    assert percentile([100.0, 200.0, 300.0, 400.0], 95) == pytest.approx(385.0)


def test_database_and_db_event_logger(tmp_path: Path) -> None:
    db_file = tmp_path / "test.db"
    db = Database(db_file)
    bus = EventBus()
    match_id = db.start_match(deck=DEFAULT_DECK, notes="unit test")

    logger = DbEventLogger(bus=bus, db=db, match_id=match_id)
    logger.start()

    bus.publish(
        "command.created",
        {
            "plan_id": "p-42",
            "raw_text": "hog right bridge",
            "plan_json": "[]",
            "confidence": 0.91,
            "status": "parsed",
        },
    )
    bus.publish("metric.stage", {"plan_id": "p-42", "stage": "speech_end", "t_perf": 1.0})
    bus.publish(
        "metric.stage",
        {"plan_id": "p-42", "stage": "tapped", "t_perf": 1.2, "delta_ms": 200.0},
    )
    bus.publish("command.status", {"plan_id": "p-42", "status": "done"})
    bus.publish("error", {"source": "test", "message": "minor warning"})

    logger.stop(timeout=2.0)
    db.end_match(match_id)

    cmds = db.get_recent_commands()
    assert len(cmds) == 1
    assert cmds[0]["plan_id"] == "p-42"
    assert cmds[0]["status"] == "done"

    latencies = db.get_stage_latencies("p-42")
    assert len(latencies) == 2
    assert latencies[1]["delta_ms"] == pytest.approx(200.0)
    db.close()


def test_thread_supervisor_restarts_crashed_worker() -> None:
    bus = EventBus()
    sub = bus.subscribe(["system.thread_restarted"])
    attempts = 0
    done_event = threading.Event()

    def flaky_worker(stop_event: threading.Event) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("boom")
        done_event.set()
        while not stop_event.is_set():
            time.sleep(0.02)

    sup = ThreadSupervisor(bus=bus, max_restarts=2, check_interval=0.05)
    sup.register("flaky", flaky_worker)
    sup.start()

    assert done_event.wait(timeout=2.0)
    sup.stop(timeout=2.0)

    restart_evt = sub.get_nowait()
    assert restart_evt is not None
    assert restart_evt.payload["name"] == "flaky"
    assert attempts >= 2


def test_dataclasses_instantiate_cleanly() -> None:
    play = Play(card="Valkyrie", zone="center")
    plan = Plan(id="1", plays=[play], raw_text="valkyrie center", confidence=0.95, t_speech_end=1.0)
    state = GameState(hand=["Valkyrie", None, None, None], next_card="Fireball", elixir=5.0)
    action = Action(slot=0, x=500, y=400, play_id=plan.id)
    evt = Event(type="test", payload={"ok": True})
    assert state.elixir == 5.0
    assert action.slot == 0
    assert evt.type == "test"
