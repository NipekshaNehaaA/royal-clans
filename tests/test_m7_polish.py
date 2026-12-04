"""Unit tests for M7 polish: alias persistence, audio feedback, and latency_report."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from callout.arena.calibrate import CalibrationData
from callout.arena.zones import ZoneMapper
from callout.audio.feedback import AudioFeedback
from callout.control.pc_emulator import PcEmulatorExecutor
from callout.core.bus import EventBus
from callout.core.models import Event
from callout.core.planner import Planner
from callout.data.db import Database
from callout.nlp.aliases import AliasRegistry
from callout.nlp.parser import CommandParser
from tools.latency_report import compute_report, format_report


def test_voice_added_alias_persists_to_disk(tmp_path: Path) -> None:
    alias_file = tmp_path / "aliases.json"
    alias_file.write_text(
        json.dumps({"cards": {"skeleton army": "Skeleton Army"}, "zones": {"center": "center"}}),
        encoding="utf-8",
    )
    cal = CalibrationData(
        arena_corners=[[100, 100], [640, 100], [640, 1060], [100, 1060]],
        hand_slots=[[150, 1100, 80, 100]] * 4,
        next_card=[50, 1120, 60, 80],
        elixir_bar=[150, 1220, 400, 24],
        screen_size=[720, 1280],
    )
    bus = EventBus()
    reg = AliasRegistry.load(alias_file)
    planner = Planner(
        bus=bus,
        parser=CommandParser(aliases=reg),
        mapper=ZoneMapper(cal.arena_corners),
        executor=PcEmulatorExecutor(calibration=cal, dry_run=True),
    )

    planner.submit_text("call Skeleton Army bony bois")
    reloaded = AliasRegistry.load(alias_file)
    assert reloaded.resolve_card("bony bois") == "Skeleton Army"


def test_audio_feedback_beeps() -> None:
    bus = EventBus()
    tones: list[tuple[int, int]] = []
    fb = AudioFeedback(bus=bus, enabled=True, beep_fn=lambda f, d: tones.append((f, d)))

    fb.handle_event(Event(type="planner.action", payload={"card": "Valkyrie"}))
    fb.handle_event(Event(type="warning", payload={"message": "warn"}))
    fb.handle_event(Event(type="command.status", payload={"status": "failed"}))

    assert len(tones) == 3
    assert tones[0][0] == 880
    assert tones[1][0] == 280
    assert tones[2][0] == 330


def test_latency_report_computation_and_formatting(tmp_path: Path) -> None:
    db_file = tmp_path / "match.db"
    db = Database(db_file)
    db.log_command("p1", "valkyrie center", status="done", confidence=0.95)
    db.log_command("p2", "fireball right bridge", status="done", confidence=0.92)
    db.log_command("p3", "hog center", status="failed", confidence=0.60)

    db.log_stage_latency("p1", "speech_end", 1.000)
    db.log_stage_latency("p1", "tapped", 1.150, delta_ms=150.0)
    db.log_stage_latency("p2", "speech_end", 2.000)
    db.log_stage_latency("p2", "tapped", 2.250, delta_ms=250.0)
    db.close()

    report = compute_report(db_file)
    assert report.commands_issued == 3
    assert report.succeeded == 2
    assert report.failed == 1
    assert report.success_rate == pytest.approx(2.0 / 3.0)
    assert report.avg_ms == pytest.approx(200.0)
    assert report.p50_ms == pytest.approx(200.0)
    assert report.p95_ms == pytest.approx(245.0)

    text = format_report(report)
    assert "CallOut Post-Match Report" in text
    assert "66.7%" in text
    assert "Latency histogram" in text


def test_smoke_test_harness_and_latency_report(tmp_path: Path) -> None:
    import numpy as np
    from callout.core.smoke import format_smoke_report, run_smoke_test

    cal = CalibrationData(
        arena_corners=[[100, 100], [640, 100], [640, 1060], [100, 1060]],
        hand_slots=[
            [150, 1100, 80, 100],
            [250, 1100, 80, 100],
            [350, 1100, 80, 100],
            [450, 1100, 80, 100],
        ],
        next_card=[50, 1120, 60, 80],
        elixir_bar=[150, 1220, 400, 24],
        screen_size=[720, 1280],
    )
    frame = np.zeros((1280, 720, 3), dtype=np.uint8)
    db_file = tmp_path / "smoke.db"
    res = run_smoke_test(
        calibration=cal,
        db_path=db_file,
        dry_run=True,
        frame_bgr=frame,
        fake_hand=True,
    )
    assert res.passed is True
    assert res.taps_fired == 2
    assert res.total_ms is not None and res.total_ms < 450.0
    assert "Overall: PASS" in format_smoke_report(res)

    rep = compute_report(db_file)
    assert rep.commands_issued == 1
    assert rep.p50_ms is not None
