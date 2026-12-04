"""5-stage live smoke test harness (`python -m callout smoke-test`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Optional

import numpy as np

from callout.arena.calibrate import CalibrationData
from callout.arena.zones import ZoneMapper
from callout.audio.pipeline import AudioPipeline
from callout.control.executor import create_executor
from callout.core.bus import EventBus
from callout.core.elixir_model import ElixirModel
from callout.core.models import GameState
from callout.core.planner import Planner
from callout.core.settings import Settings, load_settings
from callout.data.db import Database, DbEventLogger
from callout.nlp.parser import CommandParser
from callout.vision.capture import ScreenCapture
from callout.vision.state import VisionPipeline


SMOKE_COMMAND = "valkyrie center then fireball right bridge"


@dataclass(slots=True)
class SmokeTestReport:
    """Result of the 5-stage smoke test."""

    passed: bool
    stages: dict[str, bool]
    taps_fired: int
    total_ms: Optional[float]
    stages_ms: dict[str, float]
    error: Optional[str] = None


def run_smoke_test(
    calibration: CalibrationData,
    settings: Optional[Settings] = None,
    db_path: str | Path = ":memory:",
    dry_run: bool = True,
    frame_bgr: Optional[np.ndarray] = None,
    fake_hand: bool = False,
) -> SmokeTestReport:
    """Execute the 5-stage smoke sequence and return stage-by-stage results."""
    cfg = settings or load_settings()
    stages = {
        "capture": False,
        "vision": False,
        "parse": False,
        "execute": False,
        "log": False,
    }

    bus = EventBus()
    db = Database(db_path)
    match_id = db.start_match(deck=cfg.deck, notes="smoke-test")
    db_logger = DbEventLogger(bus=bus, db=db, match_id=match_id)
    db_logger.start()

    try:
        # 1. Capture one frame via mss (or use provided synthetic frame)
        if frame_bgr is None:
            cap = ScreenCapture()
            try:
                frame = cap.grab()
            finally:
                cap.close()
        else:
            frame = frame_bgr
        stages["capture"] = frame is not None and frame.size > 0

        # 2. Read hand + elixir
        vision = VisionPipeline(calibration=calibration, deck=cfg.deck, bus=bus)
        state = vision.process_frame(frame)
        stages["vision"] = True

        if fake_hand:
            state = GameState(
                hand=["Valkyrie", "Fireball", "The Log", "Cannon"],
                next_card="Hog Rider",
                elixir=9.0,
                elixir_confidence=1.0,
                t_frame=time.perf_counter(),
            )

        # 3. Parse "valkyrie center then fireball right bridge" from typed text
        executor = create_executor(cfg.executor_backend, calibration=calibration, dry_run=dry_run)
        planner = Planner(
            bus=bus,
            parser=CommandParser(),
            mapper=ZoneMapper(calibration.arena_corners),
            executor=executor,
            elixir_model=ElixirModel(initial_elixir=state.elixir if fake_hand else 9.0),
        )
        planner.update_game_state(state)
        audio = AudioPipeline(bus=bus, planner=planner)
        parsed = audio.submit_typed(SMOKE_COMMAND)
        if not parsed.ok or parsed.plan is None:
            return SmokeTestReport(
                passed=False,
                stages=stages,
                taps_fired=0,
                total_ms=None,
                stages_ms={},
                error=parsed.error or "Parse failed",
            )
        stages["parse"] = True

        # 4. Execute the two taps
        actions = []
        actions.extend(planner.step())
        actions.extend(planner.step())
        stages["execute"] = len(actions) == 2

        # 5. Log latency
        summary = planner.tracker.summarize(parsed.plan.id)
        db_logger.stop(timeout=2.0)
        db.end_match(match_id)
        lat_rows = db.get_stage_latencies(parsed.plan.id)
        stages["log"] = len(lat_rows) >= 2 and summary.total_ms is not None

        passed = all(stages.values())
        return SmokeTestReport(
            passed=passed,
            stages=stages,
            taps_fired=len(actions),
            total_ms=summary.total_ms,
            stages_ms=summary.stages_ms,
        )
    except Exception as exc:
        db_logger.stop(timeout=1.0)
        return SmokeTestReport(
            passed=False,
            stages=stages,
            taps_fired=0,
            total_ms=None,
            stages_ms={},
            error=str(exc),
        )
    finally:
        db.close()


def format_smoke_report(report: SmokeTestReport) -> str:
    """Format a SmokeTestReport for console output."""
    lines = ["=== CallOut Smoke Test ==="]
    for name, ok in report.stages.items():
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    lines.append(f"Taps fired: {report.taps_fired}/2")
    if report.stages_ms:
        for k, v in report.stages_ms.items():
            lines.append(f"  {k}: {v:.2f} ms")
    if report.total_ms is not None:
        lines.append(f"Total latency: {report.total_ms:.2f} ms")
    if report.error:
        lines.append(f"Error: {report.error}")
    lines.append(f"Overall: {'PASS' if report.passed else 'FAIL'}")
    return "\n".join(lines)
