"""CallOut entry point and thread supervisor."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path
import threading
import time
from typing import Callable, Optional

from callout.arena.calibrate import (
    DEFAULT_CALIBRATION_PATH,
    check_resolution_drift,
    check_window_drift,
    get_emulator_window_rect,
    load_calibration,
    run_interactive_calibration,
    verify_calibration,
)
from callout.arena.zones import DEFAULT_ZONES, ZoneMapper
from callout.control.executor import create_executor
from callout.core.bus import EventBus
from callout.core.metrics import LatencyTracker
from callout.core.settings import load_settings
from callout.data.db import Database, DbEventLogger


logger = logging.getLogger("callout")


@dataclass
class _ManagedWorker:
    name: str
    target: Callable[[threading.Event], None]
    stop_event: threading.Event
    thread: Optional[threading.Thread] = None
    restarts: int = 0


class ThreadSupervisor:
    """Supervises worker threads and restarts them on unexpected crashes."""

    def __init__(
        self,
        bus: EventBus,
        max_restarts: int = 5,
        check_interval: float = 0.25,
    ) -> None:
        """Initialize supervisor with an EventBus and restart policy."""
        self._bus = bus
        self._max_restarts = max_restarts
        self._check_interval = check_interval
        self._workers: list[_ManagedWorker] = []
        self._stop_event = threading.Event()
        self._monitor_thread: Optional[threading.Thread] = None

    def register(
        self,
        name: str,
        target: Callable[[threading.Event], None],
    ) -> None:
        """Register a worker callable that accepts a stop_event."""
        self._workers.append(
            _ManagedWorker(name=name, target=target, stop_event=threading.Event())
        )

    def start(self) -> None:
        """Start all registered workers and the supervisor monitor loop."""
        self._stop_event.clear()
        for worker in self._workers:
            self._spawn(worker)
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            name="ThreadSupervisor",
            daemon=True,
        )
        self._monitor_thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the monitor and all managed worker threads."""
        self._stop_event.set()
        for worker in self._workers:
            worker.stop_event.set()
        for worker in self._workers:
            if worker.thread is not None:
                worker.thread.join(timeout=timeout)
        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=timeout)

    def _spawn(self, worker: _ManagedWorker) -> None:
        def _runner() -> None:
            try:
                worker.target(worker.stop_event)
            except Exception as exc:
                logger.exception("Worker %s crashed: %s", worker.name, exc)
                self._bus.publish(
                    "error",
                    {
                        "source": worker.name,
                        "message": f"Worker crashed: {exc}",
                        "details": repr(exc),
                    },
                )

        t = threading.Thread(target=_runner, name=worker.name, daemon=True)
        worker.thread = t
        t.start()

    def _monitor_loop(self) -> None:
        while not self._stop_event.is_set():
            for worker in self._workers:
                if worker.stop_event.is_set():
                    continue
                if worker.thread is not None and not worker.thread.is_alive():
                    if worker.restarts < self._max_restarts:
                        worker.restarts += 1
                        logger.warning(
                            "Restarting worker %s (attempt %d/%d)",
                            worker.name,
                            worker.restarts,
                            self._max_restarts,
                        )
                        self._bus.publish(
                            "system.thread_restarted",
                            {"name": worker.name, "restarts": worker.restarts},
                        )
                        self._spawn(worker)
            time.sleep(self._check_interval)


def run_verify_calibration_cli(
    calibration_path: Optional[Path],
    out_path: Path,
    image_path: Optional[Path],
) -> int:
    """Save a PNG with the calibrated grid, slots, and elixir box drawn on a screenshot."""
    import cv2

    cal = load_calibration(calibration_path)
    frame = cv2.imread(str(image_path)) if image_path is not None else None
    saved = verify_calibration(cal, out_path=out_path, frame_bgr=frame)
    print(f"Saved calibration verification image to {saved}")
    return 0


def run_tap_all_zones_cli(
    calibration_path: Optional[Path],
    delay_s: float,
    is_spell: bool,
    dry_run: bool,
) -> int:
    """Tap every named arena zone sequentially with a pause and log pixel coordinates."""
    settings = load_settings()
    cal = load_calibration(calibration_path)
    executor = create_executor(settings.executor_backend, calibration=cal, dry_run=dry_run)
    emu = get_emulator_window_rect(cal.window_title)
    if emu is not None:
        win_warn = check_window_drift(cal, emu[1])
        if win_warn:
            print(f"WARNING: {win_warn}")

    mapper = ZoneMapper(cal.arena_corners)
    zones = list(DEFAULT_ZONES.keys())
    for idx, zone_name in enumerate(zones):
        px, py = mapper.zone_to_pixel(zone_name, is_spell=is_spell)
        executor.tap(px, py)
        print(f"[{idx + 1}/{len(zones)}] {zone_name} -> ({px}, {py})")
        if delay_s > 0 and idx < len(zones) - 1:
            time.sleep(delay_s)
    return 0


def run_capture_templates_cli(
    calibration_path: Optional[Path],
    out_dir: Optional[Path],
) -> int:
    """Capture affordable and dimmed card templates for the configured deck."""
    from callout.training.capture_templates import (
        DEFAULT_TEMPLATES_DIR,
        run_capture_templates,
    )

    settings = load_settings()
    cal = load_calibration(calibration_path)
    target_dir = out_dir or DEFAULT_TEMPLATES_DIR
    saved = run_capture_templates(cal, settings.deck, templates_dir=target_dir)
    print(f"Captured {len(saved)} template images in {target_dir}")
    return 0


def run_bringup_cli(
    resume: bool,
    only: Optional[str],
    report_dir: Path,
    calibration_path: Optional[Path],
) -> int:
    """Run the guided desktop bring-up runner and print the summary."""
    from callout.core.bringup import BringupRunner, format_bringup_markdown

    runner = BringupRunner(
        report_dir=report_dir,
        cal_path=calibration_path or DEFAULT_CALIBRATION_PATH,
    )
    outcomes = runner.run(resume=resume, only=only)
    print("\n" + format_bringup_markdown(outcomes))
    return 1 if any(o.status == "FAIL" for o in outcomes) else 0


def run_smoke_test_cli(
    calibration_path: Optional[Path],
    db_path: Optional[Path],
    dry_run: bool,
    fake_hand: bool,
) -> int:
    """Run the 5-stage smoke test and print stage-by-stage latency summary."""
    from callout.core.smoke import format_smoke_report, run_smoke_test

    settings = load_settings()
    cal = load_calibration(calibration_path)
    report = run_smoke_test(
        calibration=cal,
        settings=settings,
        db_path=db_path or settings.db_path,
        dry_run=dry_run,
        fake_hand=fake_hand,
    )
    print(format_smoke_report(report))
    return 0 if report.passed else 1


def run_cache_models_cli(skip_whisper: bool, skip_silero: bool) -> int:
    """Download/cache Whisper tiny.en and Silero VAD for offline use."""
    from callout.audio.cache_models import cache_all

    res = cache_all(skip_whisper=skip_whisper, skip_silero=skip_silero)
    for name, ok in res.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return 0 if all(res.values()) else 1


def run_check_grammar_cli() -> int:
    """Load the Vosk model and print a lexicon table plus dropped-word summary."""
    from callout.audio.stt_vosk import (
        VoskRecognizer,
        format_grammar_table,
        inspect_grammar_lexicon,
    )

    rec = VoskRecognizer()
    if not rec.available:
        print("Vosk model not available; cannot check lexicon.")
        return 1
    rows = inspect_grammar_lexicon(model=rec._model)
    print(format_grammar_table(rows))
    return 0


def run_doctor_cli(calibration_path: Optional[Path]) -> int:
    """Run preflight checks and return 0 if no FAIL, else 1."""
    from callout.core.doctor import format_doctor_report, run_doctor

    cal_path = calibration_path or DEFAULT_CALIBRATION_PATH
    results = run_doctor(cal_path=cal_path)
    print(format_doctor_report(results))
    return 1 if any(r.status == "FAIL" for r in results) else 0


def run_smoke() -> int:
    """Run an M1 smoke check: settings, bus, metrics, and SQLite logger."""
    settings = load_settings()
    logging.basicConfig(level=getattr(logging, settings.log_level, logging.INFO))

    bus = EventBus()
    db = Database(":memory:")
    match_id = db.start_match(deck=settings.deck, notes="M1 smoke check")
    db_logger = DbEventLogger(bus=bus, db=db, match_id=match_id)
    db_logger.start()

    tracker = LatencyTracker(bus=bus)
    plan_id = "smoke-plan-1"
    bus.publish(
        "command.created",
        {
            "plan_id": plan_id,
            "raw_text": "valkyrie center",
            "confidence": 0.98,
            "status": "parsed",
        },
    )
    tracker.stamp(plan_id, "speech_end")
    tracker.stamp(plan_id, "stt_final")
    tracker.stamp(plan_id, "parsed")
    tracker.stamp(plan_id, "checked")
    tracker.stamp(plan_id, "tapped")
    bus.publish("command.status", {"plan_id": plan_id, "status": "done"})

    summary = tracker.summarize(plan_id)
    db_logger.stop()
    db.end_match(match_id)

    commands = db.get_recent_commands(limit=5)
    latencies = db.get_stage_latencies(plan_id)
    db.close()

    print(
        f"M1 smoke OK | deck={len(settings.deck)} cards | "
        f"commands_logged={len(commands)} | stages_logged={len(latencies)} | "
        f"total_ms={summary.total_ms:.3f}"
    )
    return 0


def run_calibrate(output: Optional[Path], window_title: str) -> int:
    """Run interactive calibration and save calibration.json."""
    target = output or DEFAULT_CALIBRATION_PATH
    data = run_interactive_calibration(output_path=target, window_title=window_title)
    print(
        f"Saved calibration to {target} "
        f"(screen={data.screen_size[0]}x{data.screen_size[1]})"
    )
    return 0


def run_tap(
    zone: str,
    slot: Optional[int],
    is_spell: bool,
    dry_run: bool,
    calibration_path: Optional[Path],
) -> int:
    """Map an arena zone to pixels and tap it via the configured executor."""
    settings = load_settings()
    cal = load_calibration(calibration_path)
    executor = create_executor(
        settings.executor_backend,
        calibration=cal,
        dry_run=dry_run,
    )
    drift_warn = check_resolution_drift(cal, executor.screen_size())
    if drift_warn:
        print(f"WARNING: {drift_warn}")
    emu = get_emulator_window_rect(cal.window_title)
    if emu is not None:
        win_warn = check_window_drift(cal, emu[1])
        if win_warn:
            print(f"WARNING: {win_warn}")

    mapper = ZoneMapper(cal.arena_corners)
    px, py = mapper.zone_to_pixel(zone, is_spell=is_spell)

    if slot is not None:
        executor.select_card(slot)
        time.sleep(0.05)
    executor.tap(px, py)
    print(f"Tapped zone={zone} at ({px}, {py})" + (f" [slot={slot}]" if slot is not None else ""))
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point for CallOut."""
    parser = argparse.ArgumentParser(prog="callout", description="CallOut player-assist")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run M1 smoke check (bus, settings, metrics, SQLite logger).",
    )
    subparsers = parser.add_subparsers(dest="command")

    cal_parser = subparsers.add_parser("calibrate", help="Interactive arena & HUD calibration")
    cal_parser.add_argument("--output", type=Path, default=None, help="Output calibration JSON path")
    cal_parser.add_argument("--window-title", type=str, default="", help="Optional emulator window title")

    tap_parser = subparsers.add_parser("tap", help="Tap a named arena zone")
    tap_parser.add_argument("zone", type=str, help="Zone name (e.g. center, left_bridge)")
    tap_parser.add_argument("--slot", type=int, default=None, help="Optional hand slot 0..3 to select first")
    tap_parser.add_argument("--spell", action="store_true", help="Allow targeting enemy half")
    tap_parser.add_argument("--dry-run", action="store_true", help="Log tap without moving mouse")
    tap_parser.add_argument("--calibration", type=Path, default=None, help="Calibration JSON path")

    dbg_parser = subparsers.add_parser("vision-debug", help="Show live vision detection debug window")
    dbg_parser.add_argument("--calibration", type=Path, default=None, help="Calibration JSON path")
    dbg_parser.add_argument("--templates", type=str, default=None, help="Optional template directory")

    typed_parser = subparsers.add_parser("typed", help="Interactive typed command loop (M5 fallback)")
    typed_parser.add_argument("--calibration", type=Path, default=None, help="Calibration JSON path")
    typed_parser.add_argument("--dry-run", action="store_true", help="Log taps without moving mouse")

    hud_parser = subparsers.add_parser("hud", help="Launch PyQt6 HUD overlay")
    hud_parser.add_argument("--calibration", type=Path, default=None, help="Calibration JSON path")
    hud_parser.add_argument("--dry-run", action="store_true", help="Log taps without moving mouse")

    run_parser = subparsers.add_parser("run", help="Run full multi-threaded CallOut assistant")
    run_parser.add_argument("--calibration", type=Path, default=None, help="Calibration JSON path")
    run_parser.add_argument("--dry-run", action="store_true", help="Log taps without moving mouse")
    run_parser.add_argument("--no-hud", action="store_true", help="Run without PyQt6 HUD")
    run_parser.add_argument("--ptt", action="store_true", help="Enable F9 push-to-talk")
    run_parser.add_argument("--no-beeps", action="store_true", help="Disable audio feedback beeps")

    doc_parser = subparsers.add_parser("doctor", help="Run preflight environment checks")
    doc_parser.add_argument("--calibration", type=Path, default=None, help="Calibration JSON path")

    ver_parser = subparsers.add_parser("verify-calibration", help="Render calibration overlay to PNG")
    ver_parser.add_argument("--calibration", type=Path, default=None, help="Calibration JSON path")
    ver_parser.add_argument("--out", type=Path, default=Path("calibration_verify.png"), help="Output PNG")
    ver_parser.add_argument("--image", type=Path, default=None, help="Optional input image instead of live capture")

    tap_all_parser = subparsers.add_parser("tap-all-zones", help="Tap every named zone with a 1s pause")
    tap_all_parser.add_argument("--calibration", type=Path, default=None, help="Calibration JSON path")
    tap_all_parser.add_argument("--delay", type=float, default=1.0, help="Pause between taps in seconds")
    tap_all_parser.add_argument("--spell", action="store_true", help="Allow enemy-half targets")
    tap_all_parser.add_argument("--dry-run", action="store_true", help="Log taps without moving mouse")

    cap_tmpl_parser = subparsers.add_parser(
        "capture-templates",
        help="Capture affordable and dimmed templates for each deck card",
    )
    cap_tmpl_parser.add_argument("--calibration", type=Path, default=None, help="Calibration JSON path")
    cap_tmpl_parser.add_argument("--out", type=Path, default=None, help="Templates output directory")

    subparsers.add_parser("check-grammar", help="List grammar words missing from the Vosk lexicon")

    cache_parser = subparsers.add_parser("cache-models", help="Download/cache Whisper tiny.en and Silero VAD")
    cache_parser.add_argument("--skip-whisper", action="store_true", help="Skip Whisper tiny.en")
    cache_parser.add_argument("--skip-silero", action="store_true", help="Skip Silero VAD")

    smoke_parser = subparsers.add_parser("smoke-test", help="Run 5-stage live smoke test harness")
    smoke_parser.add_argument("--calibration", type=Path, default=None, help="Calibration JSON path")
    smoke_parser.add_argument("--db", type=Path, default=None, help="SQLite DB path")
    smoke_parser.add_argument("--dry-run", action="store_true", help="Log taps without moving mouse")
    smoke_parser.add_argument("--fake-hand", action="store_true", help="Seed Valkyrie+Fireball hand if outside match")

    bringup_parser = subparsers.add_parser("bringup", help="Guided interactive desktop bring-up runner")
    bringup_parser.add_argument("--resume", action="store_true", help="Resume from last unfinished check")
    bringup_parser.add_argument("--only", type=str, default=None, help="Run a single check by id or number")
    bringup_parser.add_argument("--report-dir", type=Path, default=Path("."), help="Output directory for reports")
    bringup_parser.add_argument("--calibration", type=Path, default=None, help="Calibration JSON path")

    args = parser.parse_args(argv)
    if args.smoke:
        return run_smoke()
    if args.command == "doctor":
        return run_doctor_cli(args.calibration)
    if args.command == "verify-calibration":
        return run_verify_calibration_cli(args.calibration, args.out, args.image)
    if args.command == "tap-all-zones":
        return run_tap_all_zones_cli(args.calibration, args.delay, args.spell, args.dry_run)
    if args.command == "capture-templates":
        return run_capture_templates_cli(args.calibration, args.out)
    if args.command == "check-grammar":
        return run_check_grammar_cli()
    if args.command == "cache-models":
        return run_cache_models_cli(args.skip_whisper, args.skip_silero)
    if args.command == "smoke-test":
        return run_smoke_test_cli(args.calibration, args.db, args.dry_run, args.fake_hand)
    if args.command == "bringup":
        return run_bringup_cli(args.resume, args.only, args.report_dir, args.calibration)
    if args.command == "calibrate":
        return run_calibrate(args.output, args.window_title)
    if args.command == "tap":
        return run_tap(
            zone=args.zone,
            slot=args.slot,
            is_spell=args.spell,
            dry_run=args.dry_run,
            calibration_path=args.calibration,
        )
    if args.command == "vision-debug":
        from callout.vision.state import run_debug_window

        settings = load_settings()
        cal = load_calibration(args.calibration)
        run_debug_window(calibration=cal, deck=settings.deck, templates_dir=args.templates)
        return 0
    if args.command == "typed":
        return run_typed_cli(args.calibration, args.dry_run)
    if args.command == "hud":
        return run_hud_cli(args.calibration, args.dry_run)
    if args.command == "run":
        return run_full(
            calibration_path=args.calibration,
            dry_run=args.dry_run,
            no_hud=args.no_hud,
            ptt_enabled=args.ptt,
            beeps=not args.no_beeps,
        )
    parser.print_help()
    return 0


def run_full(
    calibration_path: Optional[Path],
    dry_run: bool,
    no_hud: bool,
    ptt_enabled: bool,
    beeps: bool,
) -> int:
    """Run all CallOut threads (Vision, Audio, Planner, Logger, Feedback, HUD)."""
    from callout.audio.feedback import AudioFeedback
    from callout.audio.pipeline import AudioPipeline
    from callout.core.planner import Planner
    from callout.input.hotkeys import PushToTalk
    from callout.nlp.parser import CommandParser
    from callout.vision.state import VisionPipeline

    settings = load_settings()
    logging.basicConfig(level=getattr(logging, settings.log_level, logging.INFO))
    cal = load_calibration(calibration_path)

    bus = EventBus()
    db = Database(settings.db_path)
    match_id = db.start_match(deck=settings.deck, notes="live")
    db_logger = DbEventLogger(bus=bus, db=db, match_id=match_id)
    db_logger.start()

    executor = create_executor(settings.executor_backend, calibration=cal, dry_run=dry_run)
    drift = check_resolution_drift(cal, executor.screen_size())
    if drift:
        bus.publish("warning", {"source": "calibration", "message": drift})
    emu = get_emulator_window_rect(cal.window_title)
    if emu is not None:
        win_drift = check_window_drift(cal, emu[1])
        if win_drift:
            logger.warning(win_drift)
            bus.publish("warning", {"source": "calibration", "message": win_drift})

    parser = CommandParser(
        single_word_min_stt_confidence=settings.single_word_min_stt_confidence
    )
    planner = Planner(
        bus=bus,
        parser=parser,
        mapper=ZoneMapper(cal.arena_corners),
        executor=executor,
        veto_window_ms=settings.veto_window_ms,
        queue_expiry_s=settings.queue_expiry_s,
    )
    vision = VisionPipeline(
        calibration=cal,
        deck=settings.deck,
        bus=bus,
        hz=settings.vision_hz,
    )
    audio = AudioPipeline(
        bus=bus,
        planner=planner,
        ptt=PushToTalk(enabled=ptt_enabled),
    )
    planner.lexicon_checker = audio.vosk.is_in_lexicon
    feedback = AudioFeedback(bus=bus, enabled=beeps)
    feedback.start()

    vision_sub = bus.subscribe(["vision.state"], maxsize=32)

    def _planner_loop(stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            while (evt := vision_sub.get_nowait()) is not None:
                gs = evt.payload.get("state")
                if gs is not None:
                    planner.update_game_state(gs)
            planner.step()
            time.sleep(0.015)

    supervisor = ThreadSupervisor(bus=bus)
    supervisor.register("vision", vision.run_loop)
    supervisor.register("audio", audio.run_loop)
    supervisor.register("planner", _planner_loop)
    supervisor.start()

    try:
        if no_hud:
            print("CallOut running headless. Press Ctrl+C to stop.")
            while True:
                time.sleep(0.25)
        else:
            from callout.ui.hud import run_hud

            return run_hud(
                bus=bus,
                calibration=cal,
                aliases=parser.aliases,
                on_submit_typed=lambda text: audio.submit_typed(text),
                on_toggle_pause=lambda: planner.submit_text("resume" if planner.paused else "pause"),
                on_ptt_press=lambda: audio.ptt.set_active(True),
                on_ptt_release=lambda: audio.ptt.set_active(False),
                outside_emulator=settings.hud_outside_emulator,
            )
    except KeyboardInterrupt:
        return 0
    finally:
        supervisor.stop()
        bus.unsubscribe(vision_sub)
        feedback.stop()
        db_logger.stop()
        db.end_match(match_id)
        db.close()


def run_hud_cli(calibration_path: Optional[Path], dry_run: bool) -> int:
    """Launch the CallOut HUD wired to Planner, Vision, and Audio."""
    from callout.audio.pipeline import AudioPipeline
    from callout.core.models import GameState
    from callout.core.planner import Planner
    from callout.nlp.parser import CommandParser
    from callout.ui.hud import run_hud

    settings = load_settings()
    cal = load_calibration(calibration_path)
    bus = EventBus()
    parser = CommandParser(
        single_word_min_stt_confidence=settings.single_word_min_stt_confidence
    )
    executor = create_executor(settings.executor_backend, calibration=cal, dry_run=dry_run)
    planner = Planner(
        bus=bus,
        parser=parser,
        mapper=ZoneMapper(cal.arena_corners),
        executor=executor,
    )
    planner.update_game_state(
        GameState(hand=settings.deck[:4], next_card=settings.deck[4], elixir=10.0)
    )
    pipeline = AudioPipeline(bus=bus, planner=planner)

    def _submit_typed(text: str) -> None:
        pipeline.submit_typed(text)
        planner.step()

    def _toggle_pause() -> None:
        planner.submit_text("resume" if planner.paused else "pause")

    return run_hud(
        bus=bus,
        calibration=cal,
        aliases=parser.aliases,
        on_submit_typed=_submit_typed,
        on_toggle_pause=_toggle_pause,
    )


def run_typed_cli(calibration_path: Optional[Path], dry_run: bool) -> int:
    """Run an interactive typed command loop wired to Planner & LatencyTracker."""
    from callout.audio.pipeline import AudioPipeline
    from callout.core.elixir_model import ElixirModel
    from callout.core.models import GameState
    from callout.core.planner import Planner
    from callout.input.hotkeys import run_typed_loop
    from callout.nlp.parser import CommandParser

    settings = load_settings()
    cal = load_calibration(calibration_path)
    bus = EventBus()
    executor = create_executor(settings.executor_backend, calibration=cal, dry_run=dry_run)
    planner = Planner(
        bus=bus,
        parser=CommandParser(
            single_word_min_stt_confidence=settings.single_word_min_stt_confidence
        ),
        mapper=ZoneMapper(cal.arena_corners),
        executor=executor,
        elixir_model=ElixirModel(initial_elixir=10.0),
    )
    planner.update_game_state(
        GameState(hand=settings.deck[:4], next_card=settings.deck[4], elixir=10.0)
    )
    pipeline = AudioPipeline(bus=bus, planner=planner)
    stop_event = threading.Event()

    def _on_cmd(text: str) -> None:
        res = pipeline.submit_typed(text)
        if not res.ok:
            print(f"  ! {res.error or 'Unrecognized command'}")
            return
        if res.plan is None:
            return
        actions = []
        for _ in range(len(res.plan.plays)):
            fired = planner.step()
            if not fired:
                break
            actions.extend(fired)
        summary = planner.tracker.summarize(res.plan.id)
        ms_str = f"{summary.total_ms:.1f} ms" if summary.total_ms is not None else "queued"
        waiting = len(res.plan.plays) - len(actions)
        extra = f" | {waiting} waiting (elixir/card/veto)" if waiting else ""
        print(f"Plan {res.plan.id}: {len(actions)}/{len(res.plan.plays)} fired | latency={ms_str}{extra}")

    run_typed_loop(stop_event, _on_cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
