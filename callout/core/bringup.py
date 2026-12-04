"""Guided desktop bring-up runner (`python -m callout bringup`)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Literal, Optional

from callout.arena.calibrate import (
    DEFAULT_CALIBRATION_PATH,
    load_calibration,
    run_interactive_calibration,
    verify_calibration,
)
from callout.arena.zones import DEFAULT_ZONES, ZoneMapper
from callout.control.executor import create_executor
from callout.core.doctor import format_doctor_report, is_placeholder_calibration, run_doctor
from callout.core.settings import DEFAULT_SETTINGS_PATH, load_settings


BringupStatus = Literal["PASS", "WARN", "FAIL", "SKIP"]


@dataclass(slots=True)
class CheckOutcome:
    """Recorded result for a single bring-up check."""

    id: str
    order: int
    title: str
    status: BringupStatus
    notes: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )


def get_windows_dpi_scale() -> float:
    """Return Windows primary DPI scale factor (e.g. 1.0, 1.25, 1.5)."""
    user32 = getattr(ctypes, "windll", None)
    if user32 is None:
        return 1.0
    try:
        user32 = user32.user32
        user32.SetProcessDPIAware()
        dpi = int(user32.GetDpiForSystem())
        return round(dpi / 96.0, 2) if dpi > 0 else 1.0
    except Exception:
        return 1.0


def summarize_vision_stats(
    conf_samples: list[list[float]],
    fallback_samples: list[list[bool]],
) -> dict[str, Any]:
    """Compute per-slot confidence averages and template fallback counts/rate."""
    frames = len(conf_samples)
    if frames == 0:
        return {
            "frames": 0,
            "slot_conf_avgs": [0.0, 0.0, 0.0, 0.0],
            "fallback_counts": [0, 0, 0, 0],
            "fallback_rate": 0.0,
        }
    conf_sums = [0.0, 0.0, 0.0, 0.0]
    fb_counts = [0, 0, 0, 0]
    for c_row, f_row in zip(conf_samples, fallback_samples):
        for i in range(4):
            if i < len(c_row):
                conf_sums[i] += float(c_row[i])
            if i < len(f_row) and f_row[i]:
                fb_counts[i] += 1
    avgs = [round(s / frames, 4) for s in conf_sums]
    fb_rate = round(sum(fb_counts) / (frames * 4), 4)
    return {
        "frames": frames,
        "slot_conf_avgs": avgs,
        "fallback_counts": fb_counts,
        "fallback_rate": fb_rate,
    }


def save_mic_device_setting(
    device_id: int,
    settings_path: Path = DEFAULT_SETTINGS_PATH,
) -> None:
    """Persist chosen mic_device index to settings.json."""
    raw = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else {}
    raw["mic_device"] = int(device_id)
    settings_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")


def summarize_word_hits(
    hits_by_word: dict[str, tuple[int, int]],
    min_rate: float = 0.90,
) -> dict[str, Any]:
    """Compute per-word hit rates and list words under min_rate."""
    rates: dict[str, float] = {}
    under: list[str] = []
    for word, (hits, trials) in hits_by_word.items():
        rate = round(hits / trials, 4) if trials > 0 else 0.0
        rates[word] = rate
        if trials > 0 and rate < min_rate:
            under.append(word)
    return {"rates": rates, "under_threshold": under, "min_rate": min_rate}


def classify_latency_p50(
    p50_ms: Optional[float],
    pass_ms: float = 450.0,
    warn_ms: float = 600.0,
) -> BringupStatus:
    """Return PASS if p50 < pass_ms, WARN if < warn_ms, FAIL otherwise."""
    if p50_ms is None:
        return "FAIL"
    if p50_ms < pass_ms:
        return "PASS"
    if p50_ms < warn_ms:
        return "WARN"
    return "FAIL"


def run_alias_rejection_probe(
    cal_path: Path = DEFAULT_CALIBRATION_PATH,
    tmp_aliases_path: Optional[Path] = None,
) -> tuple[bool, dict[str, Any]]:
    """Test OOV alias rejection (with HUD warning) and valid alias acceptance + use."""
    from callout.arena.zones import ZoneMapper
    from callout.core.bus import EventBus
    from callout.core.elixir_model import ElixirModel
    from callout.core.models import GameState
    from callout.core.planner import Planner
    from callout.nlp.aliases import AliasRegistry
    from callout.nlp.parser import CommandParser

    cal = load_calibration(cal_path)
    bus = EventBus()
    sub_warn = bus.subscribe(["warning"])
    reg = AliasRegistry.load(tmp_aliases_path) if tmp_aliases_path else AliasRegistry.load()
    parser = CommandParser(aliases=reg)
    executor = create_executor("pc_emulator", calibration=cal, dry_run=True)
    planner = Planner(
        bus=bus,
        parser=parser,
        mapper=ZoneMapper(cal.arena_corners),
        executor=executor,
        elixir_model=ElixirModel(initial_elixir=10.0),
        lexicon_checker=lambda phrase: (False, ["skarmy"]) if "skarmy" in phrase else (True, []),
    )
    planner.update_game_state(
        GameState(hand=["Skeleton Army", "Valkyrie", "Fireball", "The Log"], elixir=10.0)
    )

    # 1) Out-of-lexicon alias must be rejected with a HUD warning
    planner.submit_text("call Skeleton Army skarmy")
    warn = sub_warn.get_nowait()
    oov_rejected = warn is not None and "not in Vosk lexicon" in warn.payload.get("message", "")

    # 2) Valid in-lexicon alias must be accepted and usable on the next command
    planner.submit_text("call Skeleton Army bone squad")
    accepted = reg.resolve_card("bone squad") == "Skeleton Army"
    planner.submit_text("bone squad center")
    actions = planner.step()
    used_next = len(actions) == 1

    ok = oov_rejected and accepted and used_next
    return ok, {
        "oov_rejected": oov_rejected,
        "accepted": accepted,
        "used_next": used_next,
    }


def run_endurance_probe(
    cal_path: Path = DEFAULT_CALIBRATION_PATH,
    duration_s: float = 300.0,
    interval_s: float = 10.0,
) -> dict[str, Any]:
    """Run supervised threads with periodic typed commands and track crashes/restarts/memory."""
    import tracemalloc
    from callout.arena.zones import ZoneMapper
    from callout.audio.pipeline import AudioPipeline
    from callout.core.bus import EventBus
    from callout.core.elixir_model import ElixirModel
    from callout.core.models import GameState
    from callout.core.planner import Planner
    from callout.main import ThreadSupervisor
    from callout.nlp.parser import CommandParser

    settings = load_settings()
    cal = load_calibration(cal_path)
    bus = EventBus()
    sub_err = bus.subscribe(["error", "system.thread_restarted"], maxsize=128)
    planner = Planner(
        bus=bus,
        parser=CommandParser(),
        mapper=ZoneMapper(cal.arena_corners),
        executor=create_executor(settings.executor_backend, calibration=cal, dry_run=True),
        elixir_model=ElixirModel(initial_elixir=10.0),
    )
    planner.update_game_state(
        GameState(hand=["Valkyrie", "Fireball", "The Log", "Cannon"], elixir=10.0)
    )
    audio = AudioPipeline(bus=bus, planner=planner)

    def _planner_loop(stop_event: Any) -> None:
        while not stop_event.is_set():
            planner.step()
            time.sleep(0.02)

    sup = ThreadSupervisor(bus=bus)
    sup.register("planner", _planner_loop)

    tracemalloc.start()
    mem_start, _ = tracemalloc.get_traced_memory()
    sup.start()

    commands_sent = 0
    t_end = time.perf_counter() + duration_s
    next_cmd_t = time.perf_counter()
    try:
        while time.perf_counter() < t_end:
            now = time.perf_counter()
            if now >= next_cmd_t:
                planner.elixir_model.elixir = 10.0
                audio.submit_typed("valkyrie center")
                commands_sent += 1
                next_cmd_t = now + interval_s
            time.sleep(min(0.1, max(0.0, t_end - time.perf_counter())))
    finally:
        sup.stop()
        mem_end, mem_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    crashes = 0
    restarts = 0
    while (ev := sub_err.get_nowait()) is not None:
        if ev.type == "error":
            crashes += 1
        elif ev.type == "system.thread_restarted":
            restarts += 1

    return {
        "duration_s": round(duration_s, 2),
        "commands_sent": commands_sent,
        "crashes": crashes,
        "restarts": restarts,
        "mem_growth_kb": round((mem_end - mem_start) / 1024.0, 2),
        "mem_peak_kb": round(mem_peak / 1024.0, 2),
    }


def _ask_yes_no_skip(
    prompt: str,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> tuple[BringupStatus, str]:
    while True:
        ans = input_fn(f"{prompt} (y/n/skip): ").strip().lower()
        if ans in ("y", "yes"):
            return ("PASS", "")
        if ans in ("n", "no"):
            note = input_fn("  Failure note (optional): ").strip()
            return ("FAIL", note)
        if ans in ("s", "skip"):
            note = input_fn("  Skip reason (optional): ").strip()
            return ("SKIP", note)
        print_fn("  Please enter 'y', 'n', or 'skip'.")


def load_existing_outcomes(json_path: Path) -> dict[str, CheckOutcome]:
    """Load previously recorded CheckOutcome entries for --resume."""
    if not json_path.exists():
        return {}
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    out: dict[str, CheckOutcome] = {}
    for item in raw.get("checks", []):
        c = CheckOutcome(
            id=str(item["id"]),
            order=int(item["order"]),
            title=str(item["title"]),
            status=item["status"],
            notes=str(item.get("notes", "")),
            metrics=dict(item.get("metrics", {})),
            timestamp=str(item.get("timestamp", "")),
        )
        out[c.id] = c
    return out


def top_problems(outcomes: list[CheckOutcome], limit: int = 3) -> list[str]:
    """Return the top failing/skipped problems to fix."""
    problems: list[str] = []
    for o in sorted(outcomes, key=lambda x: x.order):
        if o.status == "FAIL":
            detail = o.notes or "check failed"
            problems.append(f"[{o.order}. {o.id}] FAIL: {detail}")
    for o in sorted(outcomes, key=lambda x: x.order):
        if o.status == "WARN":
            detail = o.notes or "warning"
            problems.append(f"[{o.order}. {o.id}] WARN: {detail}")
    for o in sorted(outcomes, key=lambda x: x.order):
        if o.status == "SKIP":
            detail = o.notes or "skipped"
            problems.append(f"[{o.order}. {o.id}] SKIP: {detail}")
    return problems[:limit]


def format_bringup_markdown(outcomes: list[CheckOutcome]) -> str:
    """Render bring-up results as a Markdown report with table and top problems."""
    ordered = sorted(outcomes, key=lambda x: x.order)
    lines = [
        "# CallOut Desktop Bring-Up Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "",
        "| # | Check | Status | Notes | Metrics |",
        "| --- | --- | --- | --- | --- |",
    ]
    for o in ordered:
        metrics_str = json.dumps(o.metrics) if o.metrics else "—"
        notes_str = o.notes.replace("|", "/") if o.notes else "—"
        lines.append(f"| {o.order} | {o.title} (`{o.id}`) | {o.status} | {notes_str} | `{metrics_str}` |")

    probs = top_problems(ordered)
    lines.extend(["", "## Top Problems to Fix", ""])
    if probs:
        for p in probs:
            lines.append(f"- {p}")
    else:
        lines.append("- None — all executed checks passed.")
    lines.append("")
    return "\n".join(lines)


def save_bringup_reports(
    outcomes: list[CheckOutcome],
    report_dir: Path = Path("."),
) -> tuple[Path, Path]:
    """Write bringup_report.json and bringup_report.md."""
    report_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(outcomes, key=lambda x: x.order)
    json_path = report_dir / "bringup_report.json"
    md_path = report_dir / "bringup_report.md"

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checks": [asdict(o) for o in ordered],
        "top_problems": top_problems(ordered),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(format_bringup_markdown(ordered), encoding="utf-8")
    return json_path, md_path


class BringupRunner:
    """Interactive step-by-step bring-up runner."""

    def __init__(
        self,
        report_dir: Path = Path("."),
        cal_path: Path = DEFAULT_CALIBRATION_PATH,
        input_fn: Callable[[str], str] = input,
        print_fn: Callable[[str], None] = print,
        handlers: Optional[dict[str, Callable[[], CheckOutcome]]] = None,
    ) -> None:
        """Initialize the bring-up runner."""
        self.report_dir = report_dir
        self.cal_path = cal_path
        self.input_fn = input_fn
        self.print_fn = print_fn
        self._specs: list[tuple[int, str, str, str, str, Callable[[], CheckOutcome]]] = [
            (
                1,
                "doctor",
                "Preflight Doctor",
                "Runs preflight checks across packages, Vosk, calibration, templates, mic, and network-off.",
                "Watch for any [FAIL] lines in the printed summary.",
                self._check_doctor,
            ),
            (
                2,
                "calibration",
                "Calibration & Visual Overlay",
                "Calibrates if placeholder/missing, then saves calibration_verify.png with grid, slots, and elixir.",
                "Open calibration_verify.png and verify the grid, 4 hand slots, and elixir box line up.",
                self._check_calibration,
            ),
            (
                3,
                "taps",
                "Tap All Zones",
                "Taps all 8 named arena zones sequentially with a 1 s pause and logs pixel coordinates.",
                "Watch each tap land on the correct arena zone in the emulator.",
                self._check_taps,
            ),
            (
                4,
                "capture",
                "Screen Capture & HUD Exclusion",
                "Grabs 100 frames via mss, reports avg capture time and FPS, and checks HUD exclusion.",
                "Check that FPS meets threshold and the HUD window is outside the capture region.",
                self._check_capture,
            ),
            (
                5,
                "hand_and_elixir",
                "Hand & Elixir Debug",
                "Runs the vision debug window for 30 s while you play/cycle cards, tracking slot confidences.",
                "Watch the 4 hand slot labels and elixir bar reading in the debug window.",
                self._check_hand_and_elixir,
            ),
            (
                6,
                "hud",
                "HUD Overlay & DPI Scaling",
                "Prints Windows DPI scale factor and launches the HUD overlay for interactive checks.",
                "Verify always-on-top, arena click-through, clickable buttons, and DPI scaling.",
                self._check_hud,
            ),
            (
                7,
                "mic",
                "Microphone Selection & Level Meter",
                "Lists input devices, verifies 16 kHz mono, shows a 5 s level meter, and saves mic_device.",
                "Speak into the mic during the 5 s meter and verify non-zero levels.",
                self._check_mic,
            ),
            (
                8,
                "grammar",
                "Grammar Lexicon & Word Hit Rate",
                "Runs check-grammar, then prompts 10 reps per card/zone/control word (with skip-word).",
                "Watch per-word hit rates and any words below 90%.",
                self._check_grammar,
            ),
            (
                9,
                "noise_rejection",
                "Background Noise & PTT Rejection",
                "Records 30 s of background noise/talking on open mic, then repeats with PTT held.",
                "Target is 0 false command triggers during background noise.",
                self._check_noise_rejection,
            ),
            (
                10,
                "alias_rejection",
                "Alias Rejection & Acceptance",
                "Tests an OOV alias (expects HUD warning) and a valid alias (expects acceptance & next-command use).",
                "Verify OOV alias is rejected and valid alias fires on the next command.",
                self._check_alias_rejection,
            ),
            (
                11,
                "latency",
                "30-Command End-to-End Latency",
                "Runs 30 commands (voice or typed fallback), computes p50/p95 and prints histogram.",
                "PASS if total p50 < 450 ms, WARN if < 600 ms, FAIL otherwise.",
                self._check_latency,
            ),
            (
                12,
                "endurance",
                "5-Minute Endurance Run",
                "Runs supervised threads for 5 minutes with scripted commands every 10 s.",
                "Check crashes, restarts, memory growth, and HUD responsiveness.",
                self._check_endurance,
            ),
        ]
        if handlers:
            self._specs = [
                (order, cid, title, desc, watch, handlers.get(cid, fn))
                for order, cid, title, desc, watch, fn in self._specs
            ]

    def run(
        self,
        resume: bool = False,
        only: Optional[str] = None,
    ) -> list[CheckOutcome]:
        """Run selected checks, persist reports, and return all CheckOutcomes."""
        json_path = self.report_dir / "bringup_report.json"
        existing = load_existing_outcomes(json_path) if resume else {}

        selected = self._select_specs(only)
        for order, cid, title, desc, watch, fn in selected:
            if resume and cid in existing:
                self.print_fn(f"\n[{order}. {cid}] Skipping (already {existing[cid].status} from previous run).")
                continue

            self.print_fn(f"\n=== Check {order}: {title} ({cid}) ===")
            self.print_fn(f"What it will do : {desc}")
            self.print_fn(f"Watch for       : {watch}")
            self.input_fn("Press Enter to start...")

            outcome = fn()
            existing[cid] = outcome
            self.print_fn(f"Result [{cid}]: {outcome.status}" + (f" — {outcome.notes}" if outcome.notes else ""))
            save_bringup_reports(list(existing.values()), self.report_dir)

        outcomes = sorted(existing.values(), key=lambda x: x.order)
        save_bringup_reports(outcomes, self.report_dir)
        return outcomes

    def _select_specs(
        self,
        only: Optional[str],
    ) -> list[tuple[int, str, str, str, str, Callable[[], CheckOutcome]]]:
        if only is None:
            return list(self._specs)
        key = only.strip().lower()
        matched = [
            s for s in self._specs if s[1].lower() == key or str(s[0]) == key
        ]
        if not matched:
            valid = ", ".join(f"{s[0]}/{s[1]}" for s in self._specs)
            raise ValueError(f"Unknown bringup check {only!r}. Valid: {valid}")
        return matched

    def _check_doctor(self) -> CheckOutcome:
        results = run_doctor(cal_path=self.cal_path)
        self.print_fn(format_doctor_report(results))
        fails = [r.name for r in results if r.status == "FAIL"]
        warns = [r.name for r in results if r.status == "WARN"]
        status: BringupStatus = "PASS" if not fails else "FAIL"
        notes = f"FAILs: {', '.join(fails)}" if fails else "0 FAILs"
        return CheckOutcome(
            id="doctor",
            order=1,
            title="Preflight Doctor",
            status=status,
            notes=notes,
            metrics={"fail_count": len(fails), "warn_count": len(warns), "fails": fails},
        )

    def _check_calibration(self) -> CheckOutcome:
        need_cal = not self.cal_path.exists()
        if not need_cal:
            try:
                cal = load_calibration(self.cal_path)
                if is_placeholder_calibration(cal):
                    need_cal = True
            except Exception:
                need_cal = True

        if need_cal:
            self.print_fn("Calibration is missing or placeholder; launching interactive calibration...")
            cal = run_interactive_calibration(output_path=self.cal_path)
        else:
            recal = self.input_fn("Existing calibration found. Re-calibrate? (y/N): ").strip().lower()
            if recal in ("y", "yes"):
                cal = run_interactive_calibration(output_path=self.cal_path)
            else:
                cal = load_calibration(self.cal_path)

        out_png = self.report_dir / "calibration_verify.png"
        verify_calibration(cal, out_path=out_png)
        self.print_fn(f"Saved visual overlay to {out_png}")
        status, note = _ask_yes_no_skip(
            "Did the grid, 4 slot boxes, and elixir box line up?",
            self.input_fn,
            self.print_fn,
        )
        return CheckOutcome(
            id="calibration",
            order=2,
            title="Calibration & Visual Overlay",
            status=status,
            notes=note,
            metrics={"verify_png": str(out_png), "screen_size": cal.screen_size},
        )

    def _check_taps(self) -> CheckOutcome:
        settings = load_settings()
        cal = load_calibration(self.cal_path)
        executor = create_executor(settings.executor_backend, calibration=cal, dry_run=False)
        mapper = ZoneMapper(cal.arena_corners)

        failed_zones: list[str] = []
        skipped_zones: list[str] = []
        coords: dict[str, list[int]] = {}
        zones = list(DEFAULT_ZONES.keys())

        for idx, zone_name in enumerate(zones):
            px, py = mapper.zone_to_pixel(zone_name)
            coords[zone_name] = [px, py]
            self.print_fn(f"[{idx + 1}/{len(zones)}] Tapping {zone_name} at ({px}, {py})...")
            executor.tap(px, py)
            time.sleep(1.0)
            z_status, _ = _ask_yes_no_skip(
                f"  Did '{zone_name}' land on the right spot?",
                self.input_fn,
                self.print_fn,
            )
            if z_status == "FAIL":
                failed_zones.append(zone_name)
            elif z_status == "SKIP":
                skipped_zones.append(zone_name)

        if failed_zones:
            status: BringupStatus = "FAIL"
            notes = f"Failed zones: {', '.join(failed_zones)}"
        elif len(skipped_zones) == len(zones):
            status = "SKIP"
            notes = "All zones skipped"
        else:
            status = "PASS"
            notes = "All tested zones landed"

        return CheckOutcome(
            id="taps",
            order=3,
            title="Tap All Zones",
            status=status,
            notes=notes,
            metrics={"failed_zones": failed_zones, "skipped_zones": skipped_zones, "coords": coords},
        )

    def _check_capture(self) -> CheckOutcome:
        from callout.ui.state import compute_hud_position, hud_overlaps_capture_regions
        from callout.vision.capture import ScreenCapture

        settings = load_settings()
        cal = load_calibration(self.cal_path)
        n_frames = settings.bringup_capture_frames

        cap = ScreenCapture()
        t0 = time.perf_counter()
        try:
            for _ in range(n_frames):
                cap.grab()
        finally:
            cap.close()
        elapsed = max(1e-6, time.perf_counter() - t0)
        avg_ms = (elapsed / n_frames) * 1000.0
        fps = n_frames / elapsed

        scr_w, scr_h = int(cal.screen_size[0]), int(cal.screen_size[1])
        hx, hy = compute_hud_position(
            cal,
            hud_size=(440, 410),
            screen_size=(scr_w, scr_h),
            outside_emulator=settings.hud_outside_emulator,
        )
        hud_excluded = not hud_overlaps_capture_regions((hx, hy, 440, 410), cal)
        self.print_fn(
            f"Captured {n_frames} frames: avg={avg_ms:.2f} ms/frame | FPS={fps:.1f} | hud_excluded={hud_excluded}"
        )
        status, note = _ask_yes_no_skip(
            "Did capture FPS and HUD exclusion look good?",
            self.input_fn,
            self.print_fn,
        )
        if status == "PASS" and (fps < settings.bringup_min_fps or not hud_excluded):
            status = "FAIL"
            note = f"Threshold not met (fps={fps:.1f} < {settings.bringup_min_fps} or hud_excluded={hud_excluded})"
        return CheckOutcome(
            id="capture",
            order=4,
            title="Screen Capture & HUD Exclusion",
            status=status,
            notes=note,
            metrics={
                "frames": n_frames,
                "avg_ms": round(avg_ms, 2),
                "fps": round(fps, 1),
                "hud_excluded": hud_excluded,
            },
        )

    def _check_hand_and_elixir(self) -> CheckOutcome:
        import cv2
        from callout.vision.capture import ScreenCapture
        from callout.vision.state import VisionPipeline, draw_debug_overlay

        settings = load_settings()
        cal = load_calibration(self.cal_path)
        duration_s = settings.bringup_vision_debug_s
        pipeline = VisionPipeline(calibration=cal, deck=settings.deck)
        cap = ScreenCapture()

        conf_samples: list[list[float]] = []
        fb_samples: list[list[bool]] = []
        win = "CallOut Bringup Vision (q=stop early)"
        t_end = time.perf_counter() + duration_s
        try:
            while time.perf_counter() < t_end:
                frame = cap.grab()
                state = pipeline.process_frame(frame)
                preds = pipeline.last_predictions
                conf_samples.append([p.confidence for p in preds])
                fb_samples.append([p.used_fallback for p in preds])
                vis = draw_debug_overlay(frame, cal, state, preds)
                cv2.imshow(win, vis)
                if (cv2.waitKey(30) & 0xFF) in (ord("q"), 27):
                    break
        finally:
            cap.close()
            cv2.destroyAllWindows()

        stats = summarize_vision_stats(conf_samples, fb_samples)
        self.print_fn(
            f"Vision summary ({stats['frames']} frames): "
            f"slot_conf_avgs={stats['slot_conf_avgs']} | "
            f"fallback_counts={stats['fallback_counts']} (rate={stats['fallback_rate']:.2%})"
        )
        status, note = _ask_yes_no_skip(
            "Were the 4 hand slots and elixir reading right?",
            self.input_fn,
            self.print_fn,
        )
        return CheckOutcome(
            id="hand_and_elixir",
            order=5,
            title="Hand & Elixir Debug",
            status=status,
            notes=note,
            metrics=stats,
        )

    def _check_hud(self) -> CheckOutcome:
        dpi_scale = get_windows_dpi_scale()
        self.print_fn(f"Detected Windows DPI scale factor: {dpi_scale}x")
        self.print_fn("Launching CallOut HUD (close the HUD window when done inspecting)...")
        proc = subprocess.Popen(
            [sys.executable, "-m", "callout", "hud", "--dry-run", "--calibration", str(self.cal_path)]
        )
        try:
            proc.wait()
        except KeyboardInterrupt:
            proc.terminate()

        status, note = _ask_yes_no_skip(
            "Confirm HUD: always on top, no click-stealing over arena, buttons clickable, DPI scaling OK?",
            self.input_fn,
            self.print_fn,
        )
        return CheckOutcome(
            id="hud",
            order=6,
            title="HUD Overlay & DPI Scaling",
            status=status,
            notes=note,
            metrics={"dpi_scale": dpi_scale},
        )

    def _check_mic(self) -> CheckOutcome:
        import numpy as np
        import sounddevice as sd  # type: ignore

        devices = sd.query_devices()
        input_devs = [
            (idx, d)
            for idx, d in enumerate(devices)
            if isinstance(d, dict) and d.get("max_input_channels", 0) > 0
        ]
        for idx, d in input_devs:
            self.print_fn(f"  [{idx}] {d.get('name')} (in={d.get('max_input_channels')})")

        pick_raw = self.input_fn("Enter mic device index (blank for default): ").strip()
        dev_id = int(pick_raw) if pick_raw else int(sd.default.device[0])

        try:
            sd.check_input_settings(device=dev_id, samplerate=16000, channels=1, dtype="int16")
        except Exception as exc:
            return CheckOutcome(
                id="mic",
                order=7,
                title="Microphone Selection & Level Meter",
                status="FAIL",
                notes=f"16 kHz mono unsupported on device {dev_id}: {exc}",
            )

        self.print_fn(f"Showing 5 s level meter on device {dev_id} @ 16 kHz mono...")
        peak = 0.0
        with sd.InputStream(device=dev_id, samplerate=16000, channels=1, dtype="int16", blocksize=512) as stream:
            t_end = time.perf_counter() + 5.0
            while time.perf_counter() < t_end:
                data, _ = stream.read(512)
                rms = float(np.sqrt(np.mean((data.astype(np.float32) / 32768.0) ** 2)))
                peak = max(peak, rms)
                bars = "#" * min(30, int(rms * 150))
                self.print_fn(f"  level: [{bars:<30}] {rms:.3f}")

        save_mic_device_setting(dev_id)
        status, note = _ask_yes_no_skip("Did the mic level meter respond cleanly?", self.input_fn, self.print_fn)
        return CheckOutcome(
            id="mic",
            order=7,
            title="Microphone Selection & Level Meter",
            status=status,
            notes=note or f"Saved mic_device={dev_id}",
            metrics={"mic_device": dev_id, "peak_rms": round(peak, 4), "sample_rate": 16000},
        )

    def _check_grammar(self) -> CheckOutcome:
        from callout.audio.capture import MicCapture
        from callout.audio.stt_vosk import (
            VoskRecognizer,
            format_grammar_table,
            inspect_grammar_lexicon,
        )

        settings = load_settings()
        rec = VoskRecognizer()
        if not rec.available:
            return CheckOutcome(
                id="grammar", order=8, title="Grammar Lexicon & Word Hit Rate",
                status="FAIL", notes="Vosk model unavailable",
            )
        rows = inspect_grammar_lexicon(model=rec._model)
        self.print_fn(format_grammar_table(rows))

        words = [c.lower() for c in settings.deck[:4]] + ["left bridge", "right bridge", "center", "cancel", "undo"]
        reps = settings.bringup_grammar_reps
        hits_by_word: dict[str, tuple[int, int]] = {}
        mic = MicCapture(device=settings.mic_device)
        mic.start()
        try:
            for w in words:
                ans = self.input_fn(f"Say '{w}' {reps} times (Enter=start, 's'=skip word): ").strip().lower()
                if ans == "s":
                    continue
                hits = 0
                for rep in range(reps):
                    self.input_fn(f"  [{rep + 1}/{reps}] Press Enter and say '{w}'...")
                    t_end = time.perf_counter() + 1.5
                    heard = ""
                    while time.perf_counter() < t_end:
                        chunk = mic.read_chunk(timeout=0.05)
                        if chunk is not None:
                            res = rec.accept_chunk(chunk.tobytes())
                            if res is not None and res.is_final:
                                heard = res.text
                    if not heard:
                        heard = rec.final_result().text
                    if w in heard.lower():
                        hits += 1
                hits_by_word[w] = (hits, reps)
        finally:
            mic.stop()

        summary = summarize_word_hits(hits_by_word, min_rate=settings.bringup_grammar_min_hit_rate)
        under = summary["under_threshold"]
        status: BringupStatus = "PASS" if not under else "WARN"
        notes = f"Words under {settings.bringup_grammar_min_hit_rate:.0%}: {', '.join(under)}" if under else "All tested words >= 90%"
        return CheckOutcome(
            id="grammar", order=8, title="Grammar Lexicon & Word Hit Rate",
            status=status, notes=notes, metrics=summary,
        )

    def _check_noise_rejection(self) -> CheckOutcome:
        from callout.arena.zones import ZoneMapper
        from callout.audio.capture import MicCapture
        from callout.audio.pipeline import AudioPipeline
        from callout.core.bus import EventBus
        from callout.core.planner import Planner
        from callout.input.hotkeys import PushToTalk
        from callout.nlp.parser import CommandParser

        settings = load_settings()
        cal = load_calibration(self.cal_path)
        dur = settings.bringup_noise_s

        def _count_triggers(ptt_enabled: bool, ptt_held: bool) -> int:
            bus = EventBus()
            sub = bus.subscribe(["command.created"])
            planner = Planner(
                bus=bus, parser=CommandParser(), mapper=ZoneMapper(cal.arena_corners),
                executor=create_executor(settings.executor_backend, calibration=cal, dry_run=True),
            )
            ptt = PushToTalk(enabled=ptt_enabled)
            ptt.set_active(ptt_held)
            pipe = AudioPipeline(bus=bus, planner=planner, ptt=ptt)
            mic = MicCapture(device=settings.mic_device)
            mic.start()
            t_end = time.perf_counter() + dur
            try:
                while time.perf_counter() < t_end:
                    c = mic.read_chunk(timeout=0.05)
                    if c is not None:
                        pipe.process_chunk(c)
            finally:
                mic.stop()
            count = 0
            while sub.get_nowait() is not None:
                count += 1
            return count

        self.print_fn(f"Recording {dur:.0f} s of background noise on open mic...")
        open_triggers = _count_triggers(ptt_enabled=False, ptt_held=False)
        self.input_fn(f"Open-mic false triggers={open_triggers}. Press Enter to repeat with PTT held...")
        ptt_triggers = _count_triggers(ptt_enabled=True, ptt_held=True)
        self.print_fn(f"PTT-held false triggers={ptt_triggers}")

        status: BringupStatus = "PASS" if open_triggers == 0 else "FAIL"
        return CheckOutcome(
            id="noise_rejection", order=9, title="Background Noise & PTT Rejection",
            status=status,
            notes=f"open_mic={open_triggers}, ptt_held={ptt_triggers}",
            metrics={"duration_s": dur, "open_mic_triggers": open_triggers, "ptt_triggers": ptt_triggers},
        )

    def _check_alias_rejection(self) -> CheckOutcome:
        ok, metrics = run_alias_rejection_probe(cal_path=self.cal_path)
        self.print_fn(f"Alias probe: {metrics}")
        return CheckOutcome(
            id="alias_rejection", order=10, title="Alias Rejection & Acceptance",
            status="PASS" if ok else "FAIL",
            notes="OOV rejected + valid alias accepted & used" if ok else "Probe failed",
            metrics=metrics,
        )

    def _check_latency(self) -> CheckOutcome:
        from callout.arena.zones import ZoneMapper
        from callout.audio.pipeline import AudioPipeline
        from callout.core.bus import EventBus
        from callout.core.elixir_model import ElixirModel
        from callout.core.metrics import percentile
        from callout.core.models import GameState
        from callout.core.planner import Planner
        from callout.nlp.parser import CommandParser
        from tools.latency_report import format_histogram

        settings = load_settings()
        cal = load_calibration(self.cal_path)
        n = settings.bringup_latency_count
        bus = EventBus()
        planner = Planner(
            bus=bus, parser=CommandParser(), mapper=ZoneMapper(cal.arena_corners),
            executor=create_executor(settings.executor_backend, calibration=cal, dry_run=True),
            elixir_model=ElixirModel(initial_elixir=10.0),
        )
        planner.update_game_state(
            GameState(hand=["Valkyrie", "Fireball", "The Log", "Cannon"], elixir=10.0)
        )
        pipe = AudioPipeline(bus=bus, planner=planner)

        samples_ms: list[float] = []
        for idx in range(n):
            txt = self.input_fn(
                f"  [{idx + 1}/{n}] Type command (or Enter for 'valkyrie center'): "
            ).strip() or "valkyrie center"
            planner.elixir_model.elixir = 10.0
            res = pipe.submit_typed(txt)
            planner.step()
            if res.plan is not None:
                summ = planner.tracker.summarize(res.plan.id)
                if summ.total_ms is not None:
                    samples_ms.append(summ.total_ms)

        p50 = percentile(samples_ms, 50.0)
        p95 = percentile(samples_ms, 95.0)
        self.print_fn(f"Latency p50={p50:.2f} ms | p95={p95:.2f} ms" if p50 is not None and p95 is not None else "No latency samples")
        self.print_fn(format_histogram(samples_ms))

        status = classify_latency_p50(
            p50, pass_ms=settings.bringup_latency_pass_ms, warn_ms=settings.bringup_latency_warn_ms
        )
        return CheckOutcome(
            id="latency", order=11, title="30-Command End-to-End Latency",
            status=status,
            notes=f"p50={p50:.1f} ms, p95={p95:.1f} ms" if p50 is not None and p95 is not None else "no samples",
            metrics={"count": len(samples_ms), "p50_ms": p50, "p95_ms": p95},
        )

    def _check_endurance(self) -> CheckOutcome:
        settings = load_settings()
        metrics = run_endurance_probe(
            cal_path=self.cal_path,
            duration_s=settings.bringup_endurance_s,
            interval_s=settings.bringup_endurance_interval_s,
        )
        self.print_fn(f"Endurance metrics: {metrics}")
        status, note = _ask_yes_no_skip("Was endurance run clean and HUD responsive?", self.input_fn, self.print_fn)
        if status == "PASS" and metrics["crashes"] > 0:
            status = "FAIL"
            note = f"Recorded {metrics['crashes']} thread crash(es)"
        return CheckOutcome(
            id="endurance", order=12, title="5-Minute Endurance Run",
            status=status, notes=note, metrics=metrics,
        )
