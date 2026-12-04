"""Unit tests for guided bring-up runner (checks 1-3, resume, only, reports)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from callout.core.bringup import (
    BringupRunner,
    CheckOutcome,
    classify_latency_p50,
    format_bringup_markdown,
    get_windows_dpi_scale,
    load_existing_outcomes,
    run_alias_rejection_probe,
    run_endurance_probe,
    save_bringup_reports,
    save_mic_device_setting,
    summarize_vision_stats,
    summarize_word_hits,
    top_problems,
)


def _fake_input(answers: list[str]):
    it = iter(answers)

    def _fn(_prompt: str) -> str:
        return next(it, "")

    return _fn


def _all_12_stub_handlers(overrides: dict | None = None) -> dict:
    ids = (
        "doctor", "calibration", "taps", "capture", "hand_and_elixir", "hud",
        "mic", "grammar", "noise_rejection", "alias_rejection", "latency", "endurance",
    )
    h = {
        cid: (lambda c=cid, i=idx: CheckOutcome(id=c, order=i, title=c, status="SKIP"))
        for idx, cid in enumerate(ids, start=1)
    }
    if overrides:
        h.update(overrides)
    return h


def test_bringup_runner_checks_1_to_3_and_reports(tmp_path: Path) -> None:
    handlers = _all_12_stub_handlers({
        "doctor": lambda: CheckOutcome(
            id="doctor", order=1, title="Preflight Doctor", status="FAIL",
            notes="FAILs: calibration", metrics={"fail_count": 1},
        ),
        "calibration": lambda: CheckOutcome(
            id="calibration", order=2, title="Calibration & Visual Overlay", status="PASS",
            notes="", metrics={"screen_size": [720, 1280]},
        ),
        "taps": lambda: CheckOutcome(
            id="taps", order=3, title="Tap All Zones", status="FAIL",
            notes="Failed zones: left_bridge", metrics={"failed_zones": ["left_bridge"]},
        ),
    })

    runner = BringupRunner(
        report_dir=tmp_path,
        input_fn=_fake_input([""] * 12),
        print_fn=lambda _msg: None,
        handlers=handlers,
    )
    outcomes = runner.run()
    assert [o.id for o in outcomes[:3]] == ["doctor", "calibration", "taps"]
    assert outcomes[0].status == "FAIL"
    assert outcomes[1].status == "PASS"
    assert outcomes[2].metrics["failed_zones"] == ["left_bridge"]

    json_path = tmp_path / "bringup_report.json"
    md_path = tmp_path / "bringup_report.md"
    assert json_path.exists() and md_path.exists()

    raw = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(raw["checks"]) == 12
    assert len(raw["top_problems"]) >= 2
    assert "left_bridge" in md_path.read_text(encoding="utf-8")


def test_bringup_only_and_resume(tmp_path: Path) -> None:
    calls: list[str] = []

    def _make_handler(cid: str, order: int):
        def _fn() -> CheckOutcome:
            calls.append(cid)
            return CheckOutcome(id=cid, order=order, title=cid, status="PASS")
        return _fn

    ids = (
        "doctor", "calibration", "taps", "capture", "hand_and_elixir", "hud",
        "mic", "grammar", "noise_rejection", "alias_rejection", "latency", "endurance",
    )
    handlers = {cid: _make_handler(cid, idx) for idx, cid in enumerate(ids, start=1)}

    runner = BringupRunner(
        report_dir=tmp_path,
        input_fn=_fake_input([""] * 12),
        print_fn=lambda _msg: None,
        handlers=handlers,
    )

    # --only 2 runs only calibration
    only_res = runner.run(only="2")
    assert calls == ["calibration"]
    assert [o.id for o in only_res] == ["calibration"]

    # --resume skips calibration (already saved) and runs remaining 11 checks
    calls.clear()
    resumed = runner.run(resume=True)
    assert "calibration" not in calls
    assert len(resumed) == 12

    with pytest.raises(ValueError):
        runner.run(only="nonexistent")


def test_top_problems_and_markdown_table(tmp_path: Path) -> None:
    outcomes = [
        CheckOutcome(id="doctor", order=1, title="Doctor", status="PASS"),
        CheckOutcome(id="calibration", order=2, title="Calibration", status="SKIP", notes="deferred"),
        CheckOutcome(id="taps", order=3, title="Taps", status="FAIL", notes="right_bridge missed"),
    ]
    probs = top_problems(outcomes, limit=3)
    assert probs[0].startswith("[3. taps] FAIL:")
    assert probs[1].startswith("[2. calibration] SKIP:")

    save_bringup_reports(outcomes, tmp_path)
    loaded = load_existing_outcomes(tmp_path / "bringup_report.json")
    assert set(loaded.keys()) == {"doctor", "calibration", "taps"}
    md = format_bringup_markdown(outcomes)
    assert "| 3 | Taps (`taps`) | FAIL |" in md


def test_batch_a_vision_stats_dpi_and_runner(tmp_path: Path) -> None:
    stats_empty = summarize_vision_stats([], [])
    assert stats_empty["frames"] == 0
    assert stats_empty["fallback_rate"] == 0.0

    stats = summarize_vision_stats(
        [[0.9, 0.8, 0.7, 0.6], [0.9, 0.8, 0.9, 0.8]],
        [[False, False, True, True], [False, False, False, False]],
    )
    assert stats["frames"] == 2
    assert stats["slot_conf_avgs"] == [0.9, 0.8, 0.8, 0.7]
    assert stats["fallback_counts"] == [0, 0, 1, 1]
    assert stats["fallback_rate"] == pytest.approx(0.25)

    assert get_windows_dpi_scale() >= 1.0

    handlers = _all_12_stub_handlers({
        cid: (lambda c=cid, i=idx: CheckOutcome(id=c, order=i, title=c, status="PASS"))
        for idx, cid in enumerate(("doctor", "calibration", "taps", "capture", "hand_and_elixir", "hud"), start=1)
    })
    runner = BringupRunner(
        report_dir=tmp_path,
        input_fn=_fake_input([""] * 12),
        print_fn=lambda _m: None,
        handlers=handlers,
    )
    only_hud = runner.run(only="hud")
    assert [o.id for o in only_hud] == ["hud"]

    resumed = runner.run(resume=True)
    assert len(resumed) == 12


def test_batch_b2_pure_helpers_and_probes(tmp_path: Path) -> None:
    # Word hit summary
    wh = summarize_word_hits({"hog": (10, 10), "fireball": (8, 10)}, min_rate=0.90)
    assert wh["rates"]["hog"] == 1.0
    assert wh["under_threshold"] == ["fireball"]

    # Latency p50 classification
    assert classify_latency_p50(300.0) == "PASS"
    assert classify_latency_p50(500.0) == "WARN"
    assert classify_latency_p50(650.0) == "FAIL"
    assert classify_latency_p50(None) == "FAIL"

    # Mic device persistence
    cfg_file = tmp_path / "settings.json"
    cfg_file.write_text('{"log_level": "INFO"}', encoding="utf-8")
    save_mic_device_setting(3, settings_path=cfg_file)
    assert json.loads(cfg_file.read_text(encoding="utf-8"))["mic_device"] == 3

    # Alias rejection & acceptance probe
    alias_file = tmp_path / "aliases.json"
    alias_file.write_text(
        json.dumps({"cards": {"skeleton army": "Skeleton Army"}, "zones": {"center": "center"}}),
        encoding="utf-8",
    )
    ok, metrics = run_alias_rejection_probe(tmp_aliases_path=alias_file)
    assert ok is True
    assert metrics == {"oov_rejected": True, "accepted": True, "used_next": True}

    # Short endurance probe (0.15 s)
    end_metrics = run_endurance_probe(duration_s=0.15, interval_s=0.05)
    assert end_metrics["commands_sent"] >= 2
    assert end_metrics["crashes"] == 0
