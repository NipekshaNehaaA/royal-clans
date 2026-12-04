"""Unit tests for STEP 1 preflight doctor checks."""

from __future__ import annotations

from pathlib import Path

from callout.arena.calibrate import CalibrationData, save_calibration
from callout.core.doctor import (
    CheckResult,
    check_calibration,
    check_models_and_templates,
    check_network_off,
    check_packages,
    format_doctor_report,
    is_placeholder_calibration,
)
from callout.core.settings import DEFAULT_DECK


def test_placeholder_calibration_detection(tmp_path: Path) -> None:
    placeholder = CalibrationData(
        arena_corners=[[90, 140], [630, 140], [630, 960], [90, 960]],
        hand_slots=[[0, 0, 10, 10]] * 4,
        next_card=[0, 0, 10, 10],
        elixir_bar=[0, 0, 10, 10],
        screen_size=[720, 1280],
    )
    assert is_placeholder_calibration(placeholder) is True
    p_path = save_calibration(placeholder, tmp_path / "placeholder.json")
    res = check_calibration(p_path)
    assert res.status == "FAIL"
    assert "placeholder" in res.detail

    real = CalibrationData(
        arena_corners=[[100, 120], [640, 120], [640, 980], [100, 980]],
        hand_slots=[[0, 0, 10, 10]] * 4,
        next_card=[0, 0, 10, 10],
        elixir_bar=[0, 0, 10, 10],
        screen_size=[720, 1280],
    )
    assert is_placeholder_calibration(real) is False
    r_path = save_calibration(real, tmp_path / "real.json")
    assert check_calibration(r_path, emulator_size=(720, 1280)).status == "PASS"
    assert check_calibration(r_path, emulator_size=(1080, 1920)).status == "FAIL"


def test_models_and_templates_check(tmp_path: Path) -> None:
    onnx = tmp_path / "card_cnn.onnx"
    tdir = tmp_path / "templates"
    tdir.mkdir()

    res_missing = check_models_and_templates(onnx, tdir, DEFAULT_DECK)
    assert res_missing[0].status == "WARN"  # onnx missing
    assert res_missing[1].status == "FAIL"  # templates missing and no onnx

    for card in DEFAULT_DECK:
        (tdir / f"{card}.png").write_bytes(b"fake")
    onnx.write_bytes(b"fake-onnx")
    res_ok = check_models_and_templates(onnx, tdir, DEFAULT_DECK)
    assert res_ok[0].status == "PASS"
    assert res_ok[1].status == "PASS"


def test_network_off_check_on_repo_and_violation(tmp_path: Path) -> None:
    repo_callout = Path(__file__).resolve().parent.parent / "callout"
    assert check_network_off(repo_callout).status == "PASS"

    bad_pkg = tmp_path / "pkg"
    bad_pkg.mkdir()
    (bad_pkg / "bad.py").write_text('import requests\nrequests.get("https://example.com")\n')
    assert check_network_off(bad_pkg).status == "FAIL"

    # Allowed downloader filename is excluded
    allowed_pkg = tmp_path / "allowed"
    allowed_pkg.mkdir()
    (allowed_pkg / "cache_models.py").write_text('url = "https://example.com"\n')
    assert check_network_off(allowed_pkg).status == "PASS"


def test_packages_and_report_formatting() -> None:
    pkgs = check_packages()
    assert len(pkgs) == 9
    assert all(p.status == "PASS" for p in pkgs)

    report = format_doctor_report([CheckResult("x", "PASS", "ok"), CheckResult("y", "WARN", "w")])
    assert "[PASS]" in report and "[WARN]" in report and "0 FAIL | 1 WARN" in report


def test_cache_all_with_stubs() -> None:
    from callout.audio.cache_models import cache_all

    res = cache_all(whisper_fn=lambda: True, silero_fn=lambda: False)
    assert res == {"whisper_tiny.en": True, "silero_vad": False}

    res_skip = cache_all(skip_whisper=True, silero_fn=lambda: True)
    assert res_skip == {"silero_vad": True}
