"""Unit tests for M2 arena zones, homography, calibration, and executors."""

from __future__ import annotations

from pathlib import Path

import pytest

from callout.arena.calibrate import (
    CalibrationData,
    check_resolution_drift,
    check_window_drift,
    load_calibration,
    save_calibration,
    verify_calibration,
)
from callout.arena.zones import (
    DEFAULT_ZONES,
    GRID_HEIGHT,
    GRID_WIDTH,
    ZoneMapper,
    clamp_tile,
)
from callout.control.executor import create_executor
from callout.main import main


def _sample_calibration() -> CalibrationData:
    # Arena spans x=[100, 640] (width 540 = 30px/tile), y=[100, 1060] (height 960 = 30px/tile)
    return CalibrationData(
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


def test_homography_and_zone_to_pixel() -> None:
    cal = _sample_calibration()
    mapper = ZoneMapper(cal.arena_corners)

    # Top-left (0, 0) -> (100, 100), bottom-right (18, 32) -> (640, 1060)
    assert mapper.tile_to_pixel(0.0, 0.0) == (100, 100)
    assert mapper.tile_to_pixel(GRID_WIDTH, GRID_HEIGHT) == (640, 1060)

    # Center is (9.0, 20.5) -> (100 + 9*30, 100 + 20.5*30) = (370, 715)
    assert mapper.zone_to_pixel("center") == (370, 715)

    for zone_name in DEFAULT_ZONES:
        px, py = mapper.zone_to_pixel(zone_name)
        assert 100 <= px <= 640
        assert 100 <= py <= 1060


def test_troop_vs_spell_clamping_and_offsets() -> None:
    cal = _sample_calibration()
    mapper = ZoneMapper(cal.arena_corners)

    # Troops cannot cross the river (y >= 16.5)
    tx, ty = mapper.zone_to_tile("left_bridge", offset=(0.0, -10.0), is_spell=False)
    assert ty == pytest.approx(16.5)
    assert tx == pytest.approx(3.5)

    # Spells can target the enemy half
    sx, sy = mapper.zone_to_tile("left_bridge", offset=(0.0, -10.0), is_spell=True)
    assert sy == pytest.approx(6.5)
    assert sx == pytest.approx(3.5)

    # Horizontal clamping
    cx, cy = clamp_tile(-5.0, 50.0, is_spell=False)
    assert cx == pytest.approx(0.5)
    assert cy == pytest.approx(31.5)


def test_calibration_roundtrip_and_resolution_drift(tmp_path: Path) -> None:
    cal = _sample_calibration()
    out = save_calibration(cal, tmp_path / "cal.json")
    loaded = load_calibration(out)
    assert loaded == cal
    assert loaded.hand_slot_center(0) == (190, 1150)

    assert check_resolution_drift(loaded, (720, 1280)) is None
    warn = check_resolution_drift(loaded, (1080, 1920))
    assert warn is not None
    assert "720x1280" in warn
    assert "1080x1920" in warn


def test_executors_dry_run_interface() -> None:
    cal = _sample_calibration()
    for backend in ("pc_emulator", "scrcpy"):
        ex = create_executor(backend, calibration=cal, dry_run=True)
        ex.select_card(2)
        ex.tap(370, 715)
        assert ex.recorded_taps == [(390, 1150), (370, 715)]

    with pytest.raises(ValueError):
        create_executor("unknown_backend")


def test_cli_tap_dry_run(tmp_path: Path) -> None:
    cal_path = save_calibration(_sample_calibration(), tmp_path / "cal.json")
    rc = main(["tap", "center", "--slot", "1", "--dry-run", "--calibration", str(cal_path)])
    assert rc == 0


def test_window_drift_and_verify_calibration(tmp_path: Path) -> None:
    import numpy as np

    cal = _sample_calibration()
    cal.window_rect = [100, 50, 720, 1280]
    assert check_window_drift(cal, [100, 50, 720, 1280]) is None

    pos_warn = check_window_drift(cal, [120, 50, 720, 1280])
    assert pos_warn is not None and "drift" in pos_warn.lower()

    size_warn = check_window_drift(cal, [100, 50, 800, 1280])
    assert size_warn is not None and "800x1280" in size_warn

    frame = np.zeros((1280, 720, 3), dtype=np.uint8)
    out_png = verify_calibration(cal, out_path=tmp_path / "verify.png", frame_bgr=frame)
    assert out_png.exists() and out_png.stat().st_size > 0


def test_cli_tap_all_zones_dry_run(tmp_path: Path) -> None:
    cal_path = save_calibration(_sample_calibration(), tmp_path / "cal.json")
    rc = main(["tap-all-zones", "--delay", "0", "--dry-run", "--calibration", str(cal_path)])
    assert rc == 0
