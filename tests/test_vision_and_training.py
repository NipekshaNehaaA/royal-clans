"""Unit tests for M4 vision pipeline and training/ONNX export."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from callout.arena.calibrate import CalibrationData
from callout.core.bus import EventBus
from callout.core.settings import DEFAULT_DECK
from callout.training.capture_templates import save_card_template
from callout.training.collect_slots import (
    extract_slots_from_frame,
    next_match_dir,
    should_keep_slot_crop,
)
from callout.training.export_onnx import export_model_to_onnx
from callout.training.train_card_cnn import (
    load_dataset_dir,
    load_split_by_match,
    main as train_main,
    train_card_cnn,
)
from callout.vision.cycle import CycleTracker
from callout.vision.elixir import ElixirReader
from callout.vision.hand import HandReader, OnnxCardClassifier, TemplateMatcher
from callout.vision.state import VisionPipeline, draw_debug_overlay


def _make_elixir_bar(fill_ratio: float, width: int = 200, height: int = 20) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    fill_w = int(round(width * fill_ratio))
    if fill_w > 0:
        # Magenta/pink in BGR (H~150 in OpenCV HSV)
        img[:, :fill_w] = (200, 40, 220)
    return img


def _make_card_img(bgr: tuple[int, int, int], pattern_x: int) -> np.ndarray:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :] = bgr
    cv2.circle(img, (pattern_x, 32), 14, (255, 255, 255), -1)
    return img


def test_elixir_reader_synthetic_bars() -> None:
    reader = ElixirReader()
    e0, c0 = reader.read(_make_elixir_bar(0.0))
    assert e0 == pytest.approx(0.0, abs=0.2)
    assert c0 > 0.5

    e5, c5 = reader.read(_make_elixir_bar(0.5))
    assert e5 == pytest.approx(5.0, abs=0.2)
    assert c5 > 0.8

    e10, c10 = reader.read(_make_elixir_bar(1.0))
    assert e10 == pytest.approx(10.0, abs=0.2)
    assert c10 > 0.8


def test_hand_reader_template_matching_and_fallback() -> None:
    matcher = TemplateMatcher()
    hog_img = _make_card_img((20, 80, 200), 20)
    valk_img = _make_card_img((200, 80, 20), 44)
    matcher.add_template("Hog Rider", hog_img)
    matcher.add_template("Valkyrie", valk_img)

    # Non-existent ONNX forces template fallback
    classifier = OnnxCardClassifier(
        onnx_path=Path("nonexistent.onnx"),
        classes_path=Path("nonexistent.json"),
    )
    reader = HandReader(classifier=classifier, matcher=matcher)

    pred = reader.read_slot(hog_img)
    assert pred.label == "Hog Rider"
    assert pred.used_fallback is True
    assert pred.uncertain is False
    assert pred.confidence > 0.9

    noise = np.zeros((64, 64, 3), dtype=np.uint8)
    uncertain_pred = reader.read_slot(noise)
    assert uncertain_pred.uncertain is True


def test_cycle_tracker_prediction() -> None:
    tracker = CycleTracker(DEFAULT_DECK)
    hand1 = ["Hog Rider", "Valkyrie", "Fireball", "The Log"]
    nxt1 = tracker.update(hand1, observed_next="Skeleton Army")
    assert nxt1 == "Skeleton Army"

    # Hog Rider is played; Skeleton Army enters hand; next card comes from offhand queue
    hand2 = ["Skeleton Army", "Valkyrie", "Fireball", "The Log"]
    nxt2 = tracker.update(hand2, observed_next=None)
    assert nxt2 == "Musketeer"


def test_vision_pipeline_process_frame_and_overlay() -> None:
    cal = CalibrationData(
        arena_corners=[[0, 0], [300, 0], [300, 500], [0, 500]],
        hand_slots=[
            [10, 400, 64, 64],
            [80, 400, 64, 64],
            [150, 400, 64, 64],
            [220, 400, 64, 64],
        ],
        next_card=[10, 320, 64, 64],
        elixir_bar=[10, 480, 200, 20],
        screen_size=[320, 520],
    )
    matcher = TemplateMatcher()
    hog = _make_card_img((20, 80, 200), 20)
    valk = _make_card_img((200, 80, 20), 44)
    matcher.add_template("Hog Rider", hog)
    matcher.add_template("Valkyrie", valk)

    frame = np.zeros((520, 320, 3), dtype=np.uint8)
    frame[400:464, 10:74] = hog
    frame[400:464, 80:144] = valk
    frame[480:500, 10:150] = (200, 40, 220)  # 70% of 200px = 7.0 elixir

    bus = EventBus()
    sub = bus.subscribe(["vision.state"])
    pipeline = VisionPipeline(
        calibration=cal,
        deck=DEFAULT_DECK,
        bus=bus,
        hand_reader=HandReader(
            classifier=OnnxCardClassifier(Path("x.onnx"), Path("x.json")),
            matcher=matcher,
        ),
    )
    state = pipeline.process_frame(frame, t_frame=1.23)
    assert state.hand[0] == "Hog Rider"
    assert state.hand[1] == "Valkyrie"
    assert state.elixir == pytest.approx(7.0, abs=0.3)
    assert sub.get_nowait() is not None

    overlay = draw_debug_overlay(frame, cal, state, pipeline.last_predictions)
    assert overlay.shape == frame.shape


def test_training_collect_train_and_export_onnx(tmp_path: Path) -> None:
    cal = CalibrationData(
        arena_corners=[[0, 0], [300, 0], [300, 500], [0, 500]],
        hand_slots=[[10, 10, 64, 64], [80, 10, 64, 64], [150, 10, 64, 64], [220, 10, 64, 64]],
        next_card=[10, 90, 64, 64],
        elixir_bar=[10, 170, 200, 20],
        screen_size=[320, 220],
    )
    frame = np.zeros((220, 320, 3), dtype=np.uint8)
    saved = extract_slots_from_frame(frame, cal, tmp_path / "crops", label="empty", prefix="f1")
    assert len(saved) == 5

    # Create a tiny synthetic 2-class dataset and train + export ONNX
    data_dir = tmp_path / "dataset"
    (data_dir / "Hog Rider").mkdir(parents=True)
    (data_dir / "Valkyrie").mkdir(parents=True)
    for i in range(6):
        cv2.imwrite(str(data_dir / "Hog Rider" / f"{i}.png"), _make_card_img((20, 80, 200), 20))
        cv2.imwrite(str(data_dir / "Valkyrie" / f"{i}.png"), _make_card_img((200, 80, 20), 44))

    x, y, classes = load_dataset_dir(data_dir)
    assert classes == ["Hog Rider", "Valkyrie"]
    report = train_card_cnn(x, y, classes, out_dir=tmp_path / "models", epochs=6, batch_size=4)
    assert report.pt_path.exists()
    assert report.classes_path.exists()
    assert report.val_accuracy >= 0.5

    onnx_path = export_model_to_onnx(
        pt_path=report.pt_path,
        classes_path=report.classes_path,
        onnx_path=tmp_path / "models" / "card_cnn.onnx",
    )
    assert onnx_path.exists()
    assert onnx_path.stat().st_size > 0


def test_capture_templates_and_threshold_scoring(tmp_path: Path) -> None:
    tdir = tmp_path / "templates"
    hog_aff = _make_card_img((20, 80, 200), 20)
    hog_dim = (hog_aff * 0.45).astype(np.uint8)

    p_aff = save_card_template(hog_aff, tdir, "Hog Rider", state="affordable")
    p_dim = save_card_template(hog_dim, tdir, "Hog Rider", state="dimmed")
    assert p_aff.name == "Hog Rider.png"
    assert p_dim.name == "Hog Rider_dim.png"

    matcher = TemplateMatcher()
    loaded = matcher.load_dir(tdir)
    assert loaded == 2

    reader = HandReader(
        classifier=OnnxCardClassifier(Path("none.onnx"), Path("none.json")),
        matcher=matcher,
        template_threshold=0.80,
    )
    pred_dim = reader.read_slot(hog_dim)
    assert pred_dim.label == "Hog Rider"
    assert pred_dim.confidence >= 0.80
    assert pred_dim.uncertain is False

    # Unrelated pattern falls below template_threshold -> uncertain=True
    other = _make_card_img((220, 220, 10), 50)
    pred_other = reader.read_slot(other)
    assert pred_other.uncertain is True


def test_collect_slots_filters_and_match_folders(tmp_path: Path) -> None:
    m1 = next_match_dir(tmp_path)
    m2 = next_match_dir(tmp_path)
    assert m1.name == "match_01"
    assert m2.name == "match_02"

    base = np.full((64, 64, 3), 100, dtype=np.uint8)
    same = base.copy()
    slight_change = np.full((64, 64, 3), 110, dtype=np.uint8)
    huge_anim = np.full((64, 64, 3), 240, dtype=np.uint8)

    assert should_keep_slot_crop(base, None) == (True, "ok")
    assert should_keep_slot_crop(same, base) == (False, "duplicate")
    assert should_keep_slot_crop(slight_change, base) == (True, "ok")
    assert should_keep_slot_crop(huge_anim, base) == (False, "animation")


def test_split_by_match_cm_png_and_accuracy_gate(tmp_path: Path) -> None:
    data_dir = tmp_path / "dataset"
    for match_name in ("match_01", "match_02"):
        for cls_name, bgr, px in (("Hog Rider", (20, 80, 200), 20), ("Valkyrie", (200, 80, 20), 44)):
            out = data_dir / match_name / cls_name
            out.mkdir(parents=True)
            for i in range(4):
                cv2.imwrite(str(out / f"{i}.png"), _make_card_img(bgr, px))

    x_tr, y_tr, x_te, y_te, classes = load_split_by_match(data_dir)
    assert classes == ["Hog Rider", "Valkyrie"]
    assert len(x_tr) == 8 and len(x_te) == 8

    # Make one held-out sample ambiguous so accuracy < 0.97 -> refuses export without --force
    cv2.imwrite(
        str(data_dir / "match_02" / "Hog Rider" / "0.png"),
        _make_card_img((200, 80, 20), 44),
    )

    models_dir = tmp_path / "models"
    rc_refuse = train_main(["--data", str(data_dir), "--out", str(models_dir), "--epochs", "4"])
    assert rc_refuse == 2
    assert (models_dir / "confusion_matrix.png").exists()
    assert not (models_dir / "card_cnn.onnx").exists()

    # With --force, exports ONNX even if accuracy < 0.97
    rc_force = train_main(["--data", str(data_dir), "--out", str(models_dir), "--epochs", "4", "--force"])
    assert rc_force == 0
    assert (models_dir / "card_cnn.onnx").exists()
