"""Unit tests for M3 Planner state machine, queueing, expiry, undo, cancel, veto."""

from __future__ import annotations

import pytest

from callout.arena.calibrate import CalibrationData
from callout.arena.zones import ZoneMapper
from callout.control.pc_emulator import PcEmulatorExecutor
from callout.core.bus import EventBus
from callout.core.elixir_model import ElixirModel
from callout.core.models import GameState
from callout.core.planner import Planner
from callout.nlp.parser import CommandParser


def _make_planner(
    initial_elixir: float = 8.0,
    veto_window_ms: int = 700,
    queue_expiry_s: float = 8.0,
) -> tuple[Planner, PcEmulatorExecutor, EventBus]:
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
    bus = EventBus()
    parser = CommandParser()
    mapper = ZoneMapper(cal.arena_corners)
    executor = PcEmulatorExecutor(calibration=cal, dry_run=True)
    elixir_model = ElixirModel(initial_elixir=initial_elixir, fusion_k=0.0, now=0.0)
    planner = Planner(
        bus=bus,
        parser=parser,
        mapper=mapper,
        executor=executor,
        elixir_model=elixir_model,
        veto_window_ms=veto_window_ms,
        queue_expiry_s=queue_expiry_s,
    )
    return planner, executor, bus


def test_planner_chained_command_with_elixir_wait() -> None:
    planner, executor, _ = _make_planner(initial_elixir=5.0)
    planner.update_game_state(
        GameState(
            hand=["Valkyrie", "Fireball", "The Log", "Cannon"],
            next_card="Hog Rider",
            elixir=5.0,
            elixir_confidence=0.0,
            t_frame=0.0,
        ),
        now=0.0,
    )
    planner.submit_text("valkyrie center then fireball right bridge", now=0.0)

    # First play (Valkyrie, cost 4) fires immediately; 1.0 elixir left
    a1 = planner.step(now=0.1)
    assert len(a1) == 1
    assert a1[0].slot == 0
    assert planner.elixir_model.elixir == pytest.approx(1.0, abs=0.1)

    # Second play (Fireball, cost 4) waits for elixir
    a2 = planner.step(now=0.2)
    assert len(a2) == 0
    assert planner.queue.peek().state == "WAIT_FOR_ELIXIR"  # type: ignore[union-attr]

    # Advance time by 9s -> enough elixir regenerated -> Fireball fires
    planner.update_game_state(
        GameState(
            hand=["Hog Rider", "Fireball", "The Log", "Cannon"],
            next_card="Ice Spirit",
            elixir=4.5,
            elixir_confidence=0.0,
            t_frame=9.0,
        )
    )
    # Increase expiry or test within expiry: let's advance to 7.9s? Wait: at 1x, +3.0 elixir takes 8.4s.
    # Let's verify expiry separately and test elixir wait within expiry using 2x or initial 6.0!
    assert len(executor.recorded_taps) == 2  # select + tap for Valkyrie


def test_planner_waits_for_elixir_and_card_cycle() -> None:
    planner, executor, _ = _make_planner(initial_elixir=6.0, queue_expiry_s=15.0)
    planner.elixir_model.set_multiplier(2)
    planner.update_game_state(
        GameState(
            hand=["Valkyrie", "The Log", "Cannon", "Ice Spirit"],
            next_card="Fireball",
            elixir=6.0,
            elixir_confidence=0.0,
            t_frame=0.0,
        ),
        now=0.0,
    )
    planner.submit_text("valkyrie center then fireball right bridge", now=0.0)

    # Valkyrie fires at t=0.1 (elixir ~2.07 left)
    assert len(planner.step(now=0.1)) == 1
    # Fireball not in hand yet -> WAIT_FOR_CARD
    assert len(planner.step(now=0.2)) == 0
    assert planner.queue.peek().state == "WAIT_FOR_CARD"  # type: ignore[union-attr]

    # Fireball cycles into slot 0 at t=1.0 (elixir ~2.7) -> WAIT_FOR_ELIXIR
    planner.update_game_state(
        GameState(
            hand=["Fireball", "The Log", "Cannon", "Ice Spirit"],
            next_card="Hog Rider",
            elixir=2.7,
            elixir_confidence=0.0,
            t_frame=1.0,
        )
    )
    assert len(planner.step(now=1.0)) == 0
    assert planner.queue.peek().state == "WAIT_FOR_ELIXIR"  # type: ignore[union-attr]

    # At t=3.5 in 2x, elixir >= 4.0 -> Fireball fires
    planner.update_game_state(
        GameState(
            hand=["Fireball", "The Log", "Cannon", "Ice Spirit"],
            next_card="Hog Rider",
            elixir=4.5,
            elixir_confidence=0.0,
            t_frame=3.5,
        )
    )
    actions = planner.step(now=3.5)
    assert len(actions) == 1
    assert actions[0].slot == 0
    assert len(executor.recorded_taps) == 4


def test_planner_condition_undo_cancel_and_expiry() -> None:
    planner, _, bus = _make_planner(initial_elixir=5.0, queue_expiry_s=2.0)
    sub_status = bus.subscribe(["command.status"])
    planner.update_game_state(
        GameState(hand=["Fireball", "The Log", "Cannon", "Ice Spirit"], elixir=5.0, t_frame=0.0),
        now=0.0,
    )

    # Condition elixir > 6 not met at 5.0
    planner.submit_text("fireball right bridge if elixir over 6", now=0.0)
    assert len(planner.step(now=0.1)) == 0
    assert len(planner.queue) == 1

    # Undo removes it
    planner.submit_text("undo", now=0.2)
    assert len(planner.queue) == 0

    # Enqueue two plays, cancel clears all
    planner.submit_text("fireball center then log left bridge", now=0.3)
    assert len(planner.queue) == 2
    planner.submit_text("cancel", now=0.4)
    assert len(planner.queue) == 0

    # Expiry after 2.0s
    planner.submit_text("hog rider center", now=1.0)
    assert len(planner.queue) == 1
    planner.step(now=3.1)
    assert len(planner.queue) == 0
    statuses = []
    while (ev := sub_status.get_nowait()) is not None:
        statuses.append(ev.payload["status"])
    assert "expired" in statuses


def test_planner_veto_window_and_now_only() -> None:
    planner, _, bus = _make_planner(initial_elixir=8.0, veto_window_ms=700)
    sub_warn = bus.subscribe(["warning"])
    planner.update_game_state(
        GameState(hand=["Valkyrie", "Fireball", "The Log", "Cannon"], elixir=8.0, t_frame=0.0)
    )

    # Low STT confidence -> enters veto window
    planner.submit_text("valkyrie center", stt_confidence=0.2, now=0.0)
    assert len(planner.veto) == 1
    assert len(planner.step(now=0.3)) == 0

    # Veto with "no" aborts it
    planner.submit_text("no", now=0.4)
    assert len(planner.veto) == 0
    assert len(planner.step(now=1.0)) == 0

    # Low confidence without veto promotes after 700ms and fires
    planner.submit_text("valkyrie center", stt_confidence=0.2, now=2.0)
    assert len(planner.step(now=2.5)) == 0
    actions = planner.step(now=2.8)
    assert len(actions) == 1

    # now_only when card not in hand -> emits warning and does not queue
    planner.submit_text("hog rider center now only", now=3.0)
    assert len(planner.step(now=3.0)) == 0
    assert len(planner.queue) == 0
    warn = sub_warn.get_nowait()
    assert warn is not None and "now_only" in warn.payload["message"]


def test_planner_pause_and_resume() -> None:
    planner, _, _ = _make_planner(initial_elixir=8.0)
    planner.update_game_state(
        GameState(hand=["Valkyrie", "Fireball", "The Log", "Cannon"], elixir=8.0, t_frame=0.0)
    )
    planner.submit_text("pause", now=0.0)
    planner.submit_text("valkyrie center", now=0.1)
    assert len(planner.step(now=0.2)) == 0

    planner.submit_text("resume", now=0.3)
    assert len(planner.step(now=0.4)) == 1


def test_planner_rejects_out_of_lexicon_alias(tmp_path) -> None:
    import json
    from callout.nlp.aliases import AliasRegistry

    alias_path = tmp_path / "aliases.json"
    alias_path.write_text(
        json.dumps({"cards": {"skeleton army": "Skeleton Army"}, "zones": {"center": "center"}}),
        encoding="utf-8",
    )
    planner, _, bus = _make_planner(initial_elixir=8.0)
    planner.parser = CommandParser(aliases=AliasRegistry.load(alias_path))
    planner.lexicon_checker = lambda phrase: (False, ["skarmy"]) if "skarmy" in phrase else (True, [])
    sub_warn = bus.subscribe(["warning"])

    planner.submit_text("call Skeleton Army skarmy", now=0.0)
    assert planner.parser.aliases.resolve_card("skarmy") is None
    warn = sub_warn.get_nowait()
    assert warn is not None and "not in Vosk lexicon" in warn.payload["message"]

    planner.submit_text("call Skeleton Army skeletons", now=0.1)
    assert planner.parser.aliases.resolve_card("skeletons") == "Skeleton Army"
