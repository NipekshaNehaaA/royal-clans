"""Unit tests for M5 audio capture, VAD, Vosk grammar, PTT, and latency."""

from __future__ import annotations

import numpy as np

from callout.arena.calibrate import CalibrationData
from callout.arena.zones import ZoneMapper
from callout.audio.pipeline import AudioPipeline
from callout.audio.stt_vosk import (
    SttResult,
    build_grammar,
    filter_grammar_to_lexicon,
    find_oov_words,
    format_grammar_table,
    inspect_grammar_lexicon,
)
from callout.audio.vad import VoiceActivityDetector
from callout.control.pc_emulator import PcEmulatorExecutor
from callout.core.bus import EventBus
from callout.core.models import GameState
from callout.core.planner import Planner
from callout.input.hotkeys import PushToTalk
from callout.nlp.parser import CommandParser


class _FakeVosk:
    def __init__(self, partials: list[str], final_text: str, conf: float = 0.92) -> None:
        self._partials = list(partials)
        self._final_text = final_text
        self._conf = conf

    def accept_chunk(self, _pcm: bytes) -> SttResult | None:
        if self._partials:
            return SttResult(text=self._partials.pop(0), is_final=False, confidence=0.5)
        return None

    def final_result(self) -> SttResult:
        return SttResult(text=self._final_text, is_final=True, confidence=self._conf)


def _make_pipeline(vosk: object | None = None, ptt_enabled: bool = False) -> tuple[AudioPipeline, Planner, EventBus]:
    cal = CalibrationData(
        arena_corners=[[100, 100], [640, 100], [640, 1060], [100, 1060]],
        hand_slots=[[150, 1100, 80, 100], [250, 1100, 80, 100], [350, 1100, 80, 100], [450, 1100, 80, 100]],
        next_card=[50, 1120, 60, 80],
        elixir_bar=[150, 1220, 400, 24],
        screen_size=[720, 1280],
    )
    bus = EventBus()
    from callout.core.elixir_model import ElixirModel

    planner = Planner(
        bus=bus,
        parser=CommandParser(),
        mapper=ZoneMapper(cal.arena_corners),
        executor=PcEmulatorExecutor(calibration=cal, dry_run=True),
        elixir_model=ElixirModel(initial_elixir=9.0),
    )
    planner.update_game_state(
        GameState(hand=["Valkyrie", "Fireball", "The Log", "Cannon"], elixir=9.0, elixir_confidence=1.0),
    )
    pipeline = AudioPipeline(
        bus=bus,
        planner=planner,
        vad=VoiceActivityDetector(use_silero=False, hangover_chunks=2),
        vosk=vosk,  # type: ignore[arg-type]
        ptt=PushToTalk(enabled=ptt_enabled),
    )
    return pipeline, planner, bus


def test_vosk_grammar_contains_expected_words() -> None:
    grammar = build_grammar()
    assert "[unk]" == grammar[-1]
    for word in ("valkyrie", "skarmy", "hog", "bridge", "center", "then", "cancel", "undo"):
        assert word in grammar
    assert 60 <= len(grammar) <= 200


def test_vad_speech_start_and_end_hangover() -> None:
    vad = VoiceActivityDetector(use_silero=False, rms_threshold=0.01, hangover_chunks=2)
    loud = np.full(512, 4000, dtype=np.int16)
    quiet = np.zeros(512, dtype=np.int16)

    r1 = vad.process_chunk(loud)
    assert r1.speech_started is True and r1.is_speech is True

    r2 = vad.process_chunk(quiet)
    assert r2.speech_ended is False and r2.is_speech is True

    r3 = vad.process_chunk(quiet)
    assert r3.speech_ended is True and r3.is_speech is False


def test_audio_pipeline_partials_final_and_latency() -> None:
    fake_vosk = _FakeVosk(["valkyrie", "valkyrie center"], "valkyrie center")
    pipeline, planner, bus = _make_pipeline(vosk=fake_vosk)
    sub_partial = bus.subscribe(["audio.partial"])
    sub_final = bus.subscribe(["audio.final"])

    loud = np.full(512, 4000, dtype=np.int16)
    quiet = np.zeros(512, dtype=np.int16)

    assert pipeline.process_chunk(loud) is None
    assert pipeline.process_chunk(loud) is None
    assert pipeline.process_chunk(quiet) is None
    res = pipeline.process_chunk(quiet)

    assert res is not None and res.plan is not None
    actions = planner.step()
    assert len(actions) == 1

    summary = planner.tracker.summarize(res.plan.id)
    assert summary.total_ms is not None
    assert summary.total_ms < 450.0

    assert sub_partial.get_nowait() is not None
    assert sub_final.get_nowait() is not None


def test_push_to_talk_gating_and_typed_fallback() -> None:
    fake_vosk = _FakeVosk([], "valkyrie center")
    pipeline, planner, _ = _make_pipeline(vosk=fake_vosk, ptt_enabled=True)
    loud = np.full(512, 4000, dtype=np.int16)

    # Inactive PTT ignores audio
    assert pipeline.process_chunk(loud) is None
    assert len(planner.queue) == 0

    # Typed fallback works regardless of PTT
    res = pipeline.submit_typed("valkyrie center then fireball right bridge")
    assert res.plan is not None
    assert len(planner.step()) == 1
    assert len(planner.step()) == 1


def test_grammar_lexicon_filtering_and_noise_rejection() -> None:
    class _FakeModel:
        def vosk_model_find_word(self, word: str) -> int:
            return -1 if word in ("skarmy", "skellies", "unpause") else 10

    raw = ["hog", "skarmy", "unpause", "skeletons", "[unk]"]
    oov = find_oov_words(raw, _FakeModel())
    assert oov == ["skarmy", "unpause"]

    filtered = filter_grammar_to_lexicon(raw, _FakeModel())
    assert "skarmy" not in filtered
    assert "unpause" not in filtered
    assert "skeletons" in filtered
    assert filtered[-1] == "[unk]"

    # Low-confidence STT result is rejected so noise never queues a card
    noisy_vosk = _FakeVosk([], "valkyrie center", conf=0.20)
    pipeline, planner, bus = _make_pipeline(vosk=noisy_vosk)
    sub_warn = bus.subscribe(["warning"])
    loud = np.full(512, 4000, dtype=np.int16)
    quiet = np.zeros(512, dtype=np.int16)

    pipeline.process_chunk(loud)
    pipeline.process_chunk(quiet)
    res = pipeline.process_chunk(quiet)
    assert res is None
    assert len(planner.queue) == 0
    warn = sub_warn.get_nowait()
    assert warn is not None and "Rejected low-confidence" in warn.payload["message"]


def test_build_grammar_excludes_oov_and_inspect_table() -> None:
    class _FakeModel:
        def vosk_model_find_word(self, word: str) -> int:
            return -1 if word in ("skarmy", "skellies", "lb", "rb", "fb", "unpause") else 1

    filtered = build_grammar(model=_FakeModel())
    for oov in ("skarmy", "skellies", "lb", "rb", "fb", "unpause"):
        assert oov not in filtered
    assert "valkyrie" in filtered
    assert filtered[-1] == "[unk]"

    rows = inspect_grammar_lexicon(model=_FakeModel())
    table = format_grammar_table(rows)
    assert "in_lexicon" in table
    assert "skarmy" in table and "no" in table
    assert "Dropped" in table
