"""Unit tests for M3 NLU normalizer, aliases, confidence, and parser."""

from __future__ import annotations

from callout.nlp.aliases import AliasRegistry
from callout.nlp.confidence import combine_confidence, is_low_confidence
from callout.nlp.normalizer import normalize_text
from callout.nlp.parser import CommandParser


def test_normalizer_and_aliases() -> None:
    assert normalize_text("Fireball, if elixir over six!") == "fireball if elixir over 6"
    aliases = AliasRegistry.load()
    assert aliases.resolve_card("skarmy") == "Skeleton Army"
    assert aliases.resolve_card("hog") == "Hog Rider"
    assert aliases.resolve_card("log") == "The Log"
    assert aliases.resolve_zone("rb") == "right_bridge"


def test_parser_chaining_and_aliases() -> None:
    parser = CommandParser()
    res = parser.parse("Valkyrie center, then Fireball right bridge")
    assert res.ok and res.plan is not None
    assert len(res.plan.plays) == 2
    p0, p1 = res.plan.plays
    assert p0.card == "Valkyrie" and p0.zone == "center"
    assert p1.card == "Fireball" and p1.zone == "right_bridge"


def test_parser_relatives() -> None:
    parser = CommandParser()
    r1 = parser.parse("hog left bridge")
    assert r1.plan is not None
    assert r1.plan.plays[0].zone == "left_bridge"

    r2 = parser.parse("skarmy same spot")
    assert r2.plan is not None
    assert r2.plan.plays[0].zone == "left_bridge"

    r3 = parser.parse("valk other side")
    assert r3.plan is not None
    assert r3.plan.plays[0].zone == "right_bridge"

    r4 = parser.parse("musk center slightly left back a bit")
    assert r4.plan is not None
    assert r4.plan.plays[0].zone == "center"
    assert r4.plan.plays[0].offset == (-2.0, 2.0)


def test_parser_conditions_and_now_only() -> None:
    parser = CommandParser()
    res = parser.parse("Fireball right bridge if elixir over six")
    assert res.plan is not None
    play = res.plan.plays[0]
    assert play.card == "Fireball"
    assert play.zone == "right_bridge"
    assert play.condition == "elixir>6"
    assert play.mode == "queue"

    res_now = parser.parse("log left bridge now only")
    assert res_now.plan is not None
    assert res_now.plan.plays[0].mode == "now_only"


def test_parser_global_commands_and_dynamic_alias() -> None:
    parser = CommandParser()
    assert parser.parse("cancel").control.action == "cancel"  # type: ignore[union-attr]
    assert parser.parse("undo").control.action == "undo"  # type: ignore[union-attr]
    assert parser.parse("pause").control.action == "pause"  # type: ignore[union-attr]
    assert parser.parse("resume").control.action == "resume"  # type: ignore[union-attr]
    assert parser.parse("no").control.action == "veto"  # type: ignore[union-attr]

    alias_res = parser.parse("call Skeleton Army bony bois")
    assert alias_res.control is not None
    assert alias_res.control.action == "add_alias"
    assert alias_res.control.args == {"card": "Skeleton Army", "alias": "bony bois"}


def test_confidence_scoring() -> None:
    high = combine_confidence(0.95, 1.0)
    low = combine_confidence(0.40, 0.65)
    assert not is_low_confidence(high)
    assert is_low_confidence(low)


def test_single_word_alias_confidence_gate() -> None:
    parser = CommandParser(single_word_min_stt_confidence=0.85)

    for phrase in ("ice center", "spirit center", "log mid", "valkyrie king"):
        low_res = parser.parse(phrase, stt_confidence=0.70)
        assert not low_res.ok and low_res.error is not None
        assert "Single-word alias" in low_res.error

        high_res = parser.parse(phrase, stt_confidence=0.90)
        assert high_res.ok and high_res.plan is not None

    # Multi-word canonical phrase is allowed at 0.70
    multi = parser.parse("ice spirit center", stt_confidence=0.70)
    assert multi.ok and multi.plan is not None
