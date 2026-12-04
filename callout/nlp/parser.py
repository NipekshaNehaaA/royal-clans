"""Rule-based command parser with rapidfuzz (and difflib fallback)."""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import re
import time
from typing import Optional
import uuid

from callout.core.models import Plan, Play, PlayMode
from callout.nlp.aliases import AliasRegistry
from callout.nlp.confidence import combine_confidence
from callout.nlp.normalizer import normalize_text

try:
    from rapidfuzz import fuzz as _rf_fuzz  # type: ignore
except ImportError:
    _rf_fuzz = None


def _similarity(a: str, b: str) -> float:
    """Return normalized similarity score in [0.0, 1.0]."""
    if _rf_fuzz is not None:
        return float(_rf_fuzz.ratio(a, b)) / 100.0
    return SequenceMatcher(None, a, b).ratio()


_MIRROR_ZONES: dict[str, str] = {
    "left_bridge": "right_bridge",
    "right_bridge": "left_bridge",
    "left_princess": "right_princess",
    "right_princess": "left_princess",
    "back_left": "back_right",
    "back_right": "back_left",
}

_RELATIVE_OFFSETS: list[tuple[str, tuple[float, float]]] = [
    ("slightly left", (-2.0, 0.0)),
    ("slightly right", (2.0, 0.0)),
    ("back a bit", (0.0, 2.0)),
    ("further back", (0.0, 2.0)),
    ("up a bit", (0.0, -2.0)),
    ("forward a bit", (0.0, -2.0)),
]

_GLOBAL_COMMANDS: dict[str, str] = {
    "cancel": "cancel",
    "clear": "cancel",
    "clear queue": "cancel",
    "undo": "undo",
    "pause": "pause",
    "resume": "resume",
    "unpause": "resume",
    "no": "veto",
    "abort": "veto",
    "stop": "veto",
}


@dataclass(slots=True)
class ControlCommand:
    """Global control or alias-management command."""

    action: str
    raw_text: str
    args: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class ParseResult:
    """Result of parsing a voice or text utterance."""

    plan: Optional[Plan] = None
    control: Optional[ControlCommand] = None
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.plan is not None or self.control is not None


class CommandParser:
    """Parses normalized natural callouts into Plans or ControlCommands."""

    def __init__(
        self,
        aliases: Optional[AliasRegistry] = None,
        min_match_score: float = 0.62,
        single_word_min_stt_confidence: float = 0.85,
    ) -> None:
        """Initialize parser with an AliasRegistry and fuzzy-match threshold."""
        self.aliases = aliases or AliasRegistry.load()
        self.min_match_score = min_match_score
        self.single_word_min_stt_confidence = single_word_min_stt_confidence
        self.last_target: Optional[tuple[str, tuple[float, float]]] = None

    def parse(
        self,
        raw_text: str,
        stt_confidence: float = 1.0,
        t_speech_end: Optional[float] = None,
    ) -> ParseResult:
        """Parse raw text into a Plan, a ControlCommand, or an error."""
        ts = t_speech_end if t_speech_end is not None else time.perf_counter()
        norm_full = normalize_text(raw_text)
        if not norm_full:
            return ParseResult(error="Empty command")

        if norm_full in _GLOBAL_COMMANDS:
            return ParseResult(
                control=ControlCommand(
                    action=_GLOBAL_COMMANDS[norm_full],
                    raw_text=raw_text,
                )
            )

        alias_cmd = self._try_parse_alias_command(norm_full, raw_text)
        if alias_cmd is not None:
            return ParseResult(control=alias_cmd)

        clauses = [
            c.strip()
            for c in re.split(r",|\b(?:and\s+then|then)\b", raw_text, flags=re.IGNORECASE)
            if c.strip()
        ]
        plays: list[Play] = []
        confidences: list[float] = []

        for clause in clauses:
            play, err = self._parse_clause(clause, stt_confidence)
            if err is not None or play is None:
                return ParseResult(error=err or f"Could not parse clause: {clause!r}")
            plays.append(play)
            confidences.append(play.confidence)
            self.last_target = (play.zone, play.offset)

        plan_conf = min(confidences) if confidences else 0.0
        plan = Plan(
            id=uuid.uuid4().hex[:8],
            plays=plays,
            raw_text=raw_text,
            confidence=plan_conf,
            t_speech_end=ts,
        )
        return ParseResult(plan=plan)

    def _try_parse_alias_command(
        self,
        norm_full: str,
        raw_text: str,
    ) -> Optional[ControlCommand]:
        """Match 'call <card> <alias>' voice/text command."""
        m = re.match(r"^call\s+(.+)$", norm_full)
        if not m:
            return None
        rest = m.group(1).strip()
        tokens = rest.split()
        if len(tokens) < 2:
            return None

        best_card: Optional[str] = None
        best_alias = ""
        best_score = 0.0
        for split_idx in range(len(tokens) - 1, 0, -1):
            card_phrase = " ".join(tokens[:split_idx])
            alias_phrase = " ".join(tokens[split_idx:])
            card, score = self._match_card(card_phrase)
            if card is not None and score > best_score:
                best_score = score
                best_card = card
                best_alias = alias_phrase

        if best_card is not None and best_score >= 0.80:
            return ControlCommand(
                action="add_alias",
                raw_text=raw_text,
                args={"card": best_card, "alias": best_alias},
            )
        return None

    def _parse_clause(
        self,
        clause: str,
        stt_confidence: float,
    ) -> tuple[Optional[Play], Optional[str]]:
        norm = normalize_text(clause, strip_fillers=True)
        if not norm:
            return None, f"Empty clause: {clause!r}"

        mode: PlayMode = "queue"
        if re.search(r"\bnow\s+only\b", norm):
            mode = "now_only"
            norm = re.sub(r"\bnow\s+only\b", " ", norm).strip()

        condition: Optional[str] = None
        cond_match = re.search(
            r"\bif\s+(?:elixir\s+)?(?:is\s+)?(?:(over|above|greater\s+than)|(at\s+least))\s+(\d+(?:\.\d+)?)\b",
            norm,
        )
        if cond_match:
            val = cond_match.group(3)
            op = ">=" if cond_match.group(2) else ">"
            condition = f"elixir{op}{val}"
            norm = (norm[: cond_match.start()] + " " + norm[cond_match.end() :]).strip()

        same_spot = False
        if re.search(r"\bsame\s+spot\b", norm):
            same_spot = True
            norm = re.sub(r"\bsame\s+spot\b", " ", norm).strip()

        other_side = False
        if re.search(r"\bother\s+side\b", norm):
            other_side = True
            norm = re.sub(r"\bother\s+side\b", " ", norm).strip()

        dx, dy = 0.0, 0.0
        for phrase, (ox, oy) in _RELATIVE_OFFSETS:
            if phrase in norm:
                dx += ox
                dy += oy
                norm = norm.replace(phrase, " ").strip()

        norm = " ".join(norm.split())
        card, card_score, remaining, card_phrase = self._extract_card(norm)
        if card is None:
            return None, f"Unknown card in {clause!r}"

        zone: Optional[str] = None
        zone_score = 1.0
        zone_phrase = ""
        if remaining:
            zone, zone_score = self._match_zone(remaining)
            zone_phrase = remaining

        if zone is None and (same_spot or other_side) and self.last_target is not None:
            prev_zone, prev_offset = self.last_target
            if other_side:
                zone = _MIRROR_ZONES.get(prev_zone, prev_zone)
                dx += -prev_offset[0]
                dy += prev_offset[1]
            else:
                zone = prev_zone
                dx += prev_offset[0]
                dy += prev_offset[1]
        elif zone is not None and other_side:
            zone = _MIRROR_ZONES.get(zone, zone)

        if zone is None:
            return None, f"Unknown zone in {clause!r}"

        used_single_word_alias = (
            (len(card_phrase.split()) == 1 and card_phrase != card.lower())
            or (bool(zone_phrase) and len(zone_phrase.split()) == 1 and zone_phrase != zone.replace("_", " "))
        )
        if used_single_word_alias and stt_confidence < self.single_word_min_stt_confidence:
            return (
                None,
                f"Single-word alias requires STT confidence >= {self.single_word_min_stt_confidence:.2f} "
                f"(got {stt_confidence:.2f})",
            )

        match_score = min(card_score, zone_score)
        conf = combine_confidence(stt_confidence, match_score)
        return (
            Play(
                card=card,
                zone=zone,
                offset=(dx, dy),
                condition=condition,
                mode=mode,
                confidence=conf,
            ),
            None,
        )

    def _extract_card(self, norm: str) -> tuple[Optional[str], float, str, str]:
        tokens = norm.split()
        if not tokens:
            return None, 0.0, "", ""

        best_card: Optional[str] = None
        best_score = 0.0
        best_split = 0
        best_phrase = ""

        max_len = min(3, len(tokens))
        for length in range(max_len, 0, -1):
            candidate = " ".join(tokens[:length])
            card, score = self._match_card(candidate)
            if card is not None and (
                score > best_score or (score == best_score and length > best_split)
            ):
                best_card = card
                best_score = score
                best_split = length
                best_phrase = candidate

        if best_card is None or best_score < self.min_match_score:
            return None, 0.0, norm, ""
        remaining = " ".join(tokens[best_split:])
        return best_card, best_score, remaining, best_phrase

    def _match_card(self, phrase: str) -> tuple[Optional[str], float]:
        exact = self.aliases.resolve_card(phrase)
        if exact is not None:
            return exact, 1.0

        best_card: Optional[str] = None
        best_score = 0.0
        for alias_key, canonical in self.aliases.cards.items():
            score = _similarity(phrase, alias_key)
            if score > best_score:
                best_score = score
                best_card = canonical
        if best_score < self.min_match_score:
            return None, best_score
        return best_card, best_score

    def _match_zone(self, phrase: str) -> tuple[Optional[str], float]:
        exact = self.aliases.resolve_zone(phrase)
        if exact is not None:
            return exact, 1.0

        best_zone: Optional[str] = None
        best_score = 0.0
        for alias_key, canonical in self.aliases.zones.items():
            score = _similarity(phrase, alias_key)
            if score > best_score:
                best_score = score
                best_zone = canonical
        if best_score < self.min_match_score:
            return None, best_score
        return best_zone, best_score
