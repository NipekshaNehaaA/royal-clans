"""Local streaming Vosk STT with restricted command grammar."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Optional

from callout.nlp.aliases import AliasRegistry


logger = logging.getLogger("callout.audio.vosk")

DEFAULT_VOSK_MODEL_DIR = (
    Path(__file__).resolve().parent.parent / "models" / "vosk-model-small-en-us-0.15"
)

_EXTRA_GRAMMAR_WORDS: tuple[str, ...] = (
    "then",
    "and",
    "cancel",
    "clear",
    "queue",
    "undo",
    "pause",
    "resume",
    "unpause",
    "no",
    "abort",
    "stop",
    "now",
    "only",
    "call",
    "same",
    "spot",
    "other",
    "side",
    "slightly",
    "left",
    "right",
    "back",
    "a",
    "bit",
    "further",
    "up",
    "forward",
    "if",
    "elixir",
    "is",
    "over",
    "above",
    "greater",
    "than",
    "at",
    "least",
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "drop",
    "play",
    "put",
    "place",
    "use",
    "cast",
    "on",
    "the",
    "[unk]",
)


@dataclass(slots=True)
class SttResult:
    """Speech-to-text recognition result."""

    text: str
    is_final: bool
    confidence: float


@dataclass(slots=True)
class GrammarWordInfo:
    """Lexicon status and origin category for a grammar token."""

    word: str
    in_lexicon: bool
    source: str


def _grammar_word_sources(aliases: Optional[AliasRegistry] = None) -> dict[str, str]:
    reg = aliases or AliasRegistry.load()
    sources: dict[str, str] = {}

    for canonical in reg.cards.values():
        for tok in canonical.lower().split():
            sources.setdefault(tok, "card")
    for canonical in reg.zones.values():
        for tok in canonical.lower().replace("_", " ").split():
            sources.setdefault(tok, "zone")
    for tok in _EXTRA_GRAMMAR_WORDS:
        if tok != "[unk]":
            sources.setdefault(tok, "control")
    for alias_phrase in list(reg.cards.keys()) + list(reg.zones.keys()):
        for tok in alias_phrase.lower().split():
            sources.setdefault(tok, "alias")
    return sources


def build_grammar(
    aliases: Optional[AliasRegistry] = None,
    model: Optional[object] = None,
) -> list[str]:
    """Build a compact ~150-word Vosk grammar, excluding OOV words if model is given."""
    sources = _grammar_word_sources(aliases)
    ordered = sorted(sources.keys())
    if model is not None:
        return filter_grammar_to_lexicon(ordered, model)
    ordered.append("[unk]")
    return ordered


def inspect_grammar_lexicon(
    aliases: Optional[AliasRegistry] = None,
    model: Optional[object] = None,
) -> list[GrammarWordInfo]:
    """Return per-word lexicon membership and source category."""
    sources = _grammar_word_sources(aliases)
    finder = getattr(model, "vosk_model_find_word", None) if model is not None else None
    rows: list[GrammarWordInfo] = []
    for word in sorted(sources.keys()):
        in_lex = True if finder is None else (int(finder(word)) >= 0)
        rows.append(GrammarWordInfo(word=word, in_lexicon=in_lex, source=sources[word]))
    return rows


def format_grammar_table(rows: list[GrammarWordInfo]) -> str:
    """Format GrammarWordInfo rows into an aligned table plus dropped summary."""
    lines = [
        f"{'word':<18} {'in_lexicon':<11} {'source'}",
        "-" * 42,
    ]
    dropped: list[str] = []
    for r in rows:
        yn = "yes" if r.in_lexicon else "no"
        lines.append(f"{r.word:<18} {yn:<11} {r.source}")
        if not r.in_lexicon:
            dropped.append(f"{r.word} ({r.source})")
    lines.append("-" * 42)
    lines.append(
        f"Total: {len(rows)} | In-lexicon: {len(rows) - len(dropped)} | "
        f"Dropped ({len(dropped)}): {', '.join(dropped) if dropped else 'none'}"
    )
    return "\n".join(lines)


def find_oov_words(
    words: list[str],
    model: object,
) -> list[str]:
    """Return words from `words` that are missing from the Vosk model lexicon."""
    oov: list[str] = []
    finder = getattr(model, "vosk_model_find_word", None)
    if finder is None:
        return oov
    for w in words:
        if w == "[unk]":
            continue
        if int(finder(w)) < 0:
            oov.append(w)
    return oov


def filter_grammar_to_lexicon(
    words: list[str],
    model: object,
) -> list[str]:
    """Remove out-of-lexicon words from grammar while preserving '[unk]'."""
    oov = set(find_oov_words(words, model))
    filtered = [w for w in words if w != "[unk]" and w not in oov]
    filtered.append("[unk]")
    return filtered


class VoskRecognizer:
    """Streaming Vosk recognizer with restricted grammar and partials."""

    def __init__(
        self,
        model_dir: Path = DEFAULT_VOSK_MODEL_DIR,
        sample_rate: int = 16000,
        grammar: Optional[list[str]] = None,
    ) -> None:
        """Load local Vosk model and initialize KaldiRecognizer if available."""
        self.sample_rate = sample_rate
        self.raw_grammar = grammar or build_grammar()
        self.grammar = list(self.raw_grammar)
        self.oov_words: list[str] = []
        self._model = None
        self._rec = None
        self._last_partial = ""

        if not model_dir.exists():
            logger.info("Vosk model dir not found at %s", model_dir)
            return
        try:
            from vosk import KaldiRecognizer, Model, SetLogLevel  # type: ignore

            SetLogLevel(-1)
            model = Model(str(model_dir))
            self._model = model
            self.oov_words = find_oov_words(self.raw_grammar, model)
            if self.oov_words:
                logger.info("Filtered %d OOV words from Vosk grammar: %s", len(self.oov_words), self.oov_words)
            self.grammar = filter_grammar_to_lexicon(self.raw_grammar, model)
            self._rec = KaldiRecognizer(model, float(sample_rate), json.dumps(self.grammar))
            self._rec.SetWords(True)
        except Exception as exc:
            logger.warning("Failed to initialize Vosk: %s", exc)
            self._rec = None

    def is_in_lexicon(self, phrase: str) -> tuple[bool, list[str]]:
        """Check whether every word in `phrase` exists in the Vosk lexicon."""
        tokens = [t.strip().lower() for t in phrase.split() if t.strip()]
        if not tokens or self._model is None:
            return (True, [])
        oov = find_oov_words(tokens, self._model)
        return (len(oov) == 0, oov)

    @property
    def available(self) -> bool:
        """Return True when the local Vosk recognizer is loaded."""
        return self._rec is not None

    def accept_chunk(self, pcm_bytes: bytes) -> Optional[SttResult]:
        """Feed PCM int16 bytes and return a final or changed partial SttResult."""
        if self._rec is None:
            return None
        if self._rec.AcceptWaveform(pcm_bytes):
            self._last_partial = ""
            return self._parse_final(self._rec.Result())
        partial_json = json.loads(self._rec.PartialResult())
        partial = str(partial_json.get("partial", "")).strip()
        if partial and partial != self._last_partial:
            self._last_partial = partial
            return SttResult(text=partial, is_final=False, confidence=0.5)
        return None

    def final_result(self) -> SttResult:
        """Flush and return the final SttResult for the current utterance."""
        self._last_partial = ""
        if self._rec is None:
            return SttResult(text="", is_final=True, confidence=0.0)
        return self._parse_final(self._rec.FinalResult())

    @staticmethod
    def _parse_final(raw_json: str) -> SttResult:
        data = json.loads(raw_json)
        text = str(data.get("text", "")).replace("[unk]", "").strip()
        words = data.get("result", [])
        if words:
            confs = [float(w.get("conf", 0.8)) for w in words if w.get("word") != "[unk]"]
            conf = sum(confs) / len(confs) if confs else 0.0
        else:
            conf = 0.85 if text else 0.0
        return SttResult(text=text, is_final=True, confidence=conf)
