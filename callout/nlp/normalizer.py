"""Text normalization utilities for voice and typed callouts."""

from __future__ import annotations

import re


_NUMBER_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}

_FILLER_WORDS = frozenset({"please", "drop", "play", "put", "place", "use", "cast", "at", "on", "the"})


def normalize_text(text: str, strip_fillers: bool = False) -> str:
    """Lowercase, strip punctuation, normalize number words and whitespace."""
    cleaned = text.lower().strip()
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    tokens = cleaned.split()
    out: list[str] = []
    for tok in tokens:
        mapped = _NUMBER_WORDS.get(tok, tok)
        if strip_fillers and mapped in _FILLER_WORDS:
            continue
        out.append(mapped)
    return " ".join(out)
