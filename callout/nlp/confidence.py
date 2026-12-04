"""Confidence scoring helpers combining STT and fuzzy-match scores."""

from __future__ import annotations


def combine_confidence(
    stt_confidence: float,
    match_score: float,
    stt_weight: float = 0.45,
) -> float:
    """Combine STT confidence [0..1] and NLU match score [0..1]."""
    stt = max(0.0, min(1.0, float(stt_confidence)))
    nlu = max(0.0, min(1.0, float(match_score)))
    w = max(0.0, min(1.0, float(stt_weight)))
    return (w * stt) + ((1.0 - w) * nlu)


def is_low_confidence(confidence: float, threshold: float = 0.70) -> bool:
    """Return True when combined confidence falls below the veto threshold."""
    return confidence < threshold
