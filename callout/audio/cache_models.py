"""One-time offline model cache helper for Whisper tiny.en and Silero VAD."""

from __future__ import annotations

import logging
from typing import Callable, Optional


logger = logging.getLogger("callout.cache_models")


def cache_whisper_tiny_en() -> bool:
    """Download and cache faster-whisper tiny.en locally."""
    from faster_whisper import WhisperModel  # type: ignore

    WhisperModel("tiny.en", device="cpu", compute_type="int8", local_files_only=False)
    return True


def cache_silero_vad() -> bool:
    """Download and cache Silero VAD via torch.hub locally."""
    import torch

    torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        trust_repo=True,
        verbose=False,
    )
    return True


def cache_all(
    skip_whisper: bool = False,
    skip_silero: bool = False,
    whisper_fn: Optional[Callable[[], bool]] = None,
    silero_fn: Optional[Callable[[], bool]] = None,
) -> dict[str, bool]:
    """Cache optional offline models and return per-model success status."""
    results: dict[str, bool] = {}
    if not skip_whisper:
        fn_w = whisper_fn or cache_whisper_tiny_en
        try:
            results["whisper_tiny.en"] = bool(fn_w())
        except Exception as exc:
            logger.warning("Failed to cache Whisper tiny.en: %s", exc)
            results["whisper_tiny.en"] = False

    if not skip_silero:
        fn_s = silero_fn or cache_silero_vad
        try:
            results["silero_vad"] = bool(fn_s())
        except Exception as exc:
            logger.warning("Failed to cache Silero VAD: %s", exc)
            results["silero_vad"] = False

    return results
