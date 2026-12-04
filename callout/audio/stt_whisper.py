"""Local faster-whisper tiny.en fallback recognizer."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from callout.audio.stt_vosk import SttResult


logger = logging.getLogger("callout.audio.whisper")


class WhisperFallback:
    """Offline faster-whisper tiny.en fallback for low-confidence or missing Vosk."""

    def __init__(self, model_size: str = "tiny.en") -> None:
        """Lazily prepare faster-whisper model configuration."""
        self.model_size = model_size
        self._model = None

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        try:
            from faster_whisper import WhisperModel  # type: ignore

            self._model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type="int8",
                local_files_only=True,
            )
            return True
        except Exception as exc:
            logger.info("faster-whisper fallback unavailable: %s", exc)
            return False

    def transcribe(
        self,
        audio_int16: np.ndarray,
        sample_rate: int = 16000,
    ) -> SttResult:
        """Transcribe a buffered int16 utterance locally."""
        if audio_int16.size == 0 or not self._ensure_loaded():
            return SttResult(text="", is_final=True, confidence=0.0)

        audio_f32 = audio_int16.astype(np.float32) / 32768.0
        segments, _ = self._model.transcribe(  # type: ignore[union-attr]
            audio_f32,
            language="en",
            beam_size=1,
            vad_filter=False,
        )
        texts: list[str] = []
        probs: list[float] = []
        for seg in segments:
            texts.append(seg.text.strip())
            probs.append(float(np.exp(getattr(seg, "avg_logprob", -0.5))))

        full_text = " ".join(t for t in texts if t).strip()
        conf = max(0.0, min(1.0, sum(probs) / len(probs))) if probs else 0.0
        return SttResult(text=full_text, is_final=True, confidence=conf)
