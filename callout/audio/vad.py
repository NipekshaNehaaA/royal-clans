"""Voice Activity Detection (Silero VAD with RMS energy-gate fallback)."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Optional

import numpy as np


logger = logging.getLogger("callout.audio.vad")


@dataclass(slots=True)
class VadResult:
    """Per-chunk VAD decision."""

    is_speech: bool
    speech_started: bool
    speech_ended: bool
    probability: float


class VoiceActivityDetector:
    """Detects speech start/end with hangover smoothing."""

    def __init__(
        self,
        sample_rate: int = 16000,
        threshold: float = 0.5,
        rms_threshold: float = 0.015,
        hangover_chunks: int = 6,
        use_silero: bool = True,
    ) -> None:
        """Initialize VAD with optional local Silero model or RMS fallback."""
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.rms_threshold = rms_threshold
        self.hangover_chunks = hangover_chunks
        self._in_speech = False
        self._silence_count = 0
        self._silero_model = None

        if use_silero:
            try:
                import torch

                model, _ = torch.hub.load(
                    repo_or_dir="snakers4/silero-vad",
                    model="silero_vad",
                    trust_repo=True,
                    verbose=False,
                )
                model.eval()
                self._silero_model = model
            except Exception as exc:
                logger.info("Silero VAD unavailable locally (%s); using RMS VAD fallback.", exc)
                self._silero_model = None

    def reset(self) -> None:
        """Reset speech state between utterances."""
        self._in_speech = False
        self._silence_count = 0
        if self._silero_model is not None and hasattr(self._silero_model, "reset_states"):
            self._silero_model.reset_states()

    def _speech_probability(self, chunk_int16: np.ndarray) -> float:
        pcm_f32 = chunk_int16.astype(np.float32) / 32768.0
        if self._silero_model is not None:
            import torch

            with torch.no_grad():
                tensor = torch.from_numpy(pcm_f32)
                prob = float(self._silero_model(tensor, self.sample_rate).item())
                return prob

        rms = float(np.sqrt(np.mean(pcm_f32 * pcm_f32))) if pcm_f32.size else 0.0
        if self.rms_threshold <= 0:
            return 1.0 if rms > 0 else 0.0
        return min(1.0, rms / (self.rms_threshold * 2.0))

    def process_chunk(self, chunk_int16: np.ndarray) -> VadResult:
        """Process one audio chunk and emit speech_started / speech_ended edges."""
        prob = self._speech_probability(chunk_int16)
        raw_speech = (
            prob >= self.threshold
            if self._silero_model is not None
            else prob >= 0.5
        )

        speech_started = False
        speech_ended = False

        if raw_speech:
            if not self._in_speech:
                self._in_speech = True
                speech_started = True
            self._silence_count = 0
        elif self._in_speech:
            self._silence_count += 1
            if self._silence_count >= self.hangover_chunks:
                self._in_speech = False
                self._silence_count = 0
                speech_ended = True

        return VadResult(
            is_speech=self._in_speech,
            speech_started=speech_started,
            speech_ended=speech_ended,
            probability=prob,
        )
