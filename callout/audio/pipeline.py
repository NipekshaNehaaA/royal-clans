"""Audio-to-NLU-to-Planner pipeline with VAD, Vosk partials, Whisper fallback, and PTT."""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import numpy as np

from callout.audio.capture import MicCapture
from callout.audio.stt_vosk import SttResult, VoskRecognizer
from callout.audio.stt_whisper import WhisperFallback
from callout.audio.vad import VoiceActivityDetector
from callout.core.bus import EventBus
from callout.core.planner import Planner
from callout.input.hotkeys import PushToTalk
from callout.nlp.parser import ParseResult


logger = logging.getLogger("callout.audio.pipeline")


class AudioPipeline:
    """Connects MicCapture + VAD + STT + PushToTalk to Planner and LatencyTracker."""

    def __init__(
        self,
        bus: EventBus,
        planner: Planner,
        vad: Optional[VoiceActivityDetector] = None,
        vosk: Optional[VoskRecognizer] = None,
        whisper: Optional[WhisperFallback] = None,
        ptt: Optional[PushToTalk] = None,
        whisper_fallback_threshold: float = 0.55,
        min_stt_confidence: float = 0.45,
    ) -> None:
        """Initialize the audio processing pipeline."""
        self.bus = bus
        self.planner = planner
        self.vad = vad or VoiceActivityDetector(use_silero=False)
        self.vosk = vosk or VoskRecognizer()
        self.whisper = whisper or WhisperFallback()
        self.ptt = ptt or PushToTalk(enabled=False)
        self.whisper_fallback_threshold = whisper_fallback_threshold
        self.min_stt_confidence = min_stt_confidence
        self._speech_buffer: list[np.ndarray] = []

    def process_chunk(
        self,
        chunk_int16: np.ndarray,
        now: Optional[float] = None,
    ) -> Optional[ParseResult]:
        """Process one int16 PCM audio chunk; return ParseResult on utterance end."""
        if not self.ptt.is_active():
            if self._speech_buffer:
                return self._finalize_utterance(now or time.perf_counter())
            return None

        vad_res = self.vad.process_chunk(chunk_int16)
        if vad_res.speech_started:
            self._speech_buffer = []
            self.bus.publish("audio.listening", {"active": True})

        if vad_res.is_speech or vad_res.speech_started:
            self._speech_buffer.append(chunk_int16)
            stt_res = self.vosk.accept_chunk(chunk_int16.tobytes())
            if stt_res is not None:
                if not stt_res.is_final:
                    self.bus.publish("audio.partial", {"text": stt_res.text})
                elif stt_res.text:
                    ts = now if now is not None else time.perf_counter()
                    self._speech_buffer.clear()
                    self.vad.reset()
                    return self._dispatch_final(stt_res, ts)

        if vad_res.speech_ended:
            ts = now if now is not None else time.perf_counter()
            return self._finalize_utterance(ts)
        return None

    def _finalize_utterance(self, t_speech_end: float) -> Optional[ParseResult]:
        stt_res = self.vosk.final_result()
        if (
            (not stt_res.text or stt_res.confidence < self.whisper_fallback_threshold)
            and self._speech_buffer
        ):
            audio = np.concatenate(self._speech_buffer)
            w_res = self.whisper.transcribe(audio)
            if w_res.text:
                stt_res = w_res

        self._speech_buffer.clear()
        self.vad.reset()

        if not stt_res.text or stt_res.confidence < self.min_stt_confidence:
            self.bus.publish(
                "warning",
                {
                    "source": "stt",
                    "message": f"Rejected low-confidence/noise audio (conf={stt_res.confidence:.2f})",
                },
                t=t_speech_end,
            )
            return None
        return self._dispatch_final(stt_res, t_speech_end)

    def _dispatch_final(
        self,
        stt_res: SttResult,
        t_speech_end: float,
    ) -> ParseResult:
        t_stt_final = time.perf_counter()
        self.bus.publish(
            "audio.final",
            {"text": stt_res.text, "confidence": stt_res.confidence},
            t=t_speech_end,
        )
        parsed = self.planner.submit_text(
            stt_res.text,
            stt_confidence=stt_res.confidence,
            now=t_speech_end,
        )
        if parsed.plan is not None:
            self.planner.tracker.stamp(parsed.plan.id, "speech_end", t_perf=t_speech_end)
            self.planner.tracker.stamp(parsed.plan.id, "stt_final", t_perf=t_stt_final)
        return parsed

    def submit_typed(self, text: str) -> ParseResult:
        """Submit a typed fallback command through the same Planner + latency pipeline."""
        ts = time.perf_counter()
        return self._dispatch_final(SttResult(text=text, is_final=True, confidence=1.0), ts)

    def run_loop(self, stop_event: threading.Event, mic: Optional[MicCapture] = None) -> None:
        """Stream mic chunks into process_chunk until stop_event is set."""
        capture = mic or MicCapture()
        capture.start()
        try:
            while not stop_event.is_set():
                chunk = capture.read_chunk(timeout=0.05)
                if chunk is not None:
                    self.process_chunk(chunk)
        finally:
            capture.stop()
