"""Non-blocking 16 kHz mono microphone capture using sounddevice."""

from __future__ import annotations

import queue
import threading
from typing import Optional

import numpy as np


SAMPLE_RATE = 16000
BLOCK_SIZE = 512  # 32 ms at 16 kHz


class MicCapture:
    """Streams 16 kHz mono int16 audio chunks into a bounded queue."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        block_size: int = BLOCK_SIZE,
        device: Optional[int | str] = None,
        maxsize: int = 128,
    ) -> None:
        """Initialize microphone stream parameters."""
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.device = device
        self.queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=maxsize)
        self.dropped = 0
        self._stream = None
        self._lock = threading.Lock()

    def start(self) -> None:
        """Open and start the sounddevice InputStream."""
        import sounddevice as sd  # type: ignore

        def _callback(indata: np.ndarray, _frames: int, _time_info: object, _status: object) -> None:
            chunk = indata[:, 0].copy()
            try:
                self.queue.put_nowait(chunk)
            except queue.Full:
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.queue.put_nowait(chunk)
                except queue.Full:
                    pass
                self.dropped += 1

        with self._lock:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                channels=1,
                dtype="int16",
                device=self.device,
                callback=_callback,
            )
            self._stream.start()

    def read_chunk(self, timeout: float = 0.05) -> Optional[np.ndarray]:
        """Pop the next int16 PCM chunk, or return None on timeout."""
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        """Stop and close the audio stream."""
        with self._lock:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
                self._stream = None
