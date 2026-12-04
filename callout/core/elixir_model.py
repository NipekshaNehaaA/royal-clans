"""Elixir regen clock fused with vision-based elixir bar readings."""

from __future__ import annotations

import time
from typing import Optional


ELIXIR_RATES: dict[int, float] = {
    1: 1.0 / 2.8,
    2: 1.0 / 1.4,
    3: 1.0 / 0.93,
}

MAX_ELIXIR = 10.0


class ElixirModel:
    """Tracks elixir using a regen clock fused with noisy vision estimates."""

    def __init__(
        self,
        initial_elixir: float = 5.0,
        fusion_k: float = 0.35,
        multiplier: int = 1,
        now: Optional[float] = None,
    ) -> None:
        """Initialize the elixir model."""
        self.elixir = max(0.0, min(MAX_ELIXIR, float(initial_elixir)))
        self.fusion_k = max(0.0, min(1.0, float(fusion_k)))
        self.multiplier = multiplier if multiplier in ELIXIR_RATES else 1
        self._last_t = now if now is not None else time.perf_counter()

    def set_multiplier(self, multiplier: int) -> None:
        """Set elixir regeneration multiplier (1, 2, or 3)."""
        if multiplier not in ELIXIR_RATES:
            raise ValueError(f"Unsupported elixir multiplier: {multiplier}")
        self.multiplier = multiplier

    def spend(self, amount: float) -> float:
        """Subtract spent elixir and return updated estimate."""
        self.elixir = max(0.0, min(MAX_ELIXIR, self.elixir - float(amount)))
        return self.elixir

    def update(
        self,
        vision_elixir: Optional[float] = None,
        vision_confidence: float = 0.0,
        now: Optional[float] = None,
    ) -> float:
        """Advance regen clock and fuse with vision reading: clock + k*(vision - clock)."""
        ts = now if now is not None else time.perf_counter()
        dt = max(0.0, ts - self._last_t)
        self._last_t = ts

        rate = ELIXIR_RATES[self.multiplier]
        clock = min(MAX_ELIXIR, self.elixir + dt * rate)

        if vision_elixir is not None and vision_confidence > 0.0:
            k = self.fusion_k * max(0.0, min(1.0, float(vision_confidence)))
            clamped_vis = max(0.0, min(MAX_ELIXIR, float(vision_elixir)))
            clock = clock + k * (clamped_vis - clock)

        self.elixir = max(0.0, min(MAX_ELIXIR, clock))
        return self.elixir
