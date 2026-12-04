"""Stage-by-stage latency tracking using perf_counter."""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time
from typing import Optional, Sequence

from callout.core.bus import EventBus


STAGES: tuple[str, ...] = (
    "speech_end",
    "stt_final",
    "parsed",
    "checked",
    "tapped",
)


@dataclass(slots=True)
class LatencySummary:
    """Computed latency breakdown for a single plan."""

    plan_id: str
    total_ms: Optional[float]
    stages_ms: dict[str, float]


class LatencyTracker:
    """Thread-safe perf_counter stamper for command pipeline stages."""

    def __init__(self, bus: Optional[EventBus] = None) -> None:
        """Initialize the tracker with an optional EventBus for metric events."""
        self._bus = bus
        self._lock = threading.Lock()
        self._stamps: dict[str, dict[str, float]] = {}

    def stamp(
        self,
        plan_id: str,
        stage: str,
        t_perf: Optional[float] = None,
    ) -> float:
        """Record a perf_counter timestamp for a plan stage and emit an event."""
        ts = t_perf if t_perf is not None else time.perf_counter()
        delta_ms: Optional[float] = None

        with self._lock:
            plan_stamps = self._stamps.setdefault(plan_id, {})
            prev_ts = self._previous_timestamp(plan_stamps, stage)
            plan_stamps[stage] = ts
            if prev_ts is not None:
                delta_ms = (ts - prev_ts) * 1000.0

        if self._bus is not None:
            self._bus.publish(
                "metric.stage",
                {
                    "plan_id": plan_id,
                    "stage": stage,
                    "t_perf": ts,
                    "delta_ms": delta_ms,
                },
                t=ts,
            )
        return ts

    def summarize(self, plan_id: str) -> LatencySummary:
        """Compute stage-to-stage deltas (ms) and total end-to-end latency (ms)."""
        with self._lock:
            plan_stamps = dict(self._stamps.get(plan_id, {}))

        stages_ms: dict[str, float] = {}
        ordered = [s for s in STAGES if s in plan_stamps]
        for idx in range(1, len(ordered)):
            prev_stage = ordered[idx - 1]
            curr_stage = ordered[idx]
            stages_ms[f"{prev_stage}->{curr_stage}"] = (
                plan_stamps[curr_stage] - plan_stamps[prev_stage]
            ) * 1000.0

        total_ms: Optional[float] = None
        if "speech_end" in plan_stamps and "tapped" in plan_stamps:
            total_ms = (plan_stamps["tapped"] - plan_stamps["speech_end"]) * 1000.0
        elif len(ordered) >= 2:
            total_ms = (plan_stamps[ordered[-1]] - plan_stamps[ordered[0]]) * 1000.0

        return LatencySummary(plan_id=plan_id, total_ms=total_ms, stages_ms=stages_ms)

    def clear(self, plan_id: str) -> None:
        """Remove stored timestamps for a completed or expired plan."""
        with self._lock:
            self._stamps.pop(plan_id, None)

    @staticmethod
    def _previous_timestamp(
        plan_stamps: dict[str, float],
        stage: str,
    ) -> Optional[float]:
        """Find the most recent preceding stage timestamp for delta calculation."""
        if stage in STAGES:
            idx = STAGES.index(stage)
            for prev in reversed(STAGES[:idx]):
                if prev in plan_stamps:
                    return plan_stamps[prev]
        if plan_stamps:
            return max(plan_stamps.values())
        return None


def percentile(values: Sequence[float], p: float) -> Optional[float]:
    """Compute the p-th percentile (0-100) using linear interpolation."""
    if not values:
        return None
    if not 0.0 <= p <= 100.0:
        raise ValueError(f"Percentile must be between 0 and 100, got {p}")
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (p / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = rank - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))
