"""Settings loader and typed configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Optional


DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
DEFAULT_SETTINGS_PATH = DEFAULT_CONFIG_DIR / "settings.json"

DEFAULT_DECK: list[str] = [
    "Hog Rider",
    "Valkyrie",
    "Fireball",
    "The Log",
    "Skeleton Army",
    "Musketeer",
    "Ice Spirit",
    "Cannon",
]


@dataclass(slots=True)
class Settings:
    """Runtime configuration for CallOut."""

    deck: list[str] = field(default_factory=lambda: list(DEFAULT_DECK))
    executor_backend: str = "pc_emulator"
    veto_window_ms: int = 700
    queue_expiry_s: float = 8.0
    vision_hz: int = 30
    elixir_fusion_k: float = 0.35
    template_threshold: float = 0.55
    hud_outside_emulator: bool = True
    single_word_min_stt_confidence: float = 0.85
    bringup_capture_frames: int = 100
    bringup_min_fps: float = 20.0
    bringup_vision_debug_s: float = 30.0
    mic_device: Optional[int] = None
    bringup_grammar_reps: int = 10
    bringup_grammar_min_hit_rate: float = 0.90
    bringup_noise_s: float = 30.0
    bringup_latency_count: int = 30
    bringup_latency_pass_ms: float = 450.0
    bringup_latency_warn_ms: float = 600.0
    bringup_endurance_s: float = 300.0
    bringup_endurance_interval_s: float = 10.0
    db_path: str = "callout_data.db"
    log_level: str = "INFO"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Settings:
        """Create Settings from a dictionary, applying defaults for missing keys."""
        return cls(
            deck=list(data.get("deck", DEFAULT_DECK)),
            executor_backend=str(data.get("executor_backend", "pc_emulator")),
            veto_window_ms=int(data.get("veto_window_ms", 700)),
            queue_expiry_s=float(data.get("queue_expiry_s", 8.0)),
            vision_hz=int(data.get("vision_hz", 30)),
            elixir_fusion_k=float(data.get("elixir_fusion_k", 0.35)),
            template_threshold=float(data.get("template_threshold", 0.55)),
            hud_outside_emulator=bool(data.get("hud_outside_emulator", True)),
            single_word_min_stt_confidence=float(data.get("single_word_min_stt_confidence", 0.85)),
            bringup_capture_frames=int(data.get("bringup_capture_frames", 100)),
            bringup_min_fps=float(data.get("bringup_min_fps", 20.0)),
            bringup_vision_debug_s=float(data.get("bringup_vision_debug_s", 30.0)),
            mic_device=int(data["mic_device"]) if data.get("mic_device") is not None else None,
            bringup_grammar_reps=int(data.get("bringup_grammar_reps", 10)),
            bringup_grammar_min_hit_rate=float(data.get("bringup_grammar_min_hit_rate", 0.90)),
            bringup_noise_s=float(data.get("bringup_noise_s", 30.0)),
            bringup_latency_count=int(data.get("bringup_latency_count", 30)),
            bringup_latency_pass_ms=float(data.get("bringup_latency_pass_ms", 450.0)),
            bringup_latency_warn_ms=float(data.get("bringup_latency_warn_ms", 600.0)),
            bringup_endurance_s=float(data.get("bringup_endurance_s", 300.0)),
            bringup_endurance_interval_s=float(data.get("bringup_endurance_interval_s", 10.0)),
            db_path=str(data.get("db_path", "callout_data.db")),
            log_level=str(data.get("log_level", "INFO")),
        )


def load_settings(path: Optional[Path] = None) -> Settings:
    """Load settings from JSON, falling back to defaults if the file is absent."""
    target = Path(path) if path is not None else DEFAULT_SETTINGS_PATH
    if not target.exists():
        return Settings()
    with target.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Settings file must contain a JSON object: {target}")
    return Settings.from_dict(raw)
