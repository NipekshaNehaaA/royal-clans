"""Arena zone definitions, legality clamping, and homography mapping."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


DEFAULT_ZONES_PATH = Path(__file__).resolve().parent.parent / "config" / "zones.json"

GRID_WIDTH = 18.0
GRID_HEIGHT = 32.0

DEFAULT_ZONES: dict[str, tuple[float, float]] = {
    "left_bridge": (3.5, 16.5),
    "right_bridge": (14.5, 16.5),
    "center": (9.0, 20.5),
    "behind_king": (9.0, 30.0),
    "left_princess": (3.5, 24.5),
    "right_princess": (14.5, 24.5),
    "back_left": (2.5, 29.5),
    "back_right": (15.5, 29.5),
}


@dataclass(slots=True)
class ZoneConfig:
    """Loaded arena grid dimensions and named zone tile coordinates."""

    grid_width: float
    grid_height: float
    zones: dict[str, tuple[float, float]]


def load_zones(path: Optional[Path] = None) -> ZoneConfig:
    """Load zone definitions from JSON, falling back to built-in defaults."""
    target = Path(path) if path is not None else DEFAULT_ZONES_PATH
    if not target.exists():
        return ZoneConfig(
            grid_width=GRID_WIDTH,
            grid_height=GRID_HEIGHT,
            zones=dict(DEFAULT_ZONES),
        )
    with target.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    zones = {
        k: (float(v[0]), float(v[1]))
        for k, v in raw.get("zones", DEFAULT_ZONES).items()
    }
    return ZoneConfig(
        grid_width=float(raw.get("grid_width", GRID_WIDTH)),
        grid_height=float(raw.get("grid_height", GRID_HEIGHT)),
        zones=zones,
    )


def compute_homography(
    arena_corners: list[list[float]] | list[tuple[float, float]],
    grid_width: float = GRID_WIDTH,
    grid_height: float = GRID_HEIGHT,
) -> np.ndarray:
    """Compute a 3x3 homography from 18x32 tile space to screen pixel space.

    arena_corners must be 4 points in order:
    [top_left, top_right, bottom_right, bottom_left].
    """
    if len(arena_corners) != 4:
        raise ValueError(f"Expected 4 arena corners, got {len(arena_corners)}")
    src = np.array(
        [
            [0.0, 0.0],
            [grid_width, 0.0],
            [grid_width, grid_height],
            [0.0, grid_height],
        ],
        dtype=np.float32,
    )
    dst = np.array(arena_corners, dtype=np.float32)
    matrix, _ = cv2.findHomography(src, dst)
    if matrix is None:
        raise ValueError("Failed to compute homography from arena corners")
    return matrix


def clamp_tile(
    tx: float,
    ty: float,
    is_spell: bool = False,
    grid_width: float = GRID_WIDTH,
    grid_height: float = GRID_HEIGHT,
) -> tuple[float, float]:
    """Clamp tile coordinates to legal arena bounds.

    Troops are restricted to the player's half (y >= grid_height / 2 + 0.5).
    Spells may target any tile within the arena.
    """
    cx = max(0.5, min(grid_width - 0.5, tx))
    min_y = 0.5 if is_spell else (grid_height / 2.0 + 0.5)
    cy = max(min_y, min(grid_height - 0.5, ty))
    return (cx, cy)


class ZoneMapper:
    """Maps named arena zones and tile offsets to screen pixel coordinates."""

    def __init__(
        self,
        arena_corners: list[list[float]] | list[tuple[float, float]],
        zone_config: Optional[ZoneConfig] = None,
    ) -> None:
        """Initialize the mapper with calibrated arena corners and zone config."""
        self.config = zone_config or load_zones()
        self.homography = compute_homography(
            arena_corners,
            grid_width=self.config.grid_width,
            grid_height=self.config.grid_height,
        )

    def zone_to_tile(
        self,
        zone: str,
        offset: tuple[float, float] = (0.0, 0.0),
        is_spell: bool = False,
    ) -> tuple[float, float]:
        """Resolve a zone name and tile offset into clamped tile coordinates."""
        key = zone.strip().lower()
        if key not in self.config.zones:
            raise KeyError(f"Unknown zone: {zone!r}")
        base_x, base_y = self.config.zones[key]
        return clamp_tile(
            base_x + offset[0],
            base_y + offset[1],
            is_spell=is_spell,
            grid_width=self.config.grid_width,
            grid_height=self.config.grid_height,
        )

    def tile_to_pixel(self, tx: float, ty: float) -> tuple[int, int]:
        """Project normalized tile coordinates to integer screen pixels."""
        pt = np.array([[[tx, ty]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self.homography)
        px = int(round(float(mapped[0, 0, 0])))
        py = int(round(float(mapped[0, 0, 1])))
        return (px, py)

    def zone_to_pixel(
        self,
        zone: str,
        offset: tuple[float, float] = (0.0, 0.0),
        is_spell: bool = False,
    ) -> tuple[int, int]:
        """Map a named zone + offset directly to clamped screen pixels."""
        tx, ty = self.zone_to_tile(zone, offset=offset, is_spell=is_spell)
        return self.tile_to_pixel(tx, ty)
