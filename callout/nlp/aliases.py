"""Card and zone alias table with runtime alias registration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional


DEFAULT_ALIASES_PATH = Path(__file__).resolve().parent.parent / "config" / "aliases.json"


class AliasRegistry:
    """Loads, resolves, and updates card and zone aliases."""

    def __init__(
        self,
        cards: Optional[dict[str, str]] = None,
        zones: Optional[dict[str, str]] = None,
        path: Optional[Path] = None,
    ) -> None:
        """Initialize the registry with card and zone alias mappings."""
        self.path = Path(path) if path is not None else DEFAULT_ALIASES_PATH
        self.cards: dict[str, str] = {k.lower(): v for k, v in (cards or {}).items()}
        self.zones: dict[str, str] = {k.lower(): v for k, v in (zones or {}).items()}

    @classmethod
    def load(cls, path: Optional[Path] = None) -> AliasRegistry:
        """Load aliases from JSON, or return an empty registry if missing."""
        target = Path(path) if path is not None else DEFAULT_ALIASES_PATH
        if not target.exists():
            return cls(path=target)
        with target.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        return cls(
            cards=raw.get("cards", {}),
            zones=raw.get("zones", {}),
            path=target,
        )

    def save(self, path: Optional[Path] = None) -> Path:
        """Persist current aliases to JSON."""
        target = Path(path) if path is not None else self.path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            json.dump({"cards": self.cards, "zones": self.zones}, fh, indent=2)
        return target

    def add_card_alias(self, alias: str, card_name: str, persist: bool = False) -> None:
        """Register a new alias for a canonical card name."""
        key = alias.strip().lower()
        if not key:
            raise ValueError("Alias cannot be empty")
        self.cards[key] = card_name.strip()
        if persist:
            self.save()

    def resolve_card(self, phrase: str) -> Optional[str]:
        """Return canonical card name for an exact alias, or None."""
        return self.cards.get(phrase.strip().lower())

    def resolve_zone(self, phrase: str) -> Optional[str]:
        """Return canonical zone name for an exact alias, or None."""
        return self.zones.get(phrase.strip().lower())
