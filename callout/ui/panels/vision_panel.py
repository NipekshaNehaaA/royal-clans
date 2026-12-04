"""Detected hand slots (with confidence), next card, and elixir bar panel."""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)

from callout.ui.state import HudState


class VisionPanel(QWidget):
    """Displays 4 detected hand slots, next card, and fused elixir."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 4)
        root.setSpacing(6)

        slots_row = QHBoxLayout()
        self.slot_labels: list[QLabel] = []
        for idx in range(4):
            lbl = QLabel(f"S{idx + 1}: —")
            lbl.setStyleSheet(
                "padding: 4px; border: 1px solid #334155; border-radius: 4px; background: #0f172a;"
            )
            slots_row.addWidget(lbl, 1)
            self.slot_labels.append(lbl)
        root.addLayout(slots_row)

        bottom = QHBoxLayout()
        self.next_label = QLabel("Next: —")
        self.elixir_bar = QProgressBar()
        self.elixir_bar.setRange(0, 100)
        self.elixir_bar.setFormat("Elixir: 0.0 / 10")
        bottom.addWidget(self.next_label, 0)
        bottom.addWidget(self.elixir_bar, 1)
        root.addLayout(bottom)

    def refresh(self, state: HudState) -> None:
        """Update hand slots, next card, and elixir bar from HudState."""
        for idx, lbl in enumerate(self.slot_labels):
            card = state.hand[idx] if idx < len(state.hand) else None
            conf = state.slot_confidences[idx] if idx < len(state.slot_confidences) else 0.0
            fb = state.slot_fallbacks[idx] if idx < len(state.slot_fallbacks) else False
            tag = " [FB]" if fb else ""
            name = card or "empty"
            lbl.setText(f"{name}\n{conf:.2f}{tag}")

        self.next_label.setText(f"Next: {state.next_card or '—'}")
        pct = int(max(0, min(100, round(state.elixir * 10.0))))
        self.elixir_bar.setValue(pct)
        self.elixir_bar.setFormat(f"Elixir: {state.elixir:.1f} / 10")
