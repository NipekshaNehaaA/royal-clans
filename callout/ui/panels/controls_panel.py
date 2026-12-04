"""Controls panel: pause, grid overlay, click-through, theme, typed box, and alias editor."""

from __future__ import annotations

from typing import Callable

from PyQt6.QtWidgets import (
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from callout.nlp.aliases import AliasRegistry


class AliasEditorDialog(QDialog):
    """Modal dialog to add a new card alias and save aliases.json."""

    def __init__(self, registry: AliasRegistry, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Alias Editor")
        self.registry = registry

        layout = QFormLayout(self)
        self.alias_input = QLineEdit()
        self.card_input = QLineEdit()
        self.alias_input.setPlaceholderText("e.g. skarmy")
        self.card_input.setPlaceholderText("e.g. Skeleton Army")
        layout.addRow("Alias:", self.alias_input)
        layout.addRow("Card Name:", self.card_input)

        btn = QPushButton("Save Alias")
        btn.clicked.connect(self._save)
        layout.addRow(btn)

    def _save(self) -> None:
        alias = self.alias_input.text().strip()
        card = self.card_input.text().strip()
        if alias and card:
            self.registry.add_card_alias(alias, card, persist=True)
            self.accept()


class ControlsPanel(QWidget):
    """Interactive controls bar and typed-command fallback input."""

    def __init__(
        self,
        on_toggle_pause: Callable[[], None],
        on_toggle_grid: Callable[[], None],
        on_toggle_click_through: Callable[[], None],
        on_toggle_large_text: Callable[[], None],
        on_open_aliases: Callable[[], None],
        on_submit_typed: Callable[[str], None],
        on_ptt_press: Callable[[], None] | None = None,
        on_ptt_release: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 6)
        root.setSpacing(6)

        btn_row = QHBoxLayout()
        self.pause_btn = QPushButton("Pause")
        self.pause_btn.clicked.connect(on_toggle_pause)
        self.grid_btn = QPushButton("Grid")
        self.grid_btn.clicked.connect(on_toggle_grid)
        self.ct_btn = QPushButton("Click-Through")
        self.ct_btn.clicked.connect(on_toggle_click_through)
        self.font_btn = QPushButton("Large Text")
        self.font_btn.clicked.connect(on_toggle_large_text)
        self.alias_btn = QPushButton("Aliases")
        self.alias_btn.clicked.connect(on_open_aliases)

        for b in (self.pause_btn, self.grid_btn, self.ct_btn, self.font_btn, self.alias_btn):
            btn_row.addWidget(b)
        root.addLayout(btn_row)

        cmd_row = QHBoxLayout()
        self.cmd_input = QLineEdit()
        self.cmd_input.setPlaceholderText("Type command (e.g. valkyrie center)...")
        self.cmd_input.returnPressed.connect(lambda: self._emit_typed(on_submit_typed))
        send_btn = QPushButton("Send")
        send_btn.clicked.connect(lambda: self._emit_typed(on_submit_typed))
        self.ptt_btn = QPushButton("PTT (Hold)")
        if on_ptt_press is not None:
            self.ptt_btn.pressed.connect(on_ptt_press)
        if on_ptt_release is not None:
            self.ptt_btn.released.connect(on_ptt_release)
        cmd_row.addWidget(self.cmd_input, 1)
        cmd_row.addWidget(send_btn)
        cmd_row.addWidget(self.ptt_btn)
        root.addLayout(cmd_row)

    def _emit_typed(self, cb: Callable[[str], None]) -> None:
        text = self.cmd_input.text().strip()
        if text:
            self.cmd_input.clear()
            cb(text)
