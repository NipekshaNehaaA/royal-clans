"""Status, latency badge, heard/plan text, queue, and scrolling match log panel."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QVBoxLayout,
    QWidget,
)

from callout.ui.state import HudState


class StatusPanel(QWidget):
    """Displays status pill, latency badge, last heard/partial, queue, and log."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        top = QHBoxLayout()
        self.status_badge = QLabel("LISTENING")
        self.status_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_badge.setStyleSheet(
            "padding: 4px 10px; border-radius: 6px; font-weight: bold; color: #0f172a; background: #38bdf8;"
        )
        self.latency_badge = QLabel("-- ms")
        self.latency_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.latency_badge.setStyleSheet(
            "padding: 4px 10px; border-radius: 6px; font-weight: bold; background: #1e293b; color: #e2e8f0;"
        )
        top.addWidget(self.status_badge, 1)
        top.addWidget(self.latency_badge, 0)
        root.addLayout(top)

        self.heard_label = QLabel("Heard: —")
        self.heard_label.setWordWrap(True)
        root.addWidget(self.heard_label)

        self.plan_label = QLabel("Plan: —")
        self.plan_label.setWordWrap(True)
        root.addWidget(self.plan_label)

        self.queue_label = QLabel("Queue (0): —")
        self.queue_label.setWordWrap(True)
        root.addWidget(self.queue_label)

        self.log_list = QListWidget()
        self.log_list.setMaximumHeight(110)
        root.addWidget(self.log_list)

    def refresh(self, state: HudState) -> None:
        """Update widgets from the latest HudState."""
        self.status_badge.setText(state.status.upper())
        self.status_badge.setStyleSheet(
            f"padding: 4px 10px; border-radius: 6px; font-weight: bold; "
            f"color: #0f172a; background: {state.status_color};"
        )
        if state.latency_ms is not None:
            self.latency_badge.setText(f"{state.latency_ms:.0f} ms")
        else:
            self.latency_badge.setText("-- ms")

        if state.partial_text:
            self.heard_label.setText(f"Hearing: {state.partial_text}...")
        else:
            self.heard_label.setText(f"Heard: {state.last_heard or '—'}")

        self.plan_label.setText(f"Plan: {state.parsed_plan or '—'}")
        q_text = ", ".join(state.queue_items) if state.queue_items else "—"
        self.queue_label.setText(f"Queue ({len(state.queue_items)}): {q_text}")

        self.log_list.clear()
        for entry in state.match_log:
            self.log_list.addItem(entry)
        self.log_list.scrollToBottom()
