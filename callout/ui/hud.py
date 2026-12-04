"""Main PyQt6 frameless, always-on-top, click-through HUD window."""

from __future__ import annotations

import sys
from typing import Callable, Optional

from PyQt6.QtCore import QPoint, Qt, QTimer
from PyQt6.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget

from callout.arena.calibrate import CalibrationData
from callout.core.bus import EventBus
from callout.nlp.aliases import AliasRegistry
from callout.ui.panels.controls_panel import AliasEditorDialog, ControlsPanel
from callout.ui.panels.grid_overlay import ZoneGridOverlay
from callout.ui.panels.status_panel import StatusPanel
from callout.ui.panels.vision_panel import VisionPanel
from callout.ui.state import (
    HudEventAdapter,
    compute_hud_position,
    hud_overlaps_capture_regions,
)


def _build_stylesheet(large_text: bool) -> str:
    font_px = 15 if large_text else 11
    return (
        f"QWidget {{ background-color: rgba(15, 23, 42, 225); color: #f8fafc; "
        f"font-family: 'Segoe UI', sans-serif; font-size: {font_px}px; }}"
        "QPushButton { background-color: #1e293b; border: 1px solid #475569; "
        "border-radius: 4px; padding: 4px 8px; }"
        "QPushButton:hover { background-color: #334155; }"
        "QLineEdit, QListWidget { background-color: #020617; border: 1px solid #334155; "
        "border-radius: 4px; padding: 3px; }"
        "QProgressBar { border: 1px solid #334155; border-radius: 4px; text-align: center; }"
        "QProgressBar::chunk { background-color: #ec4899; }"
    )


class CallOutHud(QMainWindow):
    """Frameless, always-on-top HUD overlay for CallOut."""

    def __init__(
        self,
        bus: EventBus,
        calibration: CalibrationData,
        aliases: AliasRegistry,
        on_submit_typed: Callable[[str], None],
        on_toggle_pause: Callable[[], None],
        on_ptt_press: Optional[Callable[[], None]] = None,
        on_ptt_release: Optional[Callable[[], None]] = None,
        outside_emulator: bool = True,
        click_through: bool = False,
    ) -> None:
        super().__init__()
        self.bus = bus
        self.adapter = HudEventAdapter(bus)
        self.calibration = calibration
        self.aliases = aliases
        self._click_through = click_through
        self._large_text = False
        self._drag_pos: Optional[QPoint] = None

        self.setWindowTitle("CallOut HUD")
        self._apply_window_flags()

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        self.status_panel = StatusPanel()
        self.vision_panel = VisionPanel()
        self.controls_panel = ControlsPanel(
            on_toggle_pause=on_toggle_pause,
            on_toggle_grid=self._toggle_grid,
            on_toggle_click_through=self._toggle_click_through,
            on_toggle_large_text=self._toggle_large_text,
            on_open_aliases=self._open_aliases,
            on_submit_typed=on_submit_typed,
            on_ptt_press=on_ptt_press,
            on_ptt_release=on_ptt_release,
        )

        layout.addWidget(self.status_panel)
        layout.addWidget(self.vision_panel)
        layout.addWidget(self.controls_panel)
        self.setCentralWidget(central)
        self._apply_window_flags()
        self.setStyleSheet(_build_stylesheet(self._large_text))
        hud_w, hud_h = 440, 410
        self.resize(hud_w, hud_h)

        scr_w, scr_h = int(calibration.screen_size[0]), int(calibration.screen_size[1])
        hx, hy = compute_hud_position(
            calibration,
            hud_size=(hud_w, hud_h),
            screen_size=(scr_w, scr_h),
            outside_emulator=outside_emulator,
        )
        self.move(hx, hy)
        if hud_overlaps_capture_regions((hx, hy, hud_w, hud_h), calibration):
            self.bus.publish(
                "warning",
                {
                    "source": "hud",
                    "message": (
                        "No free space outside emulator; keeping buttons clickable. "
                        "Use hotkeys (pause, cancel, undo) as fallback."
                    ),
                },
            )

        self.grid_overlay = ZoneGridOverlay(calibration)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)

    def _apply_window_flags(self) -> None:
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setWindowFlags(flags)
        # Apply click-through only to passive status/vision panels so controls stay clickable.
        if hasattr(self, "status_panel"):
            self.status_panel.setAttribute(
                Qt.WidgetAttribute.WA_TransparentForMouseEvents,
                self._click_through,
            )
        if hasattr(self, "vision_panel"):
            self.vision_panel.setAttribute(
                Qt.WidgetAttribute.WA_TransparentForMouseEvents,
                self._click_through,
            )

    def _tick(self) -> None:
        if self.adapter.drain():
            self.status_panel.refresh(self.adapter.state)
            self.vision_panel.refresh(self.adapter.state)
            self.controls_panel.pause_btn.setText(
                "Resume" if self.adapter.state.paused else "Pause"
            )

    def _toggle_grid(self) -> None:
        if self.grid_overlay.isVisible():
            self.grid_overlay.hide()
        else:
            self.grid_overlay.show()

    def _toggle_click_through(self) -> None:
        self._click_through = not self._click_through
        self._apply_window_flags()
        self.show()

    def _toggle_large_text(self) -> None:
        self._large_text = not self._large_text
        self.setStyleSheet(_build_stylesheet(self._large_text))

    def _open_aliases(self) -> None:
        dlg = AliasEditorDialog(self.aliases, parent=self)
        dlg.exec()

    def mousePressEvent(self, event: object) -> None:  # type: ignore[override]
        if hasattr(event, "button") and event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event: object) -> None:  # type: ignore[override]
        if self._drag_pos is not None:
            self.move(event.globalPosition().toPoint() - self._drag_pos)

    def mouseReleaseEvent(self, _event: object) -> None:  # type: ignore[override]
        self._drag_pos = None

    def closeEvent(self, event: object) -> None:  # type: ignore[override]
        self._timer.stop()
        self.grid_overlay.close()
        self.adapter.close()
        super().closeEvent(event)


def run_hud(
    bus: EventBus,
    calibration: CalibrationData,
    aliases: AliasRegistry,
    on_submit_typed: Callable[[str], None],
    on_toggle_pause: Callable[[], None],
    on_ptt_press: Optional[Callable[[], None]] = None,
    on_ptt_release: Optional[Callable[[], None]] = None,
    outside_emulator: bool = True,
) -> int:
    """Launch the Qt event loop and show CallOutHud."""
    app = QApplication.instance() or QApplication(sys.argv)
    hud = CallOutHud(
        bus=bus,
        calibration=calibration,
        aliases=aliases,
        on_submit_typed=on_submit_typed,
        on_toggle_pause=on_toggle_pause,
        on_ptt_press=on_ptt_press,
        on_ptt_release=on_ptt_release,
        outside_emulator=outside_emulator,
    )
    hud.show()
    return int(app.exec())
