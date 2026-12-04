"""Toggleable transparent, always-on-top, click-through zone-grid overlay."""

from __future__ import annotations

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygon
from PyQt6.QtWidgets import QWidget

from callout.arena.calibrate import CalibrationData
from callout.arena.zones import DEFAULT_ZONES, ZoneMapper


class ZoneGridOverlay(QWidget):
    """Draws the calibrated arena quad and named zone targets over the screen."""

    def __init__(self, calibration: CalibrationData) -> None:
        super().__init__()
        self.calibration = calibration
        self.mapper = ZoneMapper(calibration.arena_corners)

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        w, h = int(calibration.screen_size[0]), int(calibration.screen_size[1])
        self.setGeometry(0, 0, w, h)

    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        pen = QPen(QColor(56, 189, 248, 200), 2)
        painter.setPen(pen)
        poly = QPolygon([QPoint(int(p[0]), int(p[1])) for p in self.calibration.arena_corners])
        painter.drawPolygon(poly)

        zone_pen = QPen(QColor(74, 222, 128, 230), 2)
        painter.setPen(zone_pen)
        for zone_name in DEFAULT_ZONES:
            px, py = self.mapper.zone_to_pixel(zone_name, is_spell=True)
            painter.drawEllipse(QPoint(px, py), 6, 6)
            painter.drawText(px + 8, py + 4, zone_name)
