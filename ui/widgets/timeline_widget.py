"""Interactive visual video/subtitle timeline widget with trim range & playhead scrub."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget

from core.models import Segment
from utils.time_utils import format_timestamp


class TimelineWidget(QWidget):
    """Paints ruler ticks, trim range shading, subtitle/dub cues, and an interactive playhead."""

    seek_requested = Signal(float)  # seconds

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(76)
        self.setMaximumHeight(92)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._duration: float = 0.0
        self._position: float = 0.0
        self._trim_start: float | None = None
        self._trim_end: float | None = None
        self._segments: list[Segment] = []
        self._dragging = False

    def set_duration(self, duration_seconds: float) -> None:
        self._duration = max(0.0, float(duration_seconds))
        self.update()

    def set_position(self, position_seconds: float) -> None:
        self._position = max(0.0, float(position_seconds))
        self.update()

    def set_trim_range(self, start_sec: float | None, end_sec: float | None) -> None:
        self._trim_start = start_sec
        self._trim_end = end_sec
        self.update()

    def set_segments(self, segments: list[Segment]) -> None:
        self._segments = list(segments)
        self.update()

    def _x_for_time(self, sec: float) -> int:
        if self._duration <= 0:
            return 8
        ratio = max(0.0, min(1.0, sec / self._duration))
        usable = max(1, self.width() - 16)
        return int(8 + ratio * usable)

    def _time_for_x(self, x: float) -> float:
        if self._duration <= 0:
            return 0.0
        usable = max(1, self.width() - 16)
        ratio = max(0.0, min(1.0, (x - 8.0) / float(usable)))
        return round(ratio * self._duration, 3)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._duration > 0:
            self._dragging = True
            t = self._time_for_x(event.position().x())
            self._position = t
            self.update()
            self.seek_requested.emit(t)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging and self._duration > 0:
            t = self._time_for_x(event.position().x())
            self._position = t
            self.update()
            self.seek_requested.emit(t)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._dragging = False
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        painter.fillRect(0, 0, w, h, QColor("#090F1D"))
        painter.setPen(QPen(QColor("#1E293B"), 1))
        painter.drawRoundedRect(0, 0, w - 1, h - 1, 6, 6)

        if self._duration <= 0.0:
            painter.setPen(QColor("#64748B"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Timeline empty — import a video or add subtitle segments",
            )
            return

        # Ruler ticks
        painter.setPen(QColor("#475569"))
        tick_count = 6
        for i in range(tick_count + 1):
            t = (self._duration * i) / tick_count
            x = self._x_for_time(t)
            painter.drawLine(x, 4, x, 14)
            painter.drawText(x + 3, 14, format_timestamp(t, include_millis=False))

        track_top = 24
        track_h = 20

        # Active trim window shading
        ts = max(0.0, self._trim_start or 0.0)
        te = min(self._duration, self._trim_end) if self._trim_end is not None else self._duration
        x1 = self._x_for_time(ts)
        x2 = self._x_for_time(max(ts, te))
        painter.fillRect(x1, track_top, max(2, x2 - x1), track_h + 18, QColor(34, 211, 238, 28))

        # Dialogue / Khmer narration cue blocks
        for seg in self._segments:
            sx = self._x_for_time(seg.start_seconds)
            ex = self._x_for_time(seg.end_seconds)
            bw = max(3, ex - sx)
            color = QColor("#38BDF8") if seg.audio_path else QColor("#6366F1")
            painter.fillRect(sx, track_top + 2, bw, track_h - 4, color)

        # Trim boundary lines
        if self._trim_start is not None and self._trim_start > 0:
            tx1 = self._x_for_time(self._trim_start)
            painter.setPen(QPen(QColor("#F59E0B"), 2))
            painter.drawLine(tx1, track_top, tx1, h - 6)
        if self._trim_end is not None and self._trim_end < self._duration:
            tx2 = self._x_for_time(self._trim_end)
            painter.setPen(QPen(QColor("#F59E0B"), 2))
            painter.drawLine(tx2, track_top, tx2, h - 6)

        # Playhead cursor
        px = self._x_for_time(self._position)
        painter.setPen(QPen(QColor("#22D3EE"), 2))
        painter.drawLine(px, 16, px, h - 4)
        painter.setBrush(QColor("#22D3EE"))
        painter.drawEllipse(px - 4, 14, 8, 8)
