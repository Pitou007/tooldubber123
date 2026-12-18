"""Bottom panel: Progress bar and timestamped log console."""

from __future__ import annotations

import logging
from datetime import datetime

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class LogPanel(QFrame):
    """Bottom panel housing the progress bar, cancel button, and activity log."""

    cancel_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PanelCard")
        self.setMinimumHeight(145)
        self._build_ui()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(14, 10, 14, 12)
        root_layout.setSpacing(8)

        # Progress bar row
        progress_row = QHBoxLayout()
        progress_row.setSpacing(12)

        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("ValueLabel")
        self.status_label.setMinimumWidth(190)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%p%")

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cancel_button.setEnabled(False)
        self.cancel_button.setToolTip("Request cancellation of the currently running background task.")
        self.cancel_button.clicked.connect(self.cancel_requested.emit)

        self.clear_log_button = QPushButton("Clear Log")
        self.clear_log_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_log_button.clicked.connect(self.clear_logs)

        progress_row.addWidget(self.status_label)
        progress_row.addWidget(self.progress_bar, 1)
        progress_row.addWidget(self.cancel_button)
        progress_row.addWidget(self.clear_log_button)
        root_layout.addLayout(progress_row)

        # Read-only log console
        self.log_console = QPlainTextEdit()
        self.log_console.setObjectName("LogConsole")
        self.log_console.setReadOnly(True)
        self.log_console.setMaximumBlockCount(1000)
        self.log_console.setPlaceholderText("Application logs will appear here...")
        root_layout.addWidget(self.log_console, 1)

    def set_progress(self, percent: int, status_text: str | None = None) -> None:
        """Update the progress bar value and optional status text."""
        clamped = max(0, min(100, int(percent)))
        self.progress_bar.setValue(clamped)
        if status_text is not None:
            self.status_label.setText(status_text)

    def set_job_running(self, running: bool) -> None:
        """Enable or disable the Cancel button while a background worker runs."""
        self.cancel_button.setEnabled(running)

    def append_log(self, level: str, message: str) -> None:
        """Append a timestamped log line to the console and file logger."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        normalized_level = level.upper().strip() or "INFO"
        line = f"[{timestamp}] [{normalized_level}] {message}"
        self.log_console.appendPlainText(line)
        cursor = self.log_console.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.log_console.setTextCursor(cursor)

        file_logger = logging.getLogger("hakz_tool.ui")
        if normalized_level == "ERROR":
            file_logger.error(message)
        elif normalized_level == "WARN":
            file_logger.warning(message)
        else:
            file_logger.info(message)

    def clear_logs(self) -> None:
        """Clear all log entries."""
        self.log_console.clear()
