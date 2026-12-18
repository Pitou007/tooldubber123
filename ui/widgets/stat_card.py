"""Reusable KPI stat cards and empty/loading/error state banners."""

from __future__ import annotations

from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget


class StatCard(QFrame):
    """Rounded dark card displaying a metric title, value, and subtitle."""

    def __init__(
        self,
        title: str,
        value: str = "--",
        subtitle: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("SubCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)

        self.title_label = QLabel(title)
        self.title_label.setObjectName("SectionTitle")

        self.value_label = QLabel(value)
        self.value_label.setObjectName("StatValue")
        self.value_label.setWordWrap(True)

        self.subtitle_label = QLabel(subtitle)
        self.subtitle_label.setObjectName("MutedLabel")
        self.subtitle_label.setWordWrap(True)

        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)
        layout.addWidget(self.subtitle_label)

    def set_data(self, value: str, subtitle: str = "") -> None:
        """Update the card's primary value and secondary subtitle."""
        self.value_label.setText(value)
        self.subtitle_label.setText(subtitle)


class ErrorBanner(QFrame):
    """Dismissible error banner surfaced in pages when a background task fails."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ErrorBanner")
        self.setVisible(False)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(10)

        self.message_label = QLabel("")
        self.message_label.setObjectName("ErrorBannerText")
        self.message_label.setWordWrap(True)

        dismiss_btn = QPushButton("Dismiss")
        dismiss_btn.setObjectName("InlineButton")
        dismiss_btn.clicked.connect(self.clear)

        layout.addWidget(self.message_label, 1)
        layout.addWidget(dismiss_btn)

    def show_error(self, message: str) -> None:
        """Display an error message banner."""
        self.message_label.setText(message)
        self.setVisible(True)

    def clear(self) -> None:
        """Hide the error banner."""
        self.message_label.setText("")
        self.setVisible(False)
