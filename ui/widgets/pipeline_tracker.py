"""Pipeline progress tracker showing Transcript, Translation, TTS, Subtitles, and Rendering."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)


class _StageProgressItem(QFrame):
    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SubCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(4)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("ValueLabel")
        self.state_label = QLabel("Idle")
        self.state_label.setObjectName("MutedLabel")
        top.addWidget(self.title_label)
        top.addStretch(1)
        top.addWidget(self.state_label)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.setFixedHeight(12)
        self.bar.setTextVisible(False)

        layout.addLayout(top)
        layout.addWidget(self.bar)

    def set_progress(self, percent: int, state_text: str) -> None:
        self.bar.setValue(max(0, min(100, int(percent))))
        self.state_label.setText(state_text)


class PipelineProgressPanel(QFrame):
    """5-stage real progress strip for the active project workspace."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PanelCard")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(8)

        self.stages: dict[str, _StageProgressItem] = {}
        for key, label in (
            ("transcript", "Transcript"),
            ("translation", "Translation"),
            ("tts", "TTS Voice"),
            ("subtitles", "Subtitles"),
            ("rendering", "Rendering"),
        ):
            item = _StageProgressItem(label)
            self.stages[key] = item
            layout.addWidget(item, 1)

    def set_stage(self, key: str, percent: int, state_text: str) -> None:
        """Update a specific pipeline stage's progress bar and status text."""
        widget = self.stages.get(key)
        if widget is not None:
            widget.set_progress(percent, state_text)

    def reset_all(self) -> None:
        """Reset all 5 pipeline stages to Idle."""
        for widget in self.stages.values():
            widget.set_progress(0, "Idle")
