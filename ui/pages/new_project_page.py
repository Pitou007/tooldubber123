"""New Project creation page supporting video, document, or authorized web story."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class NewProjectPage(QWidget):
    """Dedicated page to create a named project and attach an initial source."""

    create_project_requested = Signal(str, str, str, str)  # (name, source_type, source_path, source_lang)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(14)

        title = QLabel("Create New Project")
        title.setObjectName("PageTitle")
        subtitle = QLabel(
            "Initialize a persistent SQLite workspace for a Chinese drama video, document, or story."
        )
        subtitle.setObjectName("MutedLabel")
        root.addWidget(title)
        root.addWidget(subtitle)

        card = QFrame()
        card.setObjectName("PanelCard")
        form = QFormLayout(card)
        form.setContentsMargins(18, 18, 18, 18)
        form.setSpacing(12)

        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("e.g., Eternal Love Episode 01")

        self.source_type_combo = QComboBox()
        self.source_type_combo.addItems(["video", "document", "srt", "empty"])

        self.source_lang_combo = QComboBox()
        self.source_lang_combo.addItems(
            ["Chinese", "Auto Detect", "English", "Japanese", "Korean", "Thai", "Vietnamese"]
        )

        file_row = QHBoxLayout()
        self.source_path_input = QLineEdit()
        self.source_path_input.setPlaceholderText("Optional source video, document, or .srt path...")
        self.browse_btn = QPushButton("Browse...")
        self.browse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.browse_btn.clicked.connect(self._browse_source)
        file_row.addWidget(self.source_path_input, 1)
        file_row.addWidget(self.browse_btn)

        self.create_btn = QPushButton("Create & Open Workspace")
        self.create_btn.setObjectName("PrimaryButton")
        self.create_btn.setMinimumHeight(38)
        self.create_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.create_btn.clicked.connect(self._on_create)

        form.addRow("Project Name:", self.name_input)
        form.addRow("Source Type:", self.source_type_combo)
        form.addRow("Source Language:", self.source_lang_combo)
        form.addRow("Source File:", file_row)
        form.addRow("", self.create_btn)

        root.addWidget(card)
        root.addStretch(1)

    def _browse_source(self) -> None:
        kind = self.source_type_combo.currentText()
        if kind == "document":
            filt = "Documents (*.txt *.docx *.pdf *.epub);;All Files (*.*)"
        elif kind == "srt":
            filt = "SubRip Subtitles (*.srt);;All Files (*.*)"
        else:
            filt = "Video Files (*.mp4 *.mkv *.mov *.avi *.webm *.m4v);;All Files (*.*)"
        path, _ = QFileDialog.getOpenFileName(self, "Select Source File", "", filt)
        if path:
            self.source_path_input.setText(path)
            if not self.name_input.text().strip():
                from pathlib import Path

                self.name_input.setText(Path(path).stem)

    def _on_create(self) -> None:
        name = self.name_input.text().strip() or "Untitled Drama Project"
        src_type = self.source_type_combo.currentText()
        src_path = self.source_path_input.text().strip()
        src_lang = self.source_lang_combo.currentText()
        self.create_project_requested.emit(name, src_type, src_path, src_lang)
