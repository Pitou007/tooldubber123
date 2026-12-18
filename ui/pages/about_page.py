"""About & System Diagnostics page showing version, dependency checks, logs, and notices."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.version import (
    APP_AUTHOR,
    APP_DESCRIPTION,
    APP_LICENSE_NAME,
    APP_NAME,
    APP_VERSION,
    MIN_NVIDIA_DRIVER_CUDA12,
)
from config.settings import get_resource_path
from infrastructure.dependencies import (
    DependencyVerificationReport,
    verify_application_dependencies,
)


class AboutPage(QWidget):
    """Displays Hakz Tool version, icon, dependency/CUDA checks, user guide & notices."""

    run_diagnostics_requested = Signal()
    test_gpu_requested = Signal()

    def __init__(self, logs_dir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._logs_dir = logs_dir
        self._build_ui()
        self.refresh_documents()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        # Header Card with Application Icon & Version
        hero = QFrame()
        hero.setObjectName("PanelCard")
        h_layout = QHBoxLayout(hero)
        h_layout.setContentsMargins(18, 16, 18, 16)
        h_layout.setSpacing(16)

        self.icon_label = QLabel()
        self.icon_label.setFixedSize(64, 64)
        icon_file = get_resource_path("assets/hakz_tool.ico")
        if icon_file.is_file():
            pix = QIcon(str(icon_file)).pixmap(64, 64)
            if not pix.isNull():
                self.icon_label.setPixmap(pix)

        text_col = QVBoxLayout()
        text_col.setSpacing(4)
        self.title_label = QLabel(f"{APP_NAME} v{APP_VERSION}")
        self.title_label.setObjectName("PageTitle")
        self.subtitle_label = QLabel(APP_DESCRIPTION)
        self.subtitle_label.setObjectName("MutedLabel")
        self.meta_label = QLabel(
            f"Author: {APP_AUTHOR} · License: {APP_LICENSE_NAME} · "
            f"CUDA 12 Min NVIDIA Driver: >= {MIN_NVIDIA_DRIVER_CUDA12} (drivers not bundled)"
        )
        self.meta_label.setObjectName("MutedLabel")
        self.meta_label.setWordWrap(True)
        text_col.addWidget(self.title_label)
        text_col.addWidget(self.subtitle_label)
        text_col.addWidget(self.meta_label)

        btn_col = QVBoxLayout()
        btn_col.setSpacing(6)
        self.verify_btn = QPushButton("Verify Dependencies")
        self.verify_btn.setObjectName("PrimaryButton")
        self.verify_btn.clicked.connect(self._on_verify_clicked)

        self.test_gpu_btn = QPushButton("Test GPU Inference")
        self.test_gpu_btn.clicked.connect(self.test_gpu_requested.emit)

        self.open_logs_btn = QPushButton("Open Error Logs Folder")
        self.open_logs_btn.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._logs_dir)))
        )
        btn_col.addWidget(self.verify_btn)
        btn_col.addWidget(self.test_gpu_btn)
        btn_col.addWidget(self.open_logs_btn)

        h_layout.addWidget(self.icon_label)
        h_layout.addLayout(text_col, 1)
        h_layout.addLayout(btn_col)
        root.addWidget(hero)

        # Dependency Verification Output
        diag_card = QFrame()
        diag_card.setObjectName("PanelCard")
        d_layout = QVBoxLayout(diag_card)
        d_layout.setContentsMargins(14, 14, 14, 14)
        d_layout.setSpacing(6)
        d_title = QLabel("Runtime Dependency, FFmpeg & CUDA Verification")
        d_title.setObjectName("PanelTitle")
        self.diag_box = QPlainTextEdit()
        self.diag_box.setReadOnly(True)
        self.diag_box.setMinimumHeight(210)
        self.diag_box.setMaximumHeight(240)
        self.diag_box.setPlainText("Click 'Verify Dependencies' or wait for startup hardware checks.")
        d_layout.addWidget(d_title)
        d_layout.addWidget(self.diag_box)
        root.addWidget(diag_card)

        # Documentation & Notices Tabs
        docs_card = QFrame()
        docs_card.setObjectName("PanelCard")
        doc_layout = QVBoxLayout(docs_card)
        doc_layout.setContentsMargins(14, 14, 14, 14)

        self.doc_tabs = QTabWidget()
        self.user_guide_view = QPlainTextEdit()
        self.user_guide_view.setReadOnly(True)
        self.install_guide_view = QPlainTextEdit()
        self.install_guide_view.setReadOnly(True)
        self.troubleshooting_view = QPlainTextEdit()
        self.troubleshooting_view.setReadOnly(True)
        self.notices_view = QPlainTextEdit()
        self.notices_view.setReadOnly(True)

        self.doc_tabs.addTab(self.user_guide_view, "User Guide")
        self.doc_tabs.addTab(self.install_guide_view, "Installation")
        self.doc_tabs.addTab(self.troubleshooting_view, "Troubleshooting")
        self.doc_tabs.addTab(self.notices_view, "License & 3rd-Party Notices")
        doc_layout.addWidget(self.doc_tabs, 1)
        root.addWidget(docs_card, 1)

        scroll.setWidget(content)
        outer.addWidget(scroll)

    def _on_verify_clicked(self) -> None:
        report = verify_application_dependencies()
        self.set_dependency_report(report)
        self.run_diagnostics_requested.emit()

    def set_dependency_report(self, report: DependencyVerificationReport) -> None:
        self.diag_box.setPlainText(report.to_summary_text())

    def refresh_documents(self) -> None:
        mapping = (
            (self.user_guide_view, "docs/USER_GUIDE.md", "User guide not found."),
            (self.install_guide_view, "docs/INSTALLER_GUIDE.md", "Installer guide not found."),
            (self.troubleshooting_view, "docs/TROUBLESHOOTING.md", "Troubleshooting guide not found."),
            (self.notices_view, "THIRD_PARTY_NOTICES.md", "Third-party notices not found."),
        )
        for widget, rel, fallback in mapping:
            p = get_resource_path(rel)
            if p.is_file():
                widget.setPlainText(p.read_text(encoding="utf-8"))
            else:
                widget.setPlainText(fallback)
