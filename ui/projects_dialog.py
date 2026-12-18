"""Projects & Processing History dialog with job recovery support."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from database.repository import ProjectRepository


class ProjectsHistoryDialog(QDialog):
    """Manage saved SQLite projects, inspect processing history, and resume jobs."""

    project_open_requested = Signal(int)  # project_id

    def __init__(self, repo: ProjectRepository, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Hakz Tool — Projects & Processing History")
        self.resize(860, 560)
        self._repo = repo
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        proj_header = QLabel("Saved Projects & Resumable Checkpoints")
        proj_header.setObjectName("PanelTitle")
        layout.addWidget(proj_header)

        self.projects_table = QTableWidget(0, 6)
        self.projects_table.setHorizontalHeaderLabels(
            ["ID", "Project Name", "Type", "Segments", "Status", "Last Stage"]
        )
        self.projects_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.projects_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.projects_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.projects_table.verticalHeader().setVisible(False)
        p_hdr = self.projects_table.horizontalHeader()
        p_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        p_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        p_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        p_hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        p_hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        p_hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.projects_table, 2)

        btn_row = QHBoxLayout()
        self.open_button = QPushButton("Open / Recover Project")
        self.open_button.setObjectName("PrimaryButton")
        self.open_button.clicked.connect(self._on_open_clicked)

        self.delete_button = QPushButton("Delete Project")
        self.delete_button.clicked.connect(self._on_delete_clicked)

        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.reject)

        btn_row.addWidget(self.open_button)
        btn_row.addWidget(self.delete_button)
        btn_row.addWidget(self.refresh_button)
        btn_row.addStretch(1)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

        hist_header = QLabel("Processing History")
        hist_header.setObjectName("PanelTitle")
        layout.addWidget(hist_header)

        self.history_table = QTableWidget(0, 6)
        self.history_table.setHorizontalHeaderLabels(
            ["Job", "Project", "Stage", "Status", "Progress", "Message"]
        )
        self.history_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.history_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.history_table.verticalHeader().setVisible(False)
        h_hdr = self.history_table.horizontalHeader()
        h_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        h_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        h_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        h_hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        h_hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        h_hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.history_table, 2)

    def refresh(self) -> None:
        """Reload projects and job history from SQLite."""
        projects = self._repo.list_projects()
        self.projects_table.setRowCount(len(projects))
        for row, proj in enumerate(projects):
            values = [
                str(proj.id),
                proj.name,
                proj.source_type,
                str(proj.segment_count),
                proj.status,
                proj.last_completed_stage or "-",
            ]
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                if col in (0, 2, 3, 4, 5):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.projects_table.setItem(row, col, item)

        jobs = self._repo.list_history(limit=80)
        self.history_table.setRowCount(len(jobs))
        for row, job in enumerate(jobs):
            values = [
                str(job.id),
                job.project_name,
                job.stage,
                job.status,
                f"{job.progress_percent}%",
                job.message,
            ]
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                if col in (0, 2, 3, 4):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.history_table.setItem(row, col, item)

    def _selected_project_id(self) -> int | None:
        row = self.projects_table.currentRow()
        if row < 0:
            return None
        item = self.projects_table.item(row, 0)
        return int(item.text()) if item is not None else None

    def _on_open_clicked(self) -> None:
        pid = self._selected_project_id()
        if pid is None:
            QMessageBox.information(self, "Select Project", "Please select a project row first.")
            return
        self.project_open_requested.emit(pid)
        self.accept()

    def _on_delete_clicked(self) -> None:
        pid = self._selected_project_id()
        if pid is None:
            return
        self._repo.delete_project(pid)
        self.refresh()
