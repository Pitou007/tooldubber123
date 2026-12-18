"""Dashboard page: welcome, quick actions, recent projects, jobs, system & storage telemetry."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.job_queue import PipelineMetricsSnapshot, ResourceLimits
from database.repository import JobSnapshot, ProjectSnapshot
from infrastructure.hardware import HardwareProfile
from infrastructure.system_monitor import SystemTelemetry
from ui.widgets.stat_card import StatCard


class DashboardPage(QWidget):
    """Main dashboard overview with live hardware/storage monitors and project shortcuts."""

    new_project_requested = Signal()
    import_video_requested = Signal()
    open_workspace_requested = Signal()
    open_project_requested = Signal(int)  # project_id
    refresh_requested = Signal()
    cleanup_memory_requested = Signal()
    prune_cache_requested = Signal()
    cancel_active_job_requested = Signal()
    process_queue_requested = Signal()
    cancel_queued_job_requested = Signal(int)  # queue job_id

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._recent_project_ids: list[int] = []
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(14)

        # Welcome Banner Card
        welcome_card = QFrame()
        welcome_card.setObjectName("PanelCard")
        welcome_layout = QHBoxLayout(welcome_card)
        welcome_layout.setContentsMargins(18, 16, 18, 16)
        welcome_layout.setSpacing(14)

        welcome_text = QVBoxLayout()
        welcome_text.setSpacing(4)
        self.welcome_title = QLabel("Welcome to Hakz Tool")
        self.welcome_title.setObjectName("PageTitle")
        self.welcome_subtitle = QLabel(
            "Chinese-to-Khmer AI drama translation, narration, subtitle editing, and 60+ min MP4 studio."
        )
        self.welcome_subtitle.setObjectName("MutedLabel")
        self.welcome_subtitle.setWordWrap(True)
        welcome_text.addWidget(self.welcome_title)
        welcome_text.addWidget(self.welcome_subtitle)

        actions_row = QHBoxLayout()
        actions_row.setSpacing(8)
        self.create_project_btn = QPushButton("Create New Project")
        self.create_project_btn.setObjectName("PrimaryButton")
        self.create_project_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.create_project_btn.clicked.connect(self.new_project_requested.emit)

        self.import_video_btn = QPushButton("Import Video")
        self.import_video_btn.setObjectName("TranscribeButton")
        self.import_video_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.import_video_btn.clicked.connect(self.import_video_requested.emit)

        self.open_workspace_btn = QPushButton("Open Video Translator")
        self.open_workspace_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_workspace_btn.clicked.connect(self.open_workspace_requested.emit)

        actions_row.addWidget(self.create_project_btn)
        actions_row.addWidget(self.import_video_btn)
        actions_row.addWidget(self.open_workspace_btn)

        welcome_layout.addLayout(welcome_text, 1)
        welcome_layout.addLayout(actions_row)
        root.addWidget(welcome_card)

        # System Performance Monitor + GPU/RAM/Storage KPI Grid
        monitor_header = QHBoxLayout()
        monitor_title = QLabel("System Performance & Storage Monitor")
        monitor_title.setObjectName("SectionTitle")
        self.refresh_btn = QPushButton("Refresh Stats")
        self.refresh_btn.setObjectName("InlineButton")
        self.refresh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.refresh_btn.clicked.connect(self.refresh_requested.emit)
        monitor_header.addWidget(monitor_title)
        monitor_header.addStretch(1)
        monitor_header.addWidget(self.refresh_btn)
        root.addLayout(monitor_header)

        kpi_grid = QGridLayout()
        kpi_grid.setSpacing(10)
        self.cpu_card = StatCard("CPU Usage", "Measuring...", "Detecting processor...")
        self.ram_card = StatCard("RAM Usage", "Measuring...", "Detecting memory...")
        self.gpu_util_card = StatCard("GPU Utilization", "Detecting...", "NVIDIA core load")
        self.gpu_card = StatCard("Dedicated VRAM", "Detecting...", "Checking NVIDIA GPU...")
        self.storage_card = StatCard("Storage Usage", "0.0 MB", "Workspace & logs")

        kpi_grid.addWidget(self.cpu_card, 0, 0)
        kpi_grid.addWidget(self.ram_card, 0, 1)
        kpi_grid.addWidget(self.gpu_util_card, 0, 2)
        kpi_grid.addWidget(self.gpu_card, 0, 3)
        kpi_grid.addWidget(self.storage_card, 0, 4)
        root.addLayout(kpi_grid)

        # Live Pipeline Performance, Throughput, ETA & Resource Control Card
        perf_card = QFrame()
        perf_card.setObjectName("PanelCard")
        perf_layout = QVBoxLayout(perf_card)
        perf_layout.setContentsMargins(14, 14, 14, 14)
        perf_layout.setSpacing(10)

        perf_hdr = QHBoxLayout()
        perf_title = QLabel("Live Pipeline Performance & Resource Limits")
        perf_title.setObjectName("PanelTitle")
        self.resource_limits_label = QLabel(
            "GPU Whisper: 1 (large-v3-turbo float16, batch 4) · Translate: 3 · TTS: 2 · Render: 1 · CPU: 2"
        )
        self.resource_limits_label.setObjectName("MutedLabel")
        self.process_queue_btn = QPushButton("Process / Resume Queue")
        self.process_queue_btn.setObjectName("PrimaryButton")
        self.process_queue_btn.clicked.connect(self.process_queue_requested.emit)
        self.cancel_job_btn = QPushButton("Cancel Active")
        self.cancel_job_btn.setObjectName("InlineButton")
        self.cancel_job_btn.clicked.connect(self.cancel_active_job_requested.emit)
        self.cleanup_mem_btn = QPushButton("Safe Memory Cleanup")
        self.cleanup_mem_btn.setObjectName("InlineButton")
        self.cleanup_mem_btn.clicked.connect(self.cleanup_memory_requested.emit)
        self.prune_cache_btn = QPushButton("Prune Caches")
        self.prune_cache_btn.setObjectName("InlineButton")
        self.prune_cache_btn.clicked.connect(self.prune_cache_requested.emit)

        perf_hdr.addWidget(perf_title)
        perf_hdr.addWidget(self.resource_limits_label, 1)
        perf_hdr.addWidget(self.process_queue_btn)
        perf_hdr.addWidget(self.cancel_job_btn)
        perf_hdr.addWidget(self.cleanup_mem_btn)
        perf_hdr.addWidget(self.prune_cache_btn)
        perf_layout.addLayout(perf_hdr)

        metrics_grid = QGridLayout()
        metrics_grid.setSpacing(10)
        self.active_job_card = StatCard("Active Job", "Idle", "Stage: Idle")
        self.segments_progress_card = StatCard(
            "Segments Progress", "0 completed", "0 remaining"
        )
        self.speed_card = StatCard("Processing Speed", "—", "Measured throughput")
        self.eta_card = StatCard("Estimated Remaining", "—", "Shown when reliable")

        metrics_grid.addWidget(self.active_job_card, 0, 0)
        metrics_grid.addWidget(self.segments_progress_card, 0, 1)
        metrics_grid.addWidget(self.speed_card, 0, 2)
        metrics_grid.addWidget(self.eta_card, 0, 3)
        perf_layout.addLayout(metrics_grid)
        root.addWidget(perf_card)

        # Bottom Split: Recent Projects (left) & Processing Jobs (right)
        tables_row = QHBoxLayout()
        tables_row.setSpacing(12)

        # Recent Projects Card (with empty state stack)
        proj_card = QFrame()
        proj_card.setObjectName("PanelCard")
        proj_layout = QVBoxLayout(proj_card)
        proj_layout.setContentsMargins(14, 14, 14, 14)
        proj_layout.setSpacing(8)

        proj_hdr = QHBoxLayout()
        proj_title = QLabel("Recent Projects")
        proj_title.setObjectName("PanelTitle")
        self.open_selected_project_btn = QPushButton("Open Selected")
        self.open_selected_project_btn.setObjectName("InlineButton")
        self.open_selected_project_btn.setEnabled(False)
        self.open_selected_project_btn.clicked.connect(self._on_open_selected_project)
        proj_hdr.addWidget(proj_title)
        proj_hdr.addStretch(1)
        proj_hdr.addWidget(self.open_selected_project_btn)
        proj_layout.addLayout(proj_hdr)

        self.projects_stack = QStackedWidget()
        self.projects_empty = QLabel(
            "No projects saved yet. Click 'Create New Project' or 'Import Video' to get started."
        )
        self.projects_empty.setObjectName("MutedLabel")
        self.projects_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.projects_empty.setWordWrap(True)

        self.recent_projects_table = QTableWidget(0, 4)
        self.recent_projects_table.setHorizontalHeaderLabels(
            ["Project", "Source", "Segments", "Status"]
        )
        self.recent_projects_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.recent_projects_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.recent_projects_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.recent_projects_table.verticalHeader().setVisible(False)
        self.recent_projects_table.itemSelectionChanged.connect(
            self._on_project_selection_changed
        )
        self.recent_projects_table.cellDoubleClicked.connect(
            lambda row, _col: self._emit_project_row(row)
        )
        ph = self.recent_projects_table.horizontalHeader()
        ph.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        ph.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        ph.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        ph.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)

        self.projects_stack.addWidget(self.projects_empty)
        self.projects_stack.addWidget(self.recent_projects_table)
        proj_layout.addWidget(self.projects_stack, 1)

        # Processing Jobs Card (with empty state stack)
        jobs_card = QFrame()
        jobs_card.setObjectName("PanelCard")
        jobs_layout = QVBoxLayout(jobs_card)
        jobs_layout.setContentsMargins(14, 14, 14, 14)
        jobs_layout.setSpacing(8)

        jobs_title = QLabel("Processing Jobs")
        jobs_title.setObjectName("PanelTitle")
        jobs_layout.addWidget(jobs_title)

        self.jobs_stack = QStackedWidget()
        self.jobs_empty = QLabel(
            "No background processing jobs recorded yet. Transcriptions, translations, TTS, and exports appear here."
        )
        self.jobs_empty.setObjectName("MutedLabel")
        self.jobs_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.jobs_empty.setWordWrap(True)

        self.jobs_table = QTableWidget(0, 4)
        self.jobs_table.setHorizontalHeaderLabels(
            ["Project", "Stage", "Status", "Progress"]
        )
        self.jobs_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.jobs_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.jobs_table.verticalHeader().setVisible(False)
        jh = self.jobs_table.horizontalHeader()
        jh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        jh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        jh.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        jh.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)

        self.jobs_stack.addWidget(self.jobs_empty)
        self.jobs_stack.addWidget(self.jobs_table)
        jobs_layout.addWidget(self.jobs_stack, 1)

        tables_row.addWidget(proj_card, 1)
        tables_row.addWidget(jobs_card, 1)
        root.addLayout(tables_row, 1)

        scroll.setWidget(content)
        outer.addWidget(scroll)

    def update_hardware_profile(self, profile: HardwareProfile) -> None:
        """Display detected hardware specification labels."""
        self.cpu_card.subtitle_label.setText(
            f"{profile.cpu_name} ({profile.cpu_generation})"
        )
        if profile.gpu_vram_mb <= 0:
            self.gpu_util_card.set_data("CPU Mode", "No CUDA GPU active")
            self.gpu_card.set_data("CPU Mode", profile.gpu_name)

    def set_resource_limits(self, limits: ResourceLimits) -> None:
        """Display active concurrency & memory limits for this host."""
        self.resource_limits_label.setText(
            f"GPU Whisper: {limits.transcription_gpu_jobs} ({limits.whisper_model} {limits.whisper_compute_type}, batch {limits.whisper_batch_size}) · "
            f"Translate: {limits.translation_concurrent_requests} · TTS: {limits.tts_concurrent_requests} · "
            f"Render: {limits.rendering_jobs} · CPU: {limits.background_cpu_workers} · Max Queue: {limits.max_queued_jobs}"
        )

    def update_pipeline_metrics(self, metrics: PipelineMetricsSnapshot) -> None:
        """Update active job, stage, completed/remaining segments, speed, and conservative ETA."""
        self.active_job_card.set_data(
            metrics.active_job,
            f"Stage: {metrics.current_stage}",
        )
        self.segments_progress_card.set_data(
            f"{metrics.completed_segments} completed",
            f"{metrics.remaining_segments} remaining (total {metrics.total_segments})",
        )
        if metrics.segments_per_sec is not None and metrics.segments_per_sec > 0:
            x_part = (
                f"{metrics.audio_realtime_x:.2f}x realtime · "
                if metrics.audio_realtime_x is not None and metrics.audio_realtime_x > 0
                else ""
            )
            self.speed_card.set_data(
                f"{metrics.segments_per_sec:.2f} seg/s",
                f"{x_part}live throughput",
            )
        else:
            self.speed_card.set_data("—", "Measuring throughput...")

        if metrics.eta_seconds is not None and metrics.eta_seconds >= 0:
            secs = int(round(metrics.eta_seconds))
            mins, rem_s = divmod(secs, 60)
            hrs, mins = divmod(mins, 60)
            eta_txt = f"{hrs}h {mins}m {rem_s}s" if hrs else (f"{mins}m {rem_s}s" if mins else f"{rem_s}s")
            self.eta_card.set_data(eta_txt, "Based on live speed")
        else:
            self.eta_card.set_data("—", "Shown when reliable")

    def update_telemetry(self, telemetry: SystemTelemetry) -> None:
        """Update live CPU, RAM, GPU utilization, dedicated VRAM, and workspace storage cards."""
        cpu_str = (
            f"{telemetry.cpu_percent:.1f}%"
            if telemetry.cpu_percent is not None
            else "Sampling..."
        )
        self.cpu_card.value_label.setText(cpu_str)

        if telemetry.ram_total_gb > 0:
            self.ram_card.set_data(
                f"{telemetry.ram_used_gb:.1f} / {telemetry.ram_total_gb:.1f} GB",
                f"{telemetry.ram_percent:.0f}% used",
            )

        if telemetry.gpu_util_percent is not None:
            self.gpu_util_card.set_data(
                f"{telemetry.gpu_util_percent:.0f}%",
                telemetry.gpu_name,
            )

        if telemetry.vram_total_mb > 0:
            util_part = (
                f"GPU {telemetry.gpu_util_percent:.0f}% · "
                if telemetry.gpu_util_percent is not None
                else ""
            )
            self.gpu_card.set_data(
                f"{telemetry.vram_used_mb} / {telemetry.vram_total_mb} MiB",
                f"{util_part}{telemetry.gpu_name}",
            )

        total_ws_mb = (
            telemetry.storage_projects_mb
            + telemetry.storage_exports_mb
            + telemetry.storage_cache_mb
            + telemetry.storage_logs_mb
        )
        self.storage_card.set_data(
            f"{total_ws_mb:.1f} MB",
            (
                f"Projects {telemetry.storage_projects_mb:.1f} MB · "
                f"Exports {telemetry.storage_exports_mb:.1f} MB · "
                f"Free {telemetry.disk_free_gb:.1f} GB"
            ),
        )

    def set_recent_projects(self, projects: list[ProjectSnapshot]) -> None:
        """Populate Recent Projects table or show empty state."""
        self._recent_project_ids = [p.id for p in projects[:15]]
        if not projects:
            self.projects_stack.setCurrentIndex(0)
            self.open_selected_project_btn.setEnabled(False)
            return

        self.projects_stack.setCurrentIndex(1)
        shown = projects[:15]
        self.recent_projects_table.setRowCount(len(shown))
        for row, proj in enumerate(shown):
            vals = [proj.name, proj.source_type, str(proj.segment_count), proj.status]
            for col, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if col > 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.recent_projects_table.setItem(row, col, item)
        self._on_project_selection_changed()

    def set_processing_jobs(self, jobs: list[JobSnapshot]) -> None:
        """Populate Processing Jobs table or show empty state."""
        if not jobs:
            self.jobs_stack.setCurrentIndex(0)
            return

        self.jobs_stack.setCurrentIndex(1)
        shown = jobs[:20]
        self.jobs_table.setRowCount(len(shown))
        for row, job in enumerate(shown):
            vals = [job.project_name, job.stage, job.status, f"{job.progress_percent}%"]
            for col, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if col > 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.jobs_table.setItem(row, col, item)

    def _on_project_selection_changed(self) -> None:
        row = self.recent_projects_table.currentRow()
        self.open_selected_project_btn.setEnabled(0 <= row < len(self._recent_project_ids))

    def _on_open_selected_project(self) -> None:
        self._emit_project_row(self.recent_projects_table.currentRow())

    def _emit_project_row(self, row: int) -> None:
        if 0 <= row < len(self._recent_project_ids):
            self.open_project_requested.emit(self._recent_project_ids[row])
