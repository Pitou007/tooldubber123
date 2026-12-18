"""Main application window for Video Translator Studio (Phase 2)."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QCloseEvent, QDragEnterEvent, QDropEvent, QIcon
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.version import APP_NAME, APP_VERSION
from config.logging_config import get_default_logs_dir
from config.settings import (
    get_project_root,
    get_resource_path,
    get_writable_data_root,
    load_performance_config,
    validate_job_configuration,
)
from core.dubber import ExportResult
from core.exceptions import ConfigurationError
from core.job_queue import (
    PipelineMetricsTracker,
    ResourceAwareScheduler,
    ResourceLimits,
)
from core.models import SegmentStatus, StudioSettings, VideoInfo
from core.transcriber import TranscriptionResult
from core.translator import TranslationResult
from core.tts import TTSBatchResult
from core.workers import (
    DocumentImportWorker,
    EditExportWorker,
    ExportVideoWorker,
    ExtractAudioWorker,
    FFmpegCheckWorker,
    FinalRenderWorker,
    GpuInferenceTestWorker,
    HardwareCheckWorker,
    LongTranscribeWorker,
    MediaDownloadWorker,
    StoryExtractWorker,
    StoryVisualRenderWorker,
    TranscribeWorker,
    TranslateWorker,
    TTSWorker,
    VideoProbeWorker,
    VoicePreviewWorker,
)
from database.repository import ProjectRepository
from infrastructure.cuda_runtime import (
    GpuInferenceTestResult,
    initialize_cuda_runtime,
)
from infrastructure.dependencies import verify_application_dependencies
from infrastructure.ffmpeg_runner import discover_ffmpeg_binaries
from infrastructure.hardware import HardwareProfile, detect_hardware_profile
from infrastructure.memory_cleanup import safe_release_gpu_and_ram
from infrastructure.system_monitor import SystemTelemetry, collect_system_telemetry
from services.cache_manager import prune_workspace_caches
from services.document_importer import (
    DocumentImportResult,
    import_document,
    split_story_to_segments,
)
from services.media_downloader import DownloadResult
from services.rendering import FinalRenderResult, RenderJobConfig
from services.story_extractor import ExtractedStory
from services.subtitles import export_subtitles_file, import_subtitles_file
from services.tts import (
    SegmentAudioManager,
    TTSProviderConfig,
    create_tts_provider,
    resolve_tts_provider_id,
)
from services.video_editor import VideoEditOptions
from ui.log_panel import LogPanel
from ui.pages.about_page import AboutPage
from ui.pages.dashboard_page import DashboardPage
from ui.pages.new_project_page import NewProjectPage
from ui.pages.stage_pages import (
    AppSettingsPage,
    HistoryPage,
    MediaLibraryPage,
    WebsiteStoryPage,
)
from ui.pages.tool_pages import (
    KhmerVoicePage,
    SubtitleEditorPage,
    TranscriptEditorPage,
    VideoEditorPage,
)
from ui.projects_dialog import ProjectsHistoryDialog
from ui.segments_table import SegmentsTablePanel
from ui.settings_panel import SettingsPanel
from ui.video_preview import VideoPreviewPanel
from ui.widgets.glossary_editor import GlossaryEditorDialog
from ui.widgets.pipeline_tracker import PipelineProgressPanel
from ui.widgets.sidebar import NavigationSidebar
from ui.widgets.stat_card import ErrorBanner
from utils.ffmpeg_helper import SUPPORTED_VIDEO_EXTENSIONS, validate_video_file
from utils.srt_helper import export_srt_file, import_srt_file
from utils.temp_manager import ProjectTempManager
from utils.transcript_export import export_transcript_json, export_transcript_txt

VIDEO_FILE_FILTER = (
    "Video Files (*.mp4 *.mkv *.mov *.avi *.webm *.m4v);;All Files (*.*)"
)
DOCUMENT_FILE_FILTER = (
    "Documents (*.txt *.docx *.pdf *.epub);;All Files (*.*)"
)
MP4_FILE_FILTER = "MPEG-4 Video (*.mp4);;All Files (*.*)"
SRT_FILE_FILTER = "SubRip Subtitles (*.srt);;All Files (*.*)"
SUBTITLE_ALL_FILTER = (
    "Subtitle Files (*.srt *.vtt *.json);;SubRip (*.srt);;WebVTT (*.vtt);;JSON Cues (*.json);;All Files (*.*)"
)
TXT_FILE_FILTER = "Text Files (*.txt);;All Files (*.*)"
JSON_FILE_FILTER = "JSON Transcript (*.json);;All Files (*.*)"
LONG_VIDEO_THRESHOLD_SECONDS = 900.0  # 15+ min videos automatically use chunked checkpointing


class _TelemetryWorker(QThread):
    """Samples live CPU, RAM, GPU/VRAM, and workspace storage off the UI thread."""

    telemetry_ready = Signal(object)  # SystemTelemetry

    def __init__(self, storage_root: Path, logs_dir: Path, parent=None) -> None:
        super().__init__(parent)
        self._storage_root = storage_root
        self._logs_dir = logs_dir

    def run(self) -> None:
        snapshot: SystemTelemetry = collect_system_telemetry(
            self._storage_root, self._logs_dir
        )
        self.telemetry_ready.emit(snapshot)


class MainWindow(QMainWindow):
    """Hakz Tool multi-page desktop dashboard and AI drama translation studio."""

    def __init__(
        self,
        check_ffmpeg_on_start: bool = True,
        config_path: Path | str | None = None,
        db_path: Path | str | None = None,
        workspaces_root: Path | str | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION} — Chinese-to-Khmer AI Drama Studio")
        self.resize(1460, 900)
        self.setMinimumSize(1120, 720)
        self.setAcceptDrops(True)
        icon_file = get_resource_path("assets/hakz_tool.ico")
        if icon_file.is_file():
            self.setWindowIcon(QIcon(str(icon_file)))

        self._config_path = Path(config_path) if config_path is not None else None
        self._storage_root = (
            Path(workspaces_root).parent
            if workspaces_root is not None
            else get_writable_data_root() / "storage"
        )
        self._logs_dir = get_default_logs_dir()
        self._repo = ProjectRepository(db_path=db_path, workspaces_root=workspaces_root)
        self._perf_config = load_performance_config()
        self._scheduler = ResourceAwareScheduler(
            self._repo, ResourceLimits.from_performance_config(self._perf_config)
        )
        self._metrics_tracker = PipelineMetricsTracker()
        self._last_telemetry: SystemTelemetry | None = None
        recovered_queued = self._scheduler.recover_on_startup()
        self._temp_manager = ProjectTempManager(self._storage_root / "temporary")
        self._active_project_id: int | None = None
        self._active_job_id: int | None = None
        self._create_project_on_probe: bool = True
        self._active_workers: list[QThread] = []
        self._probe_worker: VideoProbeWorker | None = None
        self._extract_worker: ExtractAudioWorker | None = None
        self._transcribe_worker: TranscribeWorker | LongTranscribeWorker | None = None
        self._translate_worker: TranslateWorker | None = None
        self._tts_worker: TTSWorker | None = None
        self._voice_preview_worker: VoicePreviewWorker | None = None
        self._export_worker: (
            ExportVideoWorker | EditExportWorker | FinalRenderWorker | StoryVisualRenderWorker | None
        ) = None
        self._doc_worker: DocumentImportWorker | None = None
        self._story_worker: StoryExtractWorker | None = None
        self._download_worker: MediaDownloadWorker | None = None
        self._gpu_test_worker: GpuInferenceTestWorker | None = None
        self._telemetry_worker: _TelemetryWorker | None = None
        self._current_video: VideoInfo | None = None
        self._hardware_profile: HardwareProfile | None = None
        self._verified_gpu_active: bool = False
        self._verified_device: str = "cpu"
        self._verified_compute_type: str = "int8"
        self._ffmpeg_ok: bool = False
        self._ffmpeg_msg: str = "Checking..."
        self._tts_temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._preview_playing_index: int | None = None

        self._tts_preview_audio = QAudioOutput(self)
        self._tts_preview_audio.setVolume(0.95)
        self._tts_preview_player = QMediaPlayer(self)
        self._tts_preview_player.setAudioOutput(self._tts_preview_audio)
        self._tts_preview_player.playbackStateChanged.connect(
            self._on_tts_preview_state_changed
        )

        self._build_ui()
        self._connect_signals()
        self.dashboard_page.set_resource_limits(self._scheduler.limits)
        self.video_editor_page.output_dir_input.setText(str(self._storage_root / "exports"))
        self._refresh_all_page_views()

        self._telemetry_timer = QTimer(self)
        self._telemetry_timer.setInterval(4500)
        self._telemetry_timer.timeout.connect(self._poll_telemetry_if_dashboard)

        self.log_panel.append_log(
            "INFO", "Hakz Tool initialized (Chinese -> Khmer AI Drama Studio)."
        )
        if recovered_queued > 0:
            self.log_panel.append_log(
                "INFO",
                f"Recovered {recovered_queued} interrupted queued job(s) ready for resume.",
            )
        if check_ffmpeg_on_start:
            self._start_ffmpeg_check()
            self._start_hardware_check()
            self.refresh_system_telemetry()
            self._telemetry_timer.start()

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("CentralRoot")
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Header bar
        header_bar = QFrame()
        header_bar.setObjectName("HeaderBar")
        header_bar.setFixedHeight(52)
        header_layout = QHBoxLayout(header_bar)
        header_layout.setContentsMargins(16, 8, 16, 8)
        header_layout.setSpacing(10)

        app_title = QLabel("Hakz Tool")
        app_title.setObjectName("AppTitle")

        phase_badge = QLabel("Chinese → Khmer AI Studio")
        phase_badge.setObjectName("PhaseBadge")

        self.hardware_badge = QLabel("Hardware: Detecting...")
        self.hardware_badge.setObjectName("PhaseBadge")

        self.ffmpeg_badge = QLabel("FFmpeg: Checking...")
        self.ffmpeg_badge.setObjectName("PhaseBadge")

        header_layout.addWidget(app_title)
        header_layout.addWidget(phase_badge)
        header_layout.addStretch(1)
        header_layout.addWidget(self.hardware_badge)
        header_layout.addWidget(self.ffmpeg_badge)
        root_layout.addWidget(header_bar)

        # Body: Sidebar + (Stacked Pages / Bottom Log Console)
        body_row = QWidget()
        body_layout = QHBoxLayout(body_row)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)

        self.sidebar = NavigationSidebar()
        body_layout.addWidget(self.sidebar)

        right_wrapper = QWidget()
        workspace_layout = QVBoxLayout(right_wrapper)
        workspace_layout.setContentsMargins(12, 10, 12, 12)
        workspace_layout.setSpacing(8)

        self.pages_stack = QStackedWidget()
        self._page_indices: dict[str, int] = {}

        # Page 1: Dashboard
        self.dashboard_page = DashboardPage()
        self._register_page("dashboard", self.dashboard_page)

        # Page 2: New Project
        self.new_project_page = NewProjectPage()
        self._register_page("new_project", self.new_project_page)

        # Page 3: Main Video Translator Workspace (3-column studio + pipeline tracker)
        translator_page = QWidget()
        t_layout = QVBoxLayout(translator_page)
        t_layout.setContentsMargins(0, 0, 0, 0)
        t_layout.setSpacing(8)

        self.error_banner = ErrorBanner()
        self.pipeline_tracker = PipelineProgressPanel()
        t_layout.addWidget(self.error_banner)
        t_layout.addWidget(self.pipeline_tracker)

        self.columns_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.columns_splitter.setChildrenCollapsible(False)

        self.settings_panel = SettingsPanel(config_path=self._config_path)
        self.video_preview = VideoPreviewPanel()
        self.segments_panel = SegmentsTablePanel()

        self.columns_splitter.addWidget(self.settings_panel)
        self.columns_splitter.addWidget(self.video_preview)
        self.columns_splitter.addWidget(self.segments_panel)
        self.columns_splitter.setSizes([290, 520, 480])
        self.columns_splitter.setStretchFactor(0, 0)
        self.columns_splitter.setStretchFactor(1, 3)
        self.columns_splitter.setStretchFactor(2, 2)
        t_layout.addWidget(self.columns_splitter, 1)
        self._register_page("video_translator", translator_page)

        # Pages 4-11: Specialized pages wired to shared state & workers
        self.transcript_page = TranscriptEditorPage()
        self._register_page("transcript_editor", self.transcript_page)

        self.khmer_voice_page = KhmerVoicePage()
        self._register_page("khmer_voice", self.khmer_voice_page)

        self.subtitle_page = SubtitleEditorPage()
        self._register_page("subtitle_editor", self.subtitle_page)

        self.video_editor_page = VideoEditorPage()
        self._register_page("video_editor", self.video_editor_page)

        self.web_story_page = WebsiteStoryPage()
        self._register_page("web_story", self.web_story_page)

        self.media_library_page = MediaLibraryPage(self._storage_root, repo=self._repo)
        self._register_page("media_library", self.media_library_page)

        self.history_page = HistoryPage(self._repo)
        self._register_page("history", self.history_page)

        self.app_settings_page = AppSettingsPage()
        self._register_page("settings", self.app_settings_page)

        self.about_page = AboutPage(self._logs_dir)
        self._register_page("about", self.about_page)

        # Bottom panel: Progress bar + Log console
        self.log_panel = LogPanel()

        self.vertical_splitter = QSplitter(Qt.Orientation.Vertical)
        self.vertical_splitter.setChildrenCollapsible(False)
        self.vertical_splitter.addWidget(self.pages_stack)
        self.vertical_splitter.addWidget(self.log_panel)
        self.vertical_splitter.setSizes([620, 170])
        self.vertical_splitter.setStretchFactor(0, 4)
        self.vertical_splitter.setStretchFactor(1, 1)

        workspace_layout.addWidget(self.vertical_splitter, 1)
        body_layout.addWidget(right_wrapper, 1)
        root_layout.addWidget(body_row, 1)

        self.switch_page("dashboard")

    def _register_page(self, key: str, widget: QWidget) -> None:
        idx = self.pages_stack.addWidget(widget)
        self._page_indices[key] = idx

    def switch_page(self, page_key: str) -> None:
        """Switch the active stacked page and highlight its sidebar button."""
        idx = self._page_indices.get(page_key)
        if idx is None:
            return
        self.pages_stack.setCurrentIndex(idx)
        self.sidebar.set_active_page(page_key)
        if page_key == "dashboard":
            self._refresh_dashboard_data()
            self.refresh_system_telemetry()
        elif page_key == "history":
            self.history_page.refresh()
        elif page_key == "media_library":
            self.media_library_page.refresh()
        elif page_key == "about":
            self.about_page.refresh_documents()
            self.about_page.set_dependency_report(
                verify_application_dependencies(
                    verified_gpu_active=self._verified_gpu_active,
                    verified_device=self._verified_device,
                    verified_compute_type=self._verified_compute_type,
                )
            )

    def _connect_signals(self) -> None:
        self.sidebar.page_requested.connect(self.switch_page)

        # Dashboard signals
        self.dashboard_page.new_project_requested.connect(lambda: self.switch_page("new_project"))
        self.dashboard_page.import_video_requested.connect(self.open_import_dialog)
        self.dashboard_page.open_workspace_requested.connect(
            lambda: self.switch_page("video_translator")
        )
        self.dashboard_page.open_project_requested.connect(self._open_and_switch_project)
        self.dashboard_page.refresh_requested.connect(self.refresh_system_telemetry)
        self.dashboard_page.cleanup_memory_requested.connect(self.cleanup_memory_safely)
        self.dashboard_page.prune_cache_requested.connect(self.prune_caches_action)
        self.dashboard_page.cancel_active_job_requested.connect(self.cancel_active_jobs)
        self.dashboard_page.process_queue_requested.connect(self.process_next_queued_job)

        # New Project page
        self.new_project_page.create_project_requested.connect(self._create_project_from_page)

        # Specialized tool pages
        self.transcript_page.transcribe_requested.connect(lambda: self.start_transcription(resume=False))
        self.transcript_page.resume_transcribe_requested.connect(lambda: self.start_transcription(resume=True))
        self.transcript_page.original_text_edited.connect(self._on_transcript_original_edited)
        self.transcript_page.export_txt_requested.connect(self.open_export_transcript_txt_dialog)
        self.transcript_page.export_json_requested.connect(self.open_export_transcript_json_dialog)
        self.transcript_page.export_srt_requested.connect(self.open_export_srt_dialog)
        self.transcript_page.open_workspace_requested.connect(
            lambda: self.switch_page("video_translator")
        )

        self.khmer_voice_page.generate_tts_requested.connect(
            lambda: self.start_tts_generation(mode="all")
        )
        self.khmer_voice_page.resume_tts_requested.connect(
            lambda: self.start_tts_generation(mode="resume")
        )
        self.khmer_voice_page.generate_selected_requested.connect(
            lambda idxs: self.start_tts_generation(mode="selected", selected_indices=idxs)
        )
        self.khmer_voice_page.retry_failed_requested.connect(
            lambda: self.start_tts_generation(mode="failed_only")
        )
        self.khmer_voice_page.voice_preview_requested.connect(self.preview_tts_voice)
        self.khmer_voice_page.manual_timing_requested.connect(self.apply_manual_segment_timing)
        self.khmer_voice_page.voice_controls_changed.connect(self._save_project_voice_settings)
        self.khmer_voice_page.preview_audio_requested.connect(self.toggle_segment_audio_preview)
        self.khmer_voice_page.open_workspace_requested.connect(
            lambda: self.switch_page("video_translator")
        )

        self.subtitle_page.import_srt_requested.connect(self.open_import_srt_dialog)
        self.subtitle_page.import_subtitles_requested.connect(self.open_import_subtitles_dialog)
        self.subtitle_page.export_srt_requested.connect(self.open_export_srt_dialog)
        self.subtitle_page.export_khmer_srt_requested.connect(self.open_export_khmer_srt_dialog)
        self.subtitle_page.export_subtitles_requested.connect(self.open_export_subtitles_dialog)
        self.subtitle_page.translate_requested.connect(self.start_translation)
        self.subtitle_page.clear_cache_requested.connect(self.clear_translation_cache)
        self.subtitle_page.khmer_text_edited.connect(self._on_subtitle_khmer_edited)
        self.subtitle_page.subtitle_cues_replaced.connect(self._on_subtitle_cues_replaced)
        self.subtitle_page.subtitle_preview_seek_requested.connect(
            self._on_subtitle_preview_seek
        )
        self.subtitle_page.glossary_editor.log_message.connect(self.log_panel.append_log)
        self.subtitle_page.open_workspace_requested.connect(
            lambda: self.switch_page("video_translator")
        )

        self.video_editor_page.import_video_requested.connect(self.open_import_dialog)
        self.video_editor_page.export_mp4_requested.connect(self.open_export_video_dialog)
        self.video_editor_page.final_render_requested.connect(self.start_final_render)
        self.video_editor_page.cancel_render_requested.connect(self.cancel_active_jobs)
        self.video_editor_page.export_preview_requested.connect(self.render_preview_video)
        self.video_editor_page.play_pause_requested.connect(self.video_preview.toggle_play_pause)
        self.video_editor_page.seek_requested.connect(self.video_preview.seek_to_seconds)
        self.video_editor_page.edit_options_changed.connect(self._on_video_edit_options_changed)
        self.video_editor_page.open_workspace_requested.connect(
            lambda: self.switch_page("video_translator")
        )
        self.video_preview.media_player.positionChanged.connect(
            lambda pos_ms: self.video_editor_page.set_playhead_seconds(pos_ms / 1000.0)
        )

        self.web_story_page.extract_url_requested.connect(self.extract_story_url)
        self.web_story_page.import_document_requested.connect(self.open_import_document_dialog)
        self.web_story_page.story_text_applied.connect(self._on_story_text_applied)
        self.web_story_page.translate_requested.connect(self.start_translation)
        self.web_story_page.tts_requested.connect(self.start_tts_generation)
        self.web_story_page.open_subtitles_requested.connect(
            lambda: self.switch_page("subtitle_editor")
        )
        self.web_story_page.combine_visual_requested.connect(self.start_story_visual_combine)
        self.web_story_page.open_workspace_requested.connect(
            lambda: self.switch_page("video_translator")
        )

        self.media_library_page.download_configured_requested.connect(self.download_media_url)
        self.media_library_page.cancel_download_requested.connect(self.cancel_active_download)
        self.media_library_page.import_local_video_requested.connect(self.open_import_dialog)
        self.media_library_page.load_video_requested.connect(self._load_library_video)

        self.history_page.open_project_requested.connect(self._open_and_switch_project)

        self.app_settings_page.test_gpu_requested.connect(self.run_gpu_inference_test)
        self.app_settings_page.refresh_cuda_requested.connect(self.refresh_cuda_diagnostics)
        self.about_page.run_diagnostics_requested.connect(self.refresh_cuda_diagnostics)
        self.about_page.test_gpu_requested.connect(self.run_gpu_inference_test)
        self.app_settings_page.cpu_fallback_toggled.connect(
            self.settings_panel.set_cpu_fallback_enabled
        )
        self.settings_panel.allow_cpu_fallback_checkbox.toggled.connect(
            self._sync_cpu_fallback_ui
        )
        self._sync_cpu_fallback_ui(
            self.settings_panel.current_settings().allow_cpu_fallback
        )

        # Workspace panels
        self.settings_panel.import_requested.connect(self.open_import_dialog)
        self.settings_panel.extract_audio_requested.connect(self.start_audio_extraction)
        self.settings_panel.import_document_requested.connect(self.open_import_document_dialog)
        self.settings_panel.extract_story_requested.connect(self.open_extract_story_dialog)
        self.settings_panel.download_media_requested.connect(self.open_download_media_dialog)
        self.settings_panel.projects_requested.connect(lambda: self.switch_page("history"))
        self.settings_panel.transcribe_requested.connect(self.start_transcription)
        self.settings_panel.translate_requested.connect(self.start_translation)
        self.settings_panel.generate_tts_requested.connect(self.start_tts_generation)
        self.settings_panel.export_video_requested.connect(self.open_export_video_dialog)
        self.settings_panel.glossary_requested.connect(self.open_glossary_dialog)
        self.settings_panel.settings_changed.connect(self._on_settings_changed)
        self.log_panel.cancel_requested.connect(self.cancel_active_jobs)
        self.video_preview.log_message.connect(self.log_panel.append_log)
        self.segments_panel.log_message.connect(self.log_panel.append_log)
        self.segments_panel.segments_changed.connect(self._on_segments_count_changed)
        self.segments_panel.segments_edited.connect(self._on_segments_edited)
        self.segments_panel.tts_availability_changed.connect(
            self.settings_panel.set_has_tts_audio
        )
        self.segments_panel.preview_audio_requested.connect(self.toggle_segment_audio_preview)
        self.segments_panel.segment_selected.connect(self.video_preview.seek_to_seconds)
        self.segments_panel.import_srt_requested.connect(self.open_import_srt_dialog)
        self.segments_panel.export_srt_requested.connect(self.open_export_srt_dialog)
        self.segments_panel.export_khmer_srt_requested.connect(
            self.open_export_khmer_srt_dialog
        )

    def _track_worker(self, worker: QThread) -> None:
        self._active_workers.append(worker)
        worker.finished.connect(lambda: self._release_worker(worker))
        self.log_panel.set_job_running(self._has_busy_pipeline_worker() or not isinstance(worker, (_TelemetryWorker, FFmpegCheckWorker, HardwareCheckWorker)))

    def _release_worker(self, worker: QThread) -> None:
        if worker in self._active_workers:
            self._active_workers.remove(worker)
        worker.deleteLater()
        self.log_panel.set_job_running(self._has_busy_pipeline_worker())

    def cancel_active_jobs(self) -> None:
        """Request interruption on any active background processing workers."""
        cancelled_any = False
        for worker in list(self._active_workers):
            if worker.isRunning() and not isinstance(
                worker, (_TelemetryWorker, FFmpegCheckWorker, HardwareCheckWorker)
            ):
                worker.requestInterruption()
                cancelled_any = True
        if cancelled_any:
            self.log_panel.append_log("WARN", "Cancellation requested for active job...")

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        """Accept local file drops for supported video formats."""
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        """Validate and import a video file dropped onto the main window."""
        urls = [u for u in event.mimeData().urls() if u.isLocalFile()]
        if not urls:
            return
        file_path = urls[0].toLocalFile()
        ext = Path(file_path).suffix.lower()
        if ext not in SUPPORTED_VIDEO_EXTENSIONS:
            supported = ", ".join(sorted(e.lstrip(".").upper() for e in SUPPORTED_VIDEO_EXTENSIONS))
            msg = f"Unsupported dropped file '{Path(file_path).name}'. Drop a video ({supported})."
            self.log_panel.append_log("WARN", msg)
            QMessageBox.warning(self, "Unsupported File", msg)
            return
        event.acceptProposedAction()
        self.switch_page("video_translator")
        self.import_video(file_path)

    def _start_ffmpeg_check(self) -> None:
        worker = FFmpegCheckWorker(self)
        worker.log_message.connect(self.log_panel.append_log)
        worker.check_completed.connect(self._on_ffmpeg_checked)
        self._track_worker(worker)
        worker.start()

    def _start_hardware_check(self) -> None:
        worker = HardwareCheckWorker(self)
        worker.log_message.connect(self.log_panel.append_log)
        worker.hardware_detected.connect(self._on_hardware_detected)
        worker.nvenc_checked.connect(self.video_editor_page.set_nvenc_status)
        self._track_worker(worker)
        worker.start()

    def _format_active_processing_device(self) -> str:
        """Format the active processing device clearly; never report GPU active before inference verification."""
        profile = self._hardware_profile
        cpu_name = profile.cpu_name if profile is not None else "CPU"
        gpu_name = profile.gpu_name if profile is not None else "NVIDIA GPU"
        if self._verified_gpu_active:
            compute = self._verified_compute_type or (
                profile.recommended_compute_type if profile is not None else "float16"
            )
            return f"GPU: {gpu_name} (CUDA, {compute})"
        return f"CPU: {cpu_name} (int8)"

    def _refresh_active_device_indicators(self) -> None:
        profile = self._hardware_profile
        self.hardware_badge.setText(self._format_active_processing_device())
        if profile is not None:
            cuda_hint = (
                f"CUDA libs detected ({profile.gpu_vram_gb:.1f} GB VRAM); inference {'verified' if self._verified_gpu_active else 'unverified'}"
                if profile.cuda_ready
                else f"CUDA unavailable ({'; '.join(profile.missing_cuda_dlls) or 'CPU int8'})"
            )
            self.hardware_badge.setToolTip(
                f"{profile.cpu_name} ({profile.cpu_generation}) | RAM {profile.ram_total_gb:.2f} GB | {profile.gpu_name} | {cuda_hint}"
            )
        self.about_page.set_dependency_report(
            verify_application_dependencies(
                verified_gpu_active=self._verified_gpu_active,
                verified_device=self._verified_device,
                verified_compute_type=self._verified_compute_type,
            )
        )

    def _on_hardware_detected(self, profile: HardwareProfile) -> None:
        self._hardware_profile = profile
        self.dashboard_page.update_hardware_profile(profile)
        cuda_status = initialize_cuda_runtime()
        self.app_settings_page.update_hardware_info(
            profile, self._ffmpeg_ok, self._ffmpeg_msg, cuda_status=cuda_status
        )
        self._refresh_active_device_indicators()

    def _sync_cpu_fallback_ui(self, enabled: bool) -> None:
        chk = self.app_settings_page.explicit_cpu_fallback_check
        chk.blockSignals(True)
        chk.setChecked(bool(enabled))
        chk.blockSignals(False)

    def refresh_cuda_diagnostics(self) -> None:
        """Re-run Windows CUDA DLL registration and CTranslate2 diagnostics."""
        profile = detect_hardware_profile()
        cuda_status = initialize_cuda_runtime(on_log=self.log_panel.append_log)
        self._on_hardware_detected(profile)
        self.app_settings_page.update_hardware_info(
            profile, self._ffmpeg_ok, self._ffmpeg_msg, cuda_status=cuda_status
        )

    def run_gpu_inference_test(self) -> None:
        """Test real Whisper large-v3-turbo inference on CUDA in a background QThread."""
        if self._gpu_test_worker is not None and self._gpu_test_worker.isRunning():
            return
        settings = self.settings_panel.current_settings()
        model_name = settings.whisper_model or "large-v3-turbo"
        self.app_settings_page.set_gpu_test_busy(True)
        self.about_page.test_gpu_btn.setEnabled(False)
        worker = GpuInferenceTestWorker(
            model_size=model_name,
            allow_cpu_fallback=settings.allow_cpu_fallback,
            parent=self,
        )
        self._gpu_test_worker = worker
        worker.log_message.connect(self.log_panel.append_log)
        worker.test_completed.connect(self._on_gpu_test_completed)
        worker.finished.connect(self._on_gpu_test_finished)
        self._track_worker(worker)
        worker.start()

    def _on_gpu_test_completed(self, res: GpuInferenceTestResult) -> None:
        self._verified_gpu_active = bool(res.verified_gpu_active)
        self._verified_device = res.actual_device
        self._verified_compute_type = res.actual_compute_type
        cpu_name = self._hardware_profile.cpu_name if self._hardware_profile is not None else "CPU"
        self.app_settings_page.apply_gpu_test_result(res, cpu_name=cpu_name)
        self._refresh_active_device_indicators()
        if res.verified_gpu_active:
            QMessageBox.information(self, "GPU Inference Verified", res.message)
        elif res.success:
            QMessageBox.information(self, "Explicit CPU Fallback Verified", res.message)
        else:
            QMessageBox.warning(self, "CUDA Test Failed", res.message)

    def _on_gpu_test_finished(self) -> None:
        self.app_settings_page.set_gpu_test_busy(False)
        self.about_page.test_gpu_btn.setEnabled(True)
        self._gpu_test_worker = None

    def _poll_telemetry_if_dashboard(self) -> None:
        if self.pages_stack.currentIndex() == self._page_indices.get("dashboard"):
            self.refresh_system_telemetry()

    def refresh_system_telemetry(self) -> None:
        """Refresh live CPU/RAM/GPU/storage metrics in a background QThread."""
        if self._telemetry_worker is not None and self._telemetry_worker.isRunning():
            return
        worker = _TelemetryWorker(self._storage_root, self._logs_dir, self)
        self._telemetry_worker = worker
        worker.telemetry_ready.connect(self._on_telemetry_ready)
        worker.finished.connect(lambda: setattr(self, "_telemetry_worker", None))
        self._track_worker(worker)
        worker.start()

    def _on_telemetry_ready(self, telemetry: SystemTelemetry) -> None:
        self._last_telemetry = telemetry
        self.dashboard_page.update_telemetry(telemetry)
        self.dashboard_page.update_pipeline_metrics(self._metrics_tracker.snapshot())

    def _refresh_dashboard_data(self) -> None:
        self.dashboard_page.set_recent_projects(self._repo.list_projects())
        self.dashboard_page.set_processing_jobs(self._repo.list_history(limit=30))
        self.dashboard_page.update_pipeline_metrics(self._metrics_tracker.snapshot())

    def cleanup_memory_safely(self) -> None:
        """Release Python/CUDA memory cleanly only when no GPU model holds an active lease."""
        report = safe_release_gpu_and_ram(force_gc=True, allow_gpu_purge=True)
        if report.skipped_reason:
            self.log_panel.append_log("WARN", report.skipped_reason)
        else:
            self.log_panel.append_log(
                "INFO",
                f"Safe memory cleanup freed {report.gc_collected_objects} Python object(s)"
                + (" + CUDA cache." if report.gpu_cache_cleared else "."),
            )
        self.refresh_system_telemetry()

    def prune_caches_action(self) -> None:
        """Prune workspace temporary/cache files safely without breaking active projects."""
        res = prune_workspace_caches(self._repo, self._storage_root, clear_temp=True)
        self.log_panel.append_log(
            "INFO",
            f"Pruned {res['temp_files_removed']} temp/cache file(s) ({res['temp_bytes_freed'] / (1024 * 1024):.2f} MB freed).",
        )
        self.refresh_system_telemetry()

    def process_next_queued_job(self) -> None:
        """Recover and dispatch the next ready job in the persistent queue."""
        queued = self._repo.list_persistent_jobs(status_filter=("queued",), limit=20)
        if not queued:
            self.log_panel.append_log("INFO", "No pending jobs in persistent queue.")
            return
        job = self._scheduler.claim_next_queued_job(telemetry=self._last_telemetry)
        if job is None:
            self.log_panel.append_log(
                "WARN",
                "Queued jobs are waiting for GPU/RAM/slot headroom to clear before starting.",
            )
            return
        proj_id = job.get("project_id")
        if proj_id is not None:
            self.recover_project(int(proj_id))
        jtype = job.get("job_type", "")
        self.log_panel.append_log("INFO", f"Resuming queued job #{job['id']} ({jtype}).")
        try:
            if jtype == "transcribe":
                self.start_transcription(resume=True)
            elif jtype == "translate":
                self.start_translation()
            elif jtype == "tts":
                self.start_tts_generation()
            elif jtype == "render":
                self.start_final_render()
            self._scheduler.complete_job(int(job["id"]))
        except Exception as exc:
            self._scheduler.fail_job(int(job["id"]), str(exc), allow_retry=True)

    def _on_segments_count_changed(self, count: int) -> None:
        self.settings_panel.set_has_segments(count > 0)
        self._refresh_all_page_views()

    def _on_segments_edited(self) -> None:
        self._sync_active_project_segments()
        self._refresh_all_page_views()

    def _on_transcript_original_edited(self, segment_index: int, new_text: str) -> None:
        segments = self.segments_panel.segments()
        updated_seg = None
        for seg in segments:
            if seg.index == segment_index:
                seg.original_text = new_text
                updated_seg = seg
                break
        if updated_seg is None:
            return
        self.segments_panel.update_segment_item(updated_seg)
        self._sync_active_project_segments()
        self.khmer_voice_page.set_segments(segments)
        self.subtitle_page.set_segments(segments)
        self.web_story_page.set_segments(segments)
        self._refresh_dashboard_data()

    def _on_subtitle_khmer_edited(self, segment_index: int, new_khmer: str) -> None:
        segments = self.segments_panel.segments()
        updated_seg = None
        for seg in segments:
            if seg.index == segment_index:
                seg.khmer_text = new_khmer
                if new_khmer and seg.status in (SegmentStatus.PENDING, SegmentStatus.TRANSCRIBED):
                    seg.status = SegmentStatus.TRANSLATED
                updated_seg = seg
                break
        if updated_seg is None:
            return
        self.segments_panel.update_segment_item(updated_seg)
        self._sync_active_project_segments()
        self.khmer_voice_page.set_segments(segments)
        self.web_story_page.set_segments(segments)
        self.video_preview.set_subtitle_segments(segments)
        self._refresh_dashboard_data()

    def _on_subtitle_cues_replaced(self, new_segments: list) -> None:
        self.segments_panel.set_segments(new_segments)
        self._sync_active_project_segments()
        self._refresh_all_page_views()

    def _on_subtitle_preview_seek(self, seconds: float) -> None:
        self.video_preview.seek_to_seconds(seconds)
        self.switch_page("video_translator")

    def open_glossary_dialog(self) -> None:
        """Open the Glossary Editor dialog scoped to the active project + global terms."""
        dlg = GlossaryEditorDialog(
            repo=self._repo,
            project_id=self._active_project_id,
            parent=self,
        )
        dlg.editor.log_message.connect(self.log_panel.append_log)
        dlg.exec()
        self.subtitle_page.glossary_editor.set_context(self._repo, self._active_project_id)

    def clear_translation_cache(self) -> None:
        """Clear cached segment translations from SQLite."""
        removed = self._repo.clear_translation_cache()
        self.log_panel.append_log(
            "INFO", f"Cleared {removed} cached translation entry/entries from SQLite."
        )

    def _refresh_all_page_views(self) -> None:
        segments = self.segments_panel.segments()
        self.transcript_page.set_video_loaded(self._current_video is not None)
        self.transcript_page.set_segments(segments)
        self.khmer_voice_page.set_segments(segments)
        self.subtitle_page.set_segments(segments)
        self.subtitle_page.glossary_editor.set_context(self._repo, self._active_project_id)
        self.web_story_page.set_segments(segments)
        self.video_preview.set_subtitle_segments(segments)

        has_tts = any(s.audio_path and Path(s.audio_path).is_file() for s in segments)
        settings = self.settings_panel.current_settings()
        try:
            tts_caps = create_tts_provider(
                TTSProviderConfig(
                    provider_id=resolve_tts_provider_id(settings.tts_provider),
                    voice_id=settings.khmer_voice,
                    api_key=settings.gemini_api_key,
                )
            ).capabilities
            self.khmer_voice_page.set_provider_capabilities(
                supports_pitch=tts_caps.supports_pitch
            )
        except Exception:
            pass
        self.video_editor_page.update_state(
            video=self._current_video,
            has_tts=has_tts,
            speed=settings.playback_speed,
            mute_orig=settings.mute_original_audio,
            orig_vol=settings.original_audio_volume,
            dub_vol=settings.dub_audio_volume,
            burn_subs=settings.burn_subtitles,
            segments=segments,
        )
        self.video_editor_page.set_export_history(self._repo.list_export_history(limit=30))

        if segments:
            translated_n = sum(1 for s in segments if s.khmer_text.strip())
            sub_pct = int((translated_n / len(segments)) * 100)
            self.pipeline_tracker.set_stage(
                "subtitles", sub_pct, f"{translated_n}/{len(segments)} ready"
            )
        else:
            self.pipeline_tracker.set_stage("subtitles", 0, "Idle")

        self._refresh_dashboard_data()

    def _open_and_switch_project(self, project_id: int) -> None:
        self.recover_project(project_id)
        self.switch_page("video_translator")

    def _create_project_from_page(
        self, name: str, source_type: str, source_path: str, source_lang: str
    ) -> None:
        self.settings_panel.source_lang_combo.setCurrentText(source_lang)
        proj = self._repo.create_project(
            name=name,
            source_type=source_type,
            source_path=source_path,
            source_language=source_lang,
            target_language=self.settings_panel.current_settings().target_language,
        )
        self._active_project_id = proj.id
        self.segments_panel.set_segments([])
        self.pipeline_tracker.reset_all()
        self.log_panel.append_log("INFO", f"Created project #{proj.id}: '{proj.name}'.")
        self.switch_page("video_translator")
        if source_path and Path(source_path).is_file():
            if source_type == "video":
                self.import_video(source_path, create_project=False)
            elif source_type == "document":
                self.import_document_file(source_path)
            elif source_type == "srt":
                self.import_srt(source_path)
        self._refresh_all_page_views()

    def _load_library_video(self, file_path: str) -> None:
        self.import_video(file_path)
        self.switch_page("video_translator")

    def _ensure_active_project(self, name: str, source_type: str, source_path: str) -> int:
        settings = self.settings_panel.current_settings()
        if self._active_project_id is None:
            proj = self._repo.create_project(
                name=name,
                source_type=source_type,
                source_path=source_path,
                source_language=settings.source_language,
                target_language=settings.target_language,
            )
            self._active_project_id = proj.id
            self.log_panel.append_log(
                "INFO", f"Created project #{proj.id}: '{proj.name}'."
            )
        return self._active_project_id

    def _sync_active_project_segments(self) -> None:
        if self._active_project_id is not None:
            self._repo.save_segments(
                self._active_project_id, self.segments_panel.segments()
            )

    def _on_ffmpeg_checked(self, available: bool, version_line: str, _ffprobe_path: str) -> None:
        self._ffmpeg_ok = available
        self._ffmpeg_msg = version_line
        if available:
            self.ffmpeg_badge.setText("FFmpeg: Ready")
            self.ffmpeg_badge.setObjectName("FfmpegBadgeOk")
            self.ffmpeg_badge.setToolTip(version_line)
        else:
            self.ffmpeg_badge.setText("FFmpeg: Missing")
            self.ffmpeg_badge.setObjectName("FfmpegBadgeWarn")
            self.ffmpeg_badge.setToolTip(version_line)
        self.ffmpeg_badge.style().unpolish(self.ffmpeg_badge)
        self.ffmpeg_badge.style().polish(self.ffmpeg_badge)
        if self._hardware_profile is not None:
            self.app_settings_page.update_hardware_info(
                self._hardware_profile, self._ffmpeg_ok, self._ffmpeg_msg
            )

    def open_import_dialog(self) -> None:
        """Open a file chooser dialog to import a local video."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Video",
            "",
            VIDEO_FILE_FILTER,
        )
        if file_path:
            self.import_video(file_path)

    def import_video(self, file_path: str, create_project: bool = True) -> None:
        """Validate, probe video metadata, and generate thumbnail off the UI thread."""
        if self._probe_worker is not None and self._probe_worker.isRunning():
            self.log_panel.append_log("WARN", "A video import is already in progress.")
            return

        try:
            validate_video_file(file_path)
        except Exception as exc:
            self.log_panel.append_log("ERROR", f"Video validation failed: {exc}")
            QMessageBox.warning(self, "Invalid Video File", str(exc))
            return

        self._create_project_on_probe = create_project
        self.settings_panel.set_importing(True)
        self.log_panel.set_progress(10, "Starting video import...")

        workspace_dir = ""
        if not create_project and self._active_project_id is not None:
            proj = self._repo.get_project(self._active_project_id)
            if proj is not None:
                workspace_dir = proj.workspace_dir

        thumb_path = str(
            self._temp_manager.thumbnail_path_for(
                file_path,
                project_id=self._active_project_id,
                workspace_dir=workspace_dir,
            )
        )

        worker = VideoProbeWorker(file_path, thumbnail_path=thumb_path, parent=self)
        self._probe_worker = worker
        worker.progress_changed.connect(self.log_panel.set_progress)
        worker.log_message.connect(self.log_panel.append_log)
        worker.probe_succeeded.connect(self._on_video_probed)
        worker.probe_failed.connect(self._on_video_probe_failed)
        worker.finished.connect(self._on_probe_finished)
        self._track_worker(worker)
        worker.start()

    def start_audio_extraction(self) -> None:
        """Extract 16kHz mono WAV audio into the project's temporary directory via FFmpeg."""
        if self._current_video is None:
            msg = "Please import a video before extracting audio."
            self.log_panel.append_log("WARN", msg)
            QMessageBox.information(self, "No Video Imported", msg)
            return

        if self._has_busy_pipeline_worker():
            self.log_panel.append_log("WARN", "Another background task is currently running.")
            return

        if not discover_ffmpeg_binaries()[0]:
            msg = "FFmpeg is missing or not found on PATH. Install FFmpeg to extract audio."
            self.log_panel.append_log("ERROR", msg)
            QMessageBox.warning(self, "FFmpeg Missing", msg)
            return

        if not self._current_video.has_audio:
            msg = f"No audio track found in '{self._current_video.file_name}'."
            self.log_panel.append_log("ERROR", msg)
            QMessageBox.warning(self, "No Audio Track", msg)
            return

        project_id = self._ensure_active_project(
            name=Path(self._current_video.file_name).stem,
            source_type="video",
            source_path=self._current_video.file_path,
        )
        proj = self._repo.get_project(project_id)
        wav_out = self._temp_manager.audio_wav_path_for(
            self._current_video.file_path,
            project_id=project_id,
            workspace_dir=proj.workspace_dir if proj is not None else "",
        )
        self._active_job_id = self._repo.start_job(
            project_id,
            "extract_audio",
            f"Extracting audio from '{self._current_video.file_name}'",
        )
        self.settings_panel.set_extracting_audio(True)
        self.log_panel.set_progress(2, "Starting audio extraction...")

        worker = ExtractAudioWorker(
            video_path=self._current_video.file_path,
            output_wav_path=str(wav_out),
            duration_seconds=self._current_video.duration_seconds,
            parent=self,
        )
        self._extract_worker = worker
        worker.progress_changed.connect(self.log_panel.set_progress)
        worker.log_message.connect(self.log_panel.append_log)
        worker.extraction_succeeded.connect(self._on_audio_extracted)
        worker.extraction_failed.connect(self._on_audio_extraction_failed)
        worker.finished.connect(self._on_audio_extraction_finished)
        self._track_worker(worker)
        worker.start()

    def _on_audio_extracted(self, wav_path: str) -> None:
        if self._active_project_id is not None:
            self._repo.update_checkpoint(
                self._active_project_id,
                status="audio_extracted",
                last_completed_stage="extract_audio",
                checkpoint_updates={"extracted_wav_path": wav_path},
            )
        if self._active_job_id is not None:
            self._repo.finish_job(
                self._active_job_id, "completed", 100, f"Extracted {Path(wav_path).name}"
            )
            self._active_job_id = None
        self._refresh_dashboard_data()

    def _on_audio_extraction_failed(self, error_message: str) -> None:
        if self._active_job_id is not None:
            self._repo.finish_job(self._active_job_id, "failed", 0, error_message)
            self._active_job_id = None
        self._refresh_dashboard_data()
        QMessageBox.warning(self, "Audio Extraction Failed", error_message)

    def _on_audio_extraction_finished(self) -> None:
        self.settings_panel.set_extracting_audio(False)
        self._extract_worker = None

    def _on_video_probed(self, info: VideoInfo) -> None:
        self._current_video = info
        self.settings_panel.set_video_info(info)
        self.video_preview.load_video(info.file_path, info.file_name)
        if self._create_project_on_probe or self._active_project_id is None:
            proj = self._repo.create_project(
                name=Path(info.file_name).stem,
                source_type="video",
                source_path=info.file_path,
                source_language=self.settings_panel.current_settings().source_language,
                target_language=self.settings_panel.current_settings().target_language,
            )
            self._active_project_id = proj.id
            job_id = self._repo.start_job(proj.id, "import_video", f"Imported '{info.file_name}'")
            self._repo.finish_job(job_id, "completed", 100, f"Loaded {info.file_name}")
        if info.audio_codec == "none":
            self.log_panel.append_log(
                "WARN",
                f"'{info.file_name}' has no audio track; speech-to-text will not be available.",
            )
        self._refresh_all_page_views()

    def _on_video_probe_failed(self, error_message: str) -> None:
        QMessageBox.warning(
            self,
            "Import Video Failed",
            f"Could not inspect the selected video file:\n\n{error_message}",
        )

    def _on_probe_finished(self) -> None:
        self.settings_panel.set_importing(False)
        self._probe_worker = None

    def start_transcription(self, resume: bool = False) -> None:
        """Extract audio with FFmpeg and transcribe speech (chunked for 60+ min videos)."""
        if self._current_video is None:
            message = "Please import a video before starting transcription."
            self.log_panel.append_log("WARN", message)
            QMessageBox.information(self, "No Video Imported", message)
            return

        if self._transcribe_worker is not None and self._transcribe_worker.isRunning():
            self.log_panel.append_log("WARN", "Transcription is already running.")
            return

        if not discover_ffmpeg_binaries()[0]:
            message = (
                "FFmpeg is missing or not found on PATH. "
                "Install FFmpeg and restart Hakz Tool to extract audio."
            )
            self.log_panel.append_log("ERROR", message)
            self.log_panel.set_progress(0, "FFmpeg missing")
            QMessageBox.warning(self, "FFmpeg Missing", message)
            return

        if self._current_video.audio_codec == "none":
            message = (
                f"No audio track found in '{self._current_video.file_name}'. "
                "Speech-to-text requires a video with an audio stream."
            )
            self.log_panel.append_log("ERROR", message)
            self.log_panel.set_progress(0, "No audio track found")
            QMessageBox.warning(self, "No Audio Track", message)
            return

        slot_ok, slot_reason = self._scheduler.acquire_slot(
            "transcribe", "active_transcribe", telemetry=self._last_telemetry
        )
        if not slot_ok:
            self.log_panel.append_log("WARN", slot_reason)
            QMessageBox.warning(self, "Resource Limit Reached", slot_reason)
            return

        settings = self.settings_panel.current_settings()
        project_id = self._ensure_active_project(
            name=Path(self._current_video.file_name).stem,
            source_type="video",
            source_path=self._current_video.file_path,
        )
        proj = self._repo.get_project(project_id)
        self._active_job_id = self._repo.start_job(
            project_id,
            "transcribe",
            f"Transcribing '{self._current_video.file_name}' ({settings.whisper_model})",
        )

        if not resume:
            self.segments_panel.set_segments([])
        self.settings_panel.set_transcribing(True)
        self.log_panel.set_progress(2, "Starting speech-to-text...")

        use_chunked = (
            resume
            or self._current_video.duration_seconds >= LONG_VIDEO_THRESHOLD_SECONDS
        )
        if use_chunked and proj is not None and proj.workspace_dir:
            worker: TranscribeWorker | LongTranscribeWorker = LongTranscribeWorker(
                video_path=self._current_video.file_path,
                workspace_dir=proj.workspace_dir,
                model_size=settings.whisper_model,
                language_label=settings.source_language,
                batch_size=settings.whisper_batch_size,
                beam_size=settings.beam_size,
                cpu_threads=settings.cpu_threads,
                num_workers=settings.model_workers,
                vad_filter=settings.vad_filter,
                word_timestamps=settings.word_timestamps,
                condition_on_previous_text=settings.condition_on_previous_text,
                device_mode=settings.whisper_device_mode,
                allow_cpu_fallback=settings.allow_cpu_fallback,
                repo=self._repo,
                project_id=project_id,
                resume=resume,
                parent=self,
            )
        else:
            worker = TranscribeWorker(
                video_path=self._current_video.file_path,
                model_size=settings.whisper_model,
                language_label=settings.source_language,
                batch_size=settings.whisper_batch_size,
                beam_size=settings.beam_size,
                cpu_threads=settings.cpu_threads,
                num_workers=settings.model_workers,
                vad_filter=settings.vad_filter,
                word_timestamps=settings.word_timestamps,
                condition_on_previous_text=settings.condition_on_previous_text,
                device_mode=settings.whisper_device_mode,
                allow_cpu_fallback=settings.allow_cpu_fallback,
                parent=self,
            )

        self._transcribe_worker = worker
        self._metrics_tracker.start_stage(
            f"Transcribe: {self._current_video.file_name}",
            "Transcribing audio",
            0,
        )
        self.dashboard_page.update_pipeline_metrics(self._metrics_tracker.snapshot())
        self.error_banner.clear()
        self.pipeline_tracker.set_stage("transcript", 5, "Running...")
        worker.progress_changed.connect(self.log_panel.set_progress)
        worker.progress_changed.connect(
            lambda pct, _msg: self.pipeline_tracker.set_stage("transcript", pct, f"{pct}%")
        )
        worker.log_message.connect(self.log_panel.append_log)
        worker.segment_transcribed.connect(self._on_segment_transcribed_metric)
        worker.transcription_succeeded.connect(self._on_transcription_succeeded)
        worker.transcription_failed.connect(self._on_transcription_failed)
        worker.finished.connect(self._on_transcription_finished)
        self._track_worker(worker)
        worker.start()

    def _on_segment_transcribed_metric(self, seg) -> None:
        self.segments_panel.append_segment(seg)
        cur = self._metrics_tracker.snapshot().completed_segments + 1
        snap = self._metrics_tracker.update_progress(
            cur,
            processed_audio_seconds=float(getattr(seg, "end_seconds", 0.0)),
        )
        self.dashboard_page.update_pipeline_metrics(snap)

    def _on_transcription_succeeded(self, result: TranscriptionResult) -> None:
        if result.runtime_device == "cuda":
            self._verified_gpu_active = True
            self._verified_device = "cuda"
            self._verified_compute_type = result.runtime_compute_type or "float16"
        elif result.runtime_device == "cpu":
            self._verified_gpu_active = False
            self._verified_device = "cpu"
            self._verified_compute_type = result.runtime_compute_type or "int8"
        if result.runtime_device in ("cuda", "cpu"):
            profile = self._hardware_profile
            self.app_settings_page.set_verified_device_from_transcription(
                result.runtime_device,
                result.runtime_compute_type,
                gpu_name=profile.gpu_name if profile is not None else "NVIDIA GPU",
                cpu_name=profile.cpu_name if profile is not None else "CPU",
            )
            self._refresh_active_device_indicators()
        self.segments_panel.set_segments(result.segments)
        self.pipeline_tracker.set_stage(
            "transcript", 100, f"Done ({len(result.segments)})"
        )
        if self._active_project_id is not None:
            self._repo.save_segments(self._active_project_id, result.segments)
            self._repo.update_checkpoint(
                self._active_project_id,
                status="transcribed",
                last_completed_stage="transcribe",
            )
        if self._active_job_id is not None:
            self._repo.finish_job(
                self._active_job_id,
                "completed",
                100,
                f"Transcribed {len(result.segments)} segment(s)",
            )
            self._active_job_id = None
        if not result.segments:
            self.log_panel.append_log(
                "WARN",
                "Transcription finished, but no spoken segments were detected.",
            )
        self._refresh_all_page_views()

    def _on_transcription_failed(self, error_message: str) -> None:
        self.pipeline_tracker.set_stage("transcript", 0, "Error")
        self.error_banner.show_error(f"Transcription failed: {error_message}")
        if self._active_job_id is not None:
            self._repo.finish_job(self._active_job_id, "failed", 0, error_message)
            self._active_job_id = None
        self._refresh_dashboard_data()
        QMessageBox.warning(
            self,
            "Transcription Failed",
            f"Could not transcribe the video audio:\n\n{error_message}",
        )

    def _on_transcription_finished(self) -> None:
        self.settings_panel.set_transcribing(False)
        self._scheduler.release_slot("transcribe", "active_transcribe")
        self._metrics_tracker.finish_stage("Transcription idle")
        self._refresh_dashboard_data()
        safe_release_gpu_and_ram(force_gc=True, allow_gpu_purge=True)
        self._transcribe_worker = None

    def start_translation(self) -> None:
        """Translate all segments to natural conversational Khmer via Gemini API."""
        segments = self.segments_panel.segments()
        if not segments:
            message = "Please transcribe a video or import an SRT file before translating."
            self.log_panel.append_log("WARN", message)
            QMessageBox.information(self, "No Segments", message)
            return

        if self._transcribe_worker is not None and self._transcribe_worker.isRunning():
            self.log_panel.append_log("WARN", "Wait for transcription to finish before translating.")
            return

        if self._translate_worker is not None and self._translate_worker.isRunning():
            self.log_panel.append_log("WARN", "Translation is already running.")
            return

        self.settings_panel.save_gemini_settings()
        settings = self.settings_panel.current_settings()
        if settings.translation_provider != "ollama" and not settings.gemini_api_key.strip():
            message = (
                "Gemini API key is missing. Please enter your Gemini API key in Settings."
            )
            self.log_panel.append_log("ERROR", message)
            self.log_panel.set_progress(0, "Gemini API key missing")
            QMessageBox.warning(self, "Gemini API Key Missing", message)
            return

        self.settings_panel.set_translating(True)
        self.log_panel.set_progress(2, "Starting Khmer translation...")
        if self._active_project_id is not None:
            self._active_job_id = self._repo.start_job(
                self._active_project_id,
                "translate",
                f"Translating {len(segments)} segment(s) via {settings.translation_provider}/{settings.gemini_model}",
            )

        glossary = self._repo.list_glossary_entries(
            project_id=self._active_project_id,
            include_global=True,
        )
        worker = TranslateWorker(
            segments=segments,
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            source_language=settings.source_language,
            provider_id=settings.translation_provider,
            base_url=settings.translation_base_url,
            target_chunk_chars=settings.translation_chunk_chars,
            max_chunk_chars=settings.translation_max_chunk_chars,
            concurrent_requests=settings.translation_concurrent_requests,
            context_sentences=settings.translation_context_sentences,
            timeout_seconds=settings.translation_timeout_seconds,
            rate_limit_rpm=settings.translation_rate_limit_rpm,
            cache_enabled=settings.translation_cache_enabled,
            glossary=glossary,
            repo=self._repo,
            parent=self,
        )
        self._translate_worker = worker
        self._metrics_tracker.start_stage(
            f"Translate ({settings.translation_provider})",
            "Translating to Khmer",
            len(segments),
        )
        self.dashboard_page.update_pipeline_metrics(self._metrics_tracker.snapshot())
        self.error_banner.clear()
        self.pipeline_tracker.set_stage("translation", 5, "Running...")
        worker.progress_changed.connect(self.log_panel.set_progress)
        worker.progress_changed.connect(
            lambda pct, _msg: self.pipeline_tracker.set_stage("translation", pct, f"{pct}%")
        )
        worker.log_message.connect(self.log_panel.append_log)
        worker.batch_updated.connect(self._on_translation_batch_updated)
        worker.translation_succeeded.connect(self._on_translation_succeeded)
        worker.translation_failed.connect(self._on_translation_failed)
        worker.finished.connect(self._on_translation_finished)
        self._track_worker(worker)
        worker.start()

    def _on_translation_batch_updated(self, batch) -> None:
        self.segments_panel.update_segments_batch(batch)
        if self._active_project_id is not None:
            self._repo.upsert_segments(self._active_project_id, batch)
        all_segs = self.segments_panel.segments()
        done_cnt = sum(1 for s in all_segs if s.khmer_text.strip())
        self._metrics_tracker.update_progress(done_cnt, total_units=len(all_segs))
        self._refresh_all_page_views()

    def _on_translation_succeeded(self, result: TranslationResult) -> None:
        if result.segments:
            self.segments_panel.update_segments_batch(result.segments)
            if self._active_project_id is not None:
                self._repo.upsert_segments(self._active_project_id, result.segments)
                self._repo.update_checkpoint(
                    self._active_project_id,
                    status="translated" if result.failed_count == 0 else "translated_partial",
                    last_completed_stage="translate",
                )
        if self._active_job_id is not None:
            self._repo.finish_job(
                self._active_job_id,
                "completed" if result.failed_count == 0 else "completed_with_errors",
                100,
                f"Translated {result.translated_count}, failed {result.failed_count}",
            )
            self._active_job_id = None
        state_msg = (
            f"Done ({result.translated_count})"
            if result.failed_count == 0
            else f"{result.translated_count} OK / {result.failed_count} Err"
        )
        self.pipeline_tracker.set_stage("translation", 100, state_msg)
        self._refresh_all_page_views()
        if result.failed_count > 0:
            error_preview = "\n".join(result.errors[:3])
            self.error_banner.show_error(f"Translation finished with {result.failed_count} failed segment(s).")
            QMessageBox.warning(
                self,
                "Translation Completed with Errors",
                (
                    f"Translated {result.translated_count} segment(s), "
                    f"but {result.failed_count} failed:\n\n{error_preview}"
                ),
            )

    def _on_translation_failed(self, error_message: str) -> None:
        self.pipeline_tracker.set_stage("translation", 0, "Error")
        self.error_banner.show_error(f"Translation failed: {error_message}")
        if self._active_job_id is not None:
            self._repo.finish_job(self._active_job_id, "failed", 0, error_message)
            self._active_job_id = None
        self._refresh_dashboard_data()
        QMessageBox.warning(
            self,
            "Translation Failed",
            f"Could not translate segments to Khmer:\n\n{error_message}",
        )

    def _on_translation_finished(self) -> None:
        self.settings_panel.set_translating(False)
        self._metrics_tracker.finish_stage("Translation idle")
        self._refresh_dashboard_data()
        self._translate_worker = None

    def _has_busy_pipeline_worker(self) -> bool:
        return any(
            w is not None and w.isRunning()
            for w in (
                self._probe_worker,
                self._extract_worker,
                self._transcribe_worker,
                self._translate_worker,
                self._tts_worker,
                self._export_worker,
                self._doc_worker,
                self._story_worker,
                self._download_worker,
            )
        )

    def _stop_tts_preview(self) -> None:
        self._tts_preview_player.stop()
        self._tts_preview_player.setSource(QUrl())
        self._preview_playing_index = None
        self.segments_panel.set_preview_playing_index(None)

    def toggle_segment_audio_preview(self, segment_index: int) -> None:
        """Play or stop the generated Khmer voice clip for a specific segment row."""
        if self._preview_playing_index == segment_index:
            self._stop_tts_preview()
            return

        seg = next(
            (s for s in self.segments_panel.segments() if s.index == segment_index),
            None,
        )
        if seg is None or not seg.audio_path or not Path(seg.audio_path).is_file():
            self.log_panel.append_log(
                "WARN",
                f"No generated audio file found for segment #{segment_index}.",
            )
            return

        self.video_preview.media_player.pause()
        self._tts_preview_player.stop()
        self._preview_playing_index = segment_index
        self.segments_panel.set_preview_playing_index(segment_index)
        self._tts_preview_player.setSource(QUrl.fromLocalFile(seg.audio_path))
        self._tts_preview_player.play()
        self.log_panel.append_log(
            "INFO",
            f"Previewing Khmer voice for segment #{segment_index} ({seg.speed_factor:.2f}x).",
        )

    def _on_tts_preview_state_changed(self, state: QMediaPlayer.PlaybackState) -> None:
        if state == QMediaPlayer.PlaybackState.StoppedState and self._preview_playing_index is not None:
            self._preview_playing_index = None
            self.segments_panel.set_preview_playing_index(None)

    def _save_project_voice_settings(self) -> None:
        """Persist active Khmer TTS voice & acoustic settings onto the SQLite project."""
        if self._active_project_id is None:
            return
        settings = self.settings_panel.current_settings()
        self._repo.update_project_settings(
            self._active_project_id,
            {
                "tts_provider": settings.tts_provider,
                "khmer_voice": settings.khmer_voice,
                "tts_speed_rate": round(self.khmer_voice_page.speed_spin.value(), 2),
                "tts_volume_percent": self.khmer_voice_page.volume_spin.value(),
                "tts_pitch_hz": self.khmer_voice_page.pitch_spin.value(),
                "tts_cache_enabled": settings.tts_cache_enabled,
            },
        )

    def preview_tts_voice(self, sample_text: str) -> None:
        """Synthesize and play a Khmer voice preview sample off the UI thread."""
        if not discover_ffmpeg_binaries()[0]:
            QMessageBox.warning(
                self, "FFmpeg Missing", "Install FFmpeg to preview synthesized Khmer voice."
            )
            return
        if self._voice_preview_worker is not None and self._voice_preview_worker.isRunning():
            return

        settings = self.settings_panel.current_settings()
        out_dir = self._temp_manager.base_dir / "voice_preview"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_wav = out_dir / "sample_preview.wav"

        self.khmer_voice_page.preview_voice_btn.setEnabled(False)
        self.khmer_voice_page.preview_voice_btn.setText("Previewing...")
        worker = VoicePreviewWorker(
            sample_text=sample_text,
            output_wav_path=str(out_wav),
            provider=settings.tts_provider,
            voice_label=settings.khmer_voice,
            gemini_api_key=settings.gemini_api_key,
            speed_rate=self.khmer_voice_page.speed_spin.value(),
            volume_percent=self.khmer_voice_page.volume_spin.value(),
            pitch_hz=self.khmer_voice_page.pitch_spin.value(),
            parent=self,
        )
        self._voice_preview_worker = worker
        worker.log_message.connect(self.log_panel.append_log)
        worker.preview_ready.connect(self._play_preview_wav)
        worker.preview_failed.connect(
            lambda msg: QMessageBox.warning(self, "Voice Preview Failed", msg)
        )
        worker.finished.connect(self._on_voice_preview_finished)
        self._track_worker(worker)
        worker.start()

    def _play_preview_wav(self, wav_path: str) -> None:
        self.video_preview.media_player.pause()
        self._tts_preview_player.stop()
        self._tts_preview_player.setSource(QUrl.fromLocalFile(wav_path))
        self._tts_preview_player.play()
        self.log_panel.append_log("INFO", f"Playing voice preview: '{Path(wav_path).name}'.")

    def _on_voice_preview_finished(self) -> None:
        self.khmer_voice_page.preview_voice_btn.setEnabled(True)
        self.khmer_voice_page.preview_voice_btn.setText("Preview Voice")
        self._voice_preview_worker = None

    def apply_manual_segment_timing(
        self, segment_index: int, new_start: float, new_end: float, manual_speed: float
    ) -> None:
        """Apply manual start/end timing and bounded speed correction to a segment clip."""
        segments = self.segments_panel.segments()
        target = next((s for s in segments if s.index == segment_index), None)
        if target is None:
            return

        target.start_seconds = round(max(0.0, float(new_start)), 3)
        target.end_seconds = round(max(target.start_seconds + 0.2, float(new_end)), 3)

        if target.audio_path and discover_ffmpeg_binaries()[0]:
            settings = self.settings_panel.current_settings()
            cfg = TTSProviderConfig(
                provider_id=resolve_tts_provider_id(settings.tts_provider),
                voice_id=settings.khmer_voice,
                api_key=settings.gemini_api_key,
                volume_percent=self.khmer_voice_page.volume_spin.value(),
                sample_rate=44100,
                channels=1,
            )
            mgr = SegmentAudioManager(config=cfg)
            out_dir = str(Path(target.audio_path).parent)
            try:
                target = mgr.retime_segment_audio(
                    target,
                    output_dir=out_dir,
                    manual_speed=manual_speed,
                    volume_percent=self.khmer_voice_page.volume_spin.value(),
                )
            except Exception as exc:
                self.log_panel.append_log("ERROR", f"Manual timing adjustment failed: {exc}")
                QMessageBox.warning(self, "Manual Timing Failed", str(exc))
                return

        self.segments_panel.update_segment_item(target)
        self._sync_active_project_segments()
        self._refresh_all_page_views()
        self.log_panel.append_log(
            "INFO",
            (
                f"Updated timing for segment #{segment_index}: "
                f"{target.start_seconds:.2f}s->{target.end_seconds:.2f}s "
                f"({target.speed_factor:.2f}x, {target.status.value})."
            ),
        )

    def start_tts_generation(
        self,
        *,
        mode: str = "all",
        selected_indices: list[int] | None = None,
    ) -> None:
        """Generate and duration-fit Khmer TTS clips for all, selected, failed, or missing segments."""
        segments = self.segments_panel.segments()
        if not segments:
            message = "Please transcribe or import segments before generating Khmer voice."
            self.log_panel.append_log("WARN", message)
            QMessageBox.information(self, "No Segments", message)
            return

        if self._has_busy_pipeline_worker():
            self.log_panel.append_log("WARN", "Another background task is currently running.")
            return

        if not discover_ffmpeg_binaries()[0]:
            message = (
                "FFmpeg is missing or not found on PATH. "
                "Install FFmpeg to normalize and fit TTS audio clips."
            )
            self.log_panel.append_log("ERROR", message)
            self.log_panel.set_progress(0, "FFmpeg missing")
            QMessageBox.warning(self, "FFmpeg Missing", message)
            return

        settings = self.settings_panel.current_settings()
        if settings.tts_provider == "Gemini TTS" and not settings.gemini_api_key.strip():
            message = "Gemini TTS requires a Gemini API key in Settings."
            self.log_panel.append_log("ERROR", message)
            QMessageBox.warning(self, "Gemini API Key Missing", message)
            return

        try:
            provider = create_tts_provider(
                TTSProviderConfig(
                    provider_id=resolve_tts_provider_id(settings.tts_provider),
                    voice_id=settings.khmer_voice,
                    api_key=settings.gemini_api_key,
                )
            )
            provider.verify_khmer_support(settings.khmer_voice)
        except Exception as exc:
            self.log_panel.append_log("ERROR", str(exc))
            QMessageBox.warning(self, "Unsupported Khmer Voice", str(exc))
            return

        self._save_project_voice_settings()
        self._stop_tts_preview()
        tts_output_dir = ""
        if self._active_project_id is not None:
            proj = self._repo.get_project(self._active_project_id)
            if proj is not None and proj.workspace_dir:
                tts_path = Path(proj.workspace_dir) / "tts"
                tts_path.mkdir(parents=True, exist_ok=True)
                tts_output_dir = str(tts_path)

        if not tts_output_dir:
            if self._tts_temp_dir is not None:
                self._tts_temp_dir.cleanup()
            self._tts_temp_dir = tempfile.TemporaryDirectory(prefix="vts_tts_")
            tts_output_dir = self._tts_temp_dir.name

        self.settings_panel.set_synthesizing(True)
        self.log_panel.set_progress(2, f"Starting Khmer TTS ({mode})...")
        if self._active_project_id is not None:
            self._active_job_id = self._repo.start_job(
                self._active_project_id,
                "tts",
                f"Generating Khmer TTS ({settings.tts_provider}, mode={mode})",
            )

        worker = TTSWorker(
            segments=segments,
            output_dir=tts_output_dir,
            provider=settings.tts_provider,
            voice_label=settings.khmer_voice,
            gemini_api_key=settings.gemini_api_key,
            mode=mode,
            selected_indices=set(selected_indices or ()),
            speed_rate=self.khmer_voice_page.speed_spin.value(),
            volume_percent=self.khmer_voice_page.volume_spin.value(),
            pitch_hz=self.khmer_voice_page.pitch_spin.value(),
            max_workers=settings.tts_max_workers,
            concurrent_requests=settings.tts_concurrent_requests,
            batch_size=settings.tts_batch_size,
            sample_rate=44100,
            channels=1,
            cache_enabled=settings.tts_cache_enabled,
            repo=self._repo,
            project_id=self._active_project_id,
            parent=self,
        )
        self._tts_worker = worker
        self._metrics_tracker.start_stage(
            f"TTS ({settings.tts_provider})",
            "Generating Khmer voice",
            len(segments),
        )
        self.dashboard_page.update_pipeline_metrics(self._metrics_tracker.snapshot())
        self.error_banner.clear()
        self.pipeline_tracker.set_stage("tts", 5, "Running...")
        worker.progress_changed.connect(self.log_panel.set_progress)
        worker.progress_changed.connect(
            lambda pct, _msg: self.pipeline_tracker.set_stage("tts", pct, f"{pct}%")
        )
        worker.log_message.connect(self.log_panel.append_log)
        worker.segment_updated.connect(self._on_tts_segment_metric)
        worker.tts_succeeded.connect(self._on_tts_succeeded)
        worker.tts_failed.connect(self._on_tts_failed)
        worker.finished.connect(self._on_tts_finished)
        self._track_worker(worker)
        worker.start()

    def _on_tts_segment_metric(self, seg) -> None:
        self.segments_panel.update_segment_item(seg)
        cur = self._metrics_tracker.snapshot().completed_segments + 1
        snap = self._metrics_tracker.update_progress(cur)
        self.dashboard_page.update_pipeline_metrics(snap)

    def _on_tts_succeeded(self, result: TTSBatchResult) -> None:
        if result.segments:
            self.segments_panel.update_segments_batch(result.segments)
            if self._active_project_id is not None:
                self._repo.upsert_segments(self._active_project_id, result.segments)
                self._repo.update_checkpoint(
                    self._active_project_id,
                    status="synthesized",
                    last_completed_stage="tts",
                    checkpoint_updates={"tts_dir": result.output_dir},
                )
        if self._active_job_id is not None:
            self._repo.finish_job(
                self._active_job_id,
                "completed",
                100,
                f"OK={result.ok_count}, overflow={result.overflow_count}, error={result.error_count}",
            )
            self._active_job_id = None
        self.pipeline_tracker.set_stage(
            "tts", 100, f"{result.ok_count} OK / {result.overflow_count} Ovf"
        )
        self._refresh_all_page_views()

    def _on_tts_failed(self, error_message: str) -> None:
        self.pipeline_tracker.set_stage("tts", 0, "Error")
        self.error_banner.show_error(f"TTS failed: {error_message}")
        if self._active_job_id is not None:
            self._repo.finish_job(self._active_job_id, "failed", 0, error_message)
            self._active_job_id = None
        self._refresh_dashboard_data()
        QMessageBox.warning(
            self,
            "TTS Generation Failed",
            f"Could not generate Khmer voice audio:\n\n{error_message}",
        )

    def _on_tts_finished(self) -> None:
        self.settings_panel.set_synthesizing(False)
        self._metrics_tracker.finish_stage("TTS idle")
        self._refresh_dashboard_data()
        safe_release_gpu_and_ram(force_gc=True, allow_gpu_purge=False)
        self._tts_worker = None

    def open_export_video_dialog(self) -> None:
        """Prompt the user where to save the final dubbed MP4 video."""
        if self._current_video is None:
            QMessageBox.information(
                self,
                "No Video Imported",
                "Please import a video before exporting a dubbed MP4.",
            )
            return

        src_path = Path(self._current_video.file_path)
        default_out = str(src_path.with_name(f"{src_path.stem}_khmer_dubbed.mp4"))
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Dubbed MP4",
            default_out,
            MP4_FILE_FILTER,
        )
        if file_path:
            self.export_dubbed_video(file_path)

    def _on_video_edit_options_changed(self, options: VideoEditOptions) -> None:
        """Apply subtitle style to preview and save non-destructive edits per project."""
        self.video_preview.apply_subtitle_style(
            placement=options.subtitle_placement,
            font_size=options.subtitle_font_size,
            text_color=options.subtitle_color,
            bg_color=options.subtitle_bg_color,
            bg_opacity=options.subtitle_bg_opacity,
        )
        if self._active_project_id is not None:
            self._repo.update_project_settings(
                self._active_project_id, {"video_edit": options.to_dict()}
            )
        segments = self.segments_panel.segments()
        has_tts = any(s.audio_path and Path(s.audio_path).is_file() for s in segments)
        self.video_editor_page.update_state(
            video=self._current_video,
            has_tts=has_tts,
            speed=options.playback_speed,
            mute_orig=options.mute_original,
            orig_vol=options.original_volume,
            dub_vol=options.dub_volume,
            burn_subs=options.burn_subtitles,
            segments=segments,
        )

    def render_preview_video(self) -> None:
        """Export a fast preview-quality MP4 into project workspace for rapid review."""
        if self._current_video is None:
            return
        if self._active_project_id is not None:
            proj = self._repo.get_project(self._active_project_id)
            out_dir = Path(proj.workspace_dir) if proj and proj.workspace_dir else self._temp_manager.base_dir
        else:
            out_dir = self._temp_manager.base_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        preview_mp4 = out_dir / "preview_render.mp4"
        self.export_dubbed_video(str(preview_mp4), force_preview_quality=True)

    def export_dubbed_video(
        self, output_mp4_path: str, *, force_preview_quality: bool = False
    ) -> None:
        """Mix original + dubbed Khmer audio and export MP4 in a background QThread."""
        if self._current_video is None:
            message = "Please import a video before exporting."
            self.log_panel.append_log("WARN", message)
            QMessageBox.information(self, "No Video Imported", message)
            return

        if self._has_busy_pipeline_worker():
            self.log_panel.append_log("WARN", "Another background task is currently running.")
            return

        if not discover_ffmpeg_binaries()[0]:
            message = (
                "FFmpeg is missing or not found on PATH. "
                "Install FFmpeg to export the dubbed MP4."
            )
            self.log_panel.append_log("ERROR", message)
            QMessageBox.warning(self, "FFmpeg Missing", message)
            return

        segments = self.segments_panel.segments()
        edit_opts = self.video_editor_page.current_options()
        has_tts = any(s.audio_path and Path(s.audio_path).is_file() for s in segments)
        has_bgm = bool(edit_opts.bgm_path and Path(edit_opts.bgm_path).is_file())
        if not force_preview_quality and not has_tts and not has_bgm:
            message = "No generated Khmer voice clips found. Click 'Generate Khmer Voice' first."
            self.log_panel.append_log("ERROR", message)
            QMessageBox.warning(self, "No Dubbed Audio", message)
            return

        self._stop_tts_preview()
        settings = self.settings_panel.current_settings()
        if not force_preview_quality and has_tts:
            try:
                validate_job_configuration(
                    "export",
                    settings,
                    video_path=self._current_video.file_path,
                    has_tts_audio=True,
                    check_ffmpeg=False,
                )
            except ConfigurationError as exc:
                self.log_panel.append_log("ERROR", str(exc))
                QMessageBox.warning(self, "Invalid Configuration", str(exc))
                return

        self.settings_panel.set_exporting(True)
        mode_tag = "preview" if force_preview_quality else edit_opts.quality_mode
        self.log_panel.set_progress(5, f"Starting {mode_tag} MP4 render...")
        if self._active_project_id is not None:
            self._active_job_id = self._repo.start_job(
                self._active_project_id,
                "export",
                f"Exporting {mode_tag} MP4 to '{Path(output_mp4_path).name}'",
            )

        # Merge SettingsPanel shared fields cleanly with VideoEditorPage geometry/style/audio fields
        merged_opts = VideoEditOptions(
            playback_speed=(
                settings.playback_speed
                if abs(settings.playback_speed - 1.0) > 0.001
                else edit_opts.playback_speed
            ),
            trim_start_seconds=settings.trim_start_seconds or edit_opts.trim_start_seconds,
            trim_end_seconds=settings.trim_end_seconds or edit_opts.trim_end_seconds,
            crop_x=edit_opts.crop_x,
            crop_y=edit_opts.crop_y,
            crop_width=edit_opts.crop_width,
            crop_height=edit_opts.crop_height,
            resolution_preset=edit_opts.resolution_preset,
            quality_mode="preview" if force_preview_quality else edit_opts.quality_mode,
            burn_subtitles=settings.burn_subtitles or edit_opts.burn_subtitles,
            subtitle_placement=edit_opts.subtitle_placement,
            subtitle_font_size=edit_opts.subtitle_font_size,
            subtitle_color=edit_opts.subtitle_color,
            subtitle_bg_color=edit_opts.subtitle_bg_color,
            subtitle_bg_opacity=edit_opts.subtitle_bg_opacity,
            subtitle_margin_v=edit_opts.subtitle_margin_v,
            original_volume=(
                settings.original_audio_volume
                if settings.original_audio_volume != 15
                else edit_opts.original_volume
            ),
            dub_volume=(
                settings.dub_audio_volume
                if settings.dub_audio_volume != 100
                else edit_opts.dub_volume
            ),
            mute_original=settings.mute_original_audio or edit_opts.mute_original,
            mute_dub=edit_opts.mute_dub,
            dub_sync_offset_seconds=edit_opts.dub_sync_offset_seconds,
            audio_fade_in_seconds=edit_opts.audio_fade_in_seconds,
            audio_fade_out_seconds=edit_opts.audio_fade_out_seconds,
            bgm_path=edit_opts.bgm_path,
            bgm_volume=edit_opts.bgm_volume,
            bgm_loop=edit_opts.bgm_loop,
            normalize_audio=settings.normalize_audio or edit_opts.normalize_audio,
        )

        uses_edit_pipeline = (
            abs(merged_opts.playback_speed - 1.0) > 0.001
            or merged_opts.trim_start_seconds is not None
            or merged_opts.trim_end_seconds is not None
            or merged_opts.crop_width > 0
            or merged_opts.resolution_preset != "Source (Keep Original)"
            or merged_opts.quality_mode == "preview"
            or merged_opts.normalize_audio
            or merged_opts.audio_fade_in_seconds > 0.0
            or merged_opts.audio_fade_out_seconds > 0.0
            or bool(merged_opts.bgm_path)
            or abs(merged_opts.dub_sync_offset_seconds) > 0.001
            or merged_opts.mute_dub
            or (
                merged_opts.burn_subtitles
                and (
                    merged_opts.subtitle_placement != "Bottom"
                    or merged_opts.subtitle_font_size != 24
                    or merged_opts.subtitle_color != "#FFFFFF"
                )
            )
        )
        if uses_edit_pipeline:
            worker: ExportVideoWorker | EditExportWorker = EditExportWorker(
                video_path=self._current_video.file_path,
                segments=segments,
                output_mp4_path=output_mp4_path,
                options=merged_opts,
                parent=self,
            )
        else:
            worker = ExportVideoWorker(
                video_path=self._current_video.file_path,
                segments=segments,
                output_mp4_path=output_mp4_path,
                original_volume=merged_opts.original_volume,
                dub_volume=merged_opts.dub_volume,
                mute_original=merged_opts.mute_original,
                burn_subtitles=merged_opts.burn_subtitles,
                parent=self,
            )

        self._export_worker = worker
        self.error_banner.clear()
        self.pipeline_tracker.set_stage("rendering", 5, "Running...")
        worker.progress_changed.connect(self.log_panel.set_progress)
        worker.progress_changed.connect(
            lambda pct, _msg: self.pipeline_tracker.set_stage("rendering", pct, f"{pct}%")
        )
        worker.log_message.connect(self.log_panel.append_log)
        worker.export_succeeded.connect(self._on_export_succeeded)
        worker.export_failed.connect(self._on_export_failed)
        worker.finished.connect(self._on_export_finished)
        self._track_worker(worker)
        worker.start()

    def _on_export_succeeded(self, result: ExportResult) -> None:
        self.pipeline_tracker.set_stage("rendering", 100, "Done")
        if self._active_project_id is not None:
            self._repo.update_checkpoint(
                self._active_project_id,
                status="exported",
                last_completed_stage="export",
                checkpoint_updates={"output_mp4_path": result.output_path},
            )
        if self._active_job_id is not None:
            self._repo.finish_job(
                self._active_job_id,
                "completed",
                100,
                f"Exported {Path(result.output_path).name}",
            )
            self._active_job_id = None
        self.media_library_page.refresh()
        self._refresh_dashboard_data()
        QMessageBox.information(
            self,
            "Export Complete",
            f"Dubbed MP4 saved successfully:\n\n{result.output_path}",
        )

    def start_final_render(self, template_config: RenderJobConfig | None = None) -> None:
        """Validate inputs and render the final MP4 with NVENC/libx264 & strict output checks."""
        if self._has_busy_pipeline_worker():
            self.log_panel.append_log("WARN", "Another background task is currently running.")
            return

        segments = self.segments_panel.segments()
        cfg = self.video_editor_page.build_render_job_config(segments)
        if template_config is not None:
            if template_config.video_path:
                cfg.video_path = template_config.video_path
            if template_config.output_directory:
                cfg.output_directory = template_config.output_directory
            if template_config.output_filename:
                cfg.output_filename = template_config.output_filename

        if not cfg.video_path or not Path(cfg.video_path).is_file():
            msg = "Select a valid original video file before starting final MP4 rendering."
            self.log_panel.append_log("WARN", msg)
            QMessageBox.warning(self, "Original Video Missing", msg)
            return

        if not discover_ffmpeg_binaries()[0]:
            msg = "FFmpeg is missing or not found on PATH."
            self.log_panel.append_log("ERROR", msg)
            QMessageBox.warning(self, "FFmpeg Missing", msg)
            return

        slot_ok, slot_reason = self._scheduler.acquire_slot(
            "render", "active_render", telemetry=self._last_telemetry
        )
        if not slot_ok:
            self.log_panel.append_log("WARN", slot_reason)
            QMessageBox.warning(self, "Resource Limit Reached", slot_reason)
            return

        self._stop_tts_preview()
        self.video_editor_page.set_rendering_busy(True)
        self.settings_panel.set_exporting(True)
        self._metrics_tracker.start_stage(
            f"Render: {cfg.output_filename}",
            f"Rendering ({cfg.encoder})",
            100,
        )
        self.dashboard_page.update_pipeline_metrics(self._metrics_tracker.snapshot())
        self.error_banner.clear()
        self.log_panel.set_progress(2, "Starting final MP4 render...")
        self.pipeline_tracker.set_stage("rendering", 4, "Preparing...")

        if self._active_project_id is not None:
            self._active_job_id = self._repo.start_job(
                self._active_project_id,
                "final_render",
                f"Rendering MP4 ({cfg.encoder}, sub={cfg.subtitle_mode})",
            )

        worker = FinalRenderWorker(
            cfg,
            repo=self._repo,
            project_id=self._active_project_id,
            parent=self,
        )
        self._export_worker = worker
        worker.progress_changed.connect(self.log_panel.set_progress)
        worker.progress_changed.connect(
            lambda pct, _msg: self.pipeline_tracker.set_stage("rendering", pct, f"{pct}%")
        )
        worker.log_message.connect(self.log_panel.append_log)
        worker.render_succeeded.connect(self._on_final_render_succeeded)
        worker.render_failed.connect(self._on_export_failed)
        worker.finished.connect(self._on_export_finished)
        self._track_worker(worker)
        worker.start()

    def _on_final_render_succeeded(self, result: FinalRenderResult) -> None:
        self.pipeline_tracker.set_stage("rendering", 100, f"Verified ({result.encoder_used})")
        if self._active_project_id is not None:
            self._repo.update_checkpoint(
                self._active_project_id,
                status="exported",
                last_completed_stage="export",
                checkpoint_updates={"output_mp4_path": result.output_path},
            )
        if self._active_job_id is not None:
            self._repo.finish_job(
                self._active_job_id,
                "completed",
                100,
                f"Validated {Path(result.output_path).name} ({result.encoder_used})",
            )
            self._active_job_id = None
        self.video_editor_page.set_export_history(self._repo.list_export_history(limit=30))
        self.media_library_page.refresh()
        self._refresh_dashboard_data()
        QMessageBox.information(
            self,
            "Final Render Validated",
            (
                f"MP4 rendered & validated:\n{result.output_path}\n\n"
                f"Encoder: {result.encoder_used} | {result.resolution} @ {result.fps:g} fps\n"
                f"Duration: {result.duration_seconds:.2f}s | {result.validation.summary}"
            ),
        )

    def _on_export_failed(self, error_message: str) -> None:
        self.pipeline_tracker.set_stage("rendering", 0, "Error")
        self.error_banner.show_error(f"Export failed: {error_message}")
        if self._active_job_id is not None:
            self._repo.finish_job(self._active_job_id, "failed", 0, error_message)
            self._active_job_id = None
        self._refresh_dashboard_data()
        QMessageBox.warning(
            self,
            "Export Failed",
            f"Could not export dubbed MP4:\n\n{error_message}",
        )

    def _on_export_finished(self) -> None:
        self.settings_panel.set_exporting(False)
        self.video_editor_page.set_rendering_busy(False)
        self._scheduler.release_slot("render", "active_render")
        self._metrics_tracker.finish_stage("Render idle")
        self._refresh_dashboard_data()
        safe_release_gpu_and_ram(force_gc=True, allow_gpu_purge=False)
        self._export_worker = None

    def open_import_srt_dialog(self) -> None:
        """Prompt the user for an .srt file and populate the segments table."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import SRT Subtitles",
            "",
            SRT_FILE_FILTER,
        )
        if file_path:
            self.import_srt(file_path)

    def import_srt(self, file_path: str) -> None:
        """Load segments from an SRT file into the Segments table."""
        try:
            segments = import_srt_file(file_path)
            self.segments_panel.set_segments(segments)
            self.log_panel.append_log(
                "INFO",
                f"Imported {len(segments)} segment(s) from '{Path(file_path).name}'.",
            )
        except Exception as exc:
            self.log_panel.append_log("ERROR", f"SRT import failed: {exc}")
            QMessageBox.warning(
                self,
                "Import SRT Failed",
                f"Could not import SRT file:\n\n{exc}",
            )

    def open_export_srt_dialog(self) -> None:
        """Prompt the user where to save the current segments as an .srt file."""
        current_segments = self.segments_panel.segments()
        if not current_segments:
            QMessageBox.information(
                self,
                "Export SRT",
                "There are no segments to export.",
            )
            return

        default_name = "subtitles.srt"
        if self._current_video is not None:
            default_name = str(Path(self._current_video.file_path).with_suffix(".srt"))

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export SRT Subtitles",
            default_name,
            SRT_FILE_FILTER,
        )
        if file_path:
            self.export_srt(file_path)

    def export_srt(self, file_path: str, prefer_khmer: bool = False) -> None:
        """Export current segments to an SRT file on disk."""
        try:
            current_segments = self.segments_panel.segments()
            export_srt_file(current_segments, file_path, prefer_khmer=prefer_khmer)
            self.log_panel.append_log(
                "INFO",
                f"Exported {len(current_segments)} segment(s) to '{file_path}'.",
            )
        except Exception as exc:
            self.log_panel.append_log("ERROR", f"SRT export failed: {exc}")
            QMessageBox.warning(
                self,
                "Export SRT Failed",
                f"Could not export SRT file:\n\n{exc}",
            )

    def open_export_khmer_srt_dialog(self) -> None:
        """Prompt user where to save Khmer translated subtitles as .srt."""
        current_segments = self.segments_panel.segments()
        if not current_segments:
            QMessageBox.information(self, "Export Khmer SRT", "There are no segments to export.")
            return
        default_name = "khmer_subtitles.srt"
        if self._current_video is not None:
            src = Path(self._current_video.file_path)
            default_name = str(src.with_name(f"{src.stem}_khmer.srt"))
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Khmer SRT Subtitles",
            default_name,
            SRT_FILE_FILTER,
        )
        if file_path:
            self.export_srt(file_path, prefer_khmer=True)

    def open_import_subtitles_dialog(self) -> None:
        """Import UTF-8 SRT, VTT, or internal JSON subtitles."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Subtitles (SRT / VTT / JSON)",
            "",
            SUBTITLE_ALL_FILTER,
        )
        if file_path:
            self.import_subtitles(file_path)

    def import_subtitles(self, file_path: str) -> None:
        """Parse and load `.srt`, `.vtt`, or `.json` subtitles into the workspace."""
        try:
            segments = import_subtitles_file(file_path)
            self.segments_panel.set_segments(segments)
            self._sync_active_project_segments()
            self._refresh_all_page_views()
            self.log_panel.append_log(
                "INFO",
                f"Imported {len(segments)} subtitle cue(s) from '{Path(file_path).name}'.",
            )
        except Exception as exc:
            self.log_panel.append_log("ERROR", f"Subtitle import failed: {exc}")
            QMessageBox.warning(
                self, "Import Subtitles Failed", f"Could not import subtitle file:\n\n{exc}"
            )

    def open_export_subtitles_dialog(self) -> None:
        """Export Khmer subtitles in SRT, WebVTT (.vtt), or internal JSON (.json)."""
        current_segments = self.segments_panel.segments()
        if not current_segments:
            QMessageBox.information(self, "Export Subtitles", "There are no subtitle cues to export.")
            return
        default_name = "khmer_subtitles.srt"
        if self._current_video is not None:
            src = Path(self._current_video.file_path)
            default_name = str(src.with_name(f"{src.stem}_khmer.srt"))
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Khmer Subtitles (SRT / VTT / JSON)",
            default_name,
            SUBTITLE_ALL_FILTER,
        )
        if file_path:
            self.export_subtitles(file_path, prefer_khmer=True)

    def export_subtitles(self, file_path: str, prefer_khmer: bool = True) -> None:
        """Export current subtitle cues to UTF-8 SRT, VTT, or JSON."""
        try:
            current_segments = self.segments_panel.segments()
            export_subtitles_file(
                current_segments,
                file_path,
                prefer_khmer=prefer_khmer,
                max_chars_per_line=self.subtitle_page.wrap_limit_spin.value(),
            )
            self.log_panel.append_log(
                "INFO",
                f"Exported {len(current_segments)} subtitle cue(s) to '{file_path}'.",
            )
        except Exception as exc:
            self.log_panel.append_log("ERROR", f"Subtitle export failed: {exc}")
            QMessageBox.warning(
                self, "Export Subtitles Failed", f"Could not export subtitle file:\n\n{exc}"
            )

    def open_export_transcript_txt_dialog(self) -> None:
        """Prompt where to save the transcript as a plain UTF-8 .txt file."""
        current_segments = self.segments_panel.segments()
        if not current_segments:
            QMessageBox.information(self, "Export Transcript TXT", "There are no segments to export.")
            return
        default_name = "transcript.txt"
        if self._current_video is not None:
            default_name = str(Path(self._current_video.file_path).with_suffix(".txt"))
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Transcript (TXT)",
            default_name,
            TXT_FILE_FILTER,
        )
        if file_path:
            self.export_transcript_to_txt(file_path)

    def export_transcript_to_txt(self, file_path: str) -> None:
        """Write current segments to a UTF-8 TXT file."""
        try:
            current_segments = self.segments_panel.segments()
            export_transcript_txt(current_segments, file_path)
            self.log_panel.append_log(
                "INFO", f"Exported {len(current_segments)} segment(s) to '{file_path}'."
            )
        except Exception as exc:
            self.log_panel.append_log("ERROR", f"TXT export failed: {exc}")
            QMessageBox.warning(self, "Export TXT Failed", f"Could not export TXT file:\n\n{exc}")

    def open_export_transcript_json_dialog(self) -> None:
        """Prompt where to save structured transcript JSON (IDs, timestamps, confidence, words)."""
        current_segments = self.segments_panel.segments()
        if not current_segments:
            QMessageBox.information(self, "Export Transcript JSON", "There are no segments to export.")
            return
        default_name = "transcript.json"
        if self._current_video is not None:
            default_name = str(Path(self._current_video.file_path).with_suffix(".json"))
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Transcript (JSON)",
            default_name,
            JSON_FILE_FILTER,
        )
        if file_path:
            self.export_transcript_to_json(file_path)

    def export_transcript_to_json(self, file_path: str) -> None:
        """Write structured JSON transcript with word timestamps and confidence."""
        try:
            current_segments = self.segments_panel.segments()
            duration = (
                self._current_video.duration_seconds
                if self._current_video is not None
                else max((s.end_seconds for s in current_segments), default=0.0)
            )
            export_transcript_json(
                current_segments,
                file_path,
                detected_language="zh",
                duration_seconds=duration,
            )
            self.log_panel.append_log(
                "INFO", f"Exported JSON transcript ({len(current_segments)} segments) to '{file_path}'."
            )
        except Exception as exc:
            self.log_panel.append_log("ERROR", f"JSON export failed: {exc}")
            QMessageBox.warning(self, "Export JSON Failed", f"Could not export JSON file:\n\n{exc}")

    def open_import_document_dialog(self) -> None:
        """Choose a TXT, DOCX, PDF, or EPUB file to import into segments."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Story / Script Document",
            "",
            DOCUMENT_FILE_FILTER,
        )
        if file_path:
            self.import_document_file(file_path)

    def import_document_file(self, file_path: str) -> None:
        """Import TXT, DOCX, PDF, or EPUB in a background QThread."""
        if self._has_busy_pipeline_worker():
            self.log_panel.append_log("WARN", "Another background task is currently running.")
            return
        worker = DocumentImportWorker(file_path, self)
        self._doc_worker = worker
        worker.progress_changed.connect(self.log_panel.set_progress)
        worker.log_message.connect(self.log_panel.append_log)
        worker.document_imported.connect(self._on_document_imported)
        worker.import_failed.connect(
            lambda msg: QMessageBox.warning(self, "Document Import Failed", msg)
        )
        worker.finished.connect(lambda: setattr(self, "_doc_worker", None))
        self._track_worker(worker)
        worker.start()

    def _on_document_imported(self, result: DocumentImportResult) -> None:
        proj = self._repo.create_project(
            name=result.title,
            source_type=result.file_type.lower(),
            source_path=result.file_path,
            source_language=self.settings_panel.current_settings().source_language,
            target_language=self.settings_panel.current_settings().target_language,
        )
        self._active_project_id = proj.id
        self._repo.save_segments(proj.id, result.segments)
        self._repo.update_checkpoint(
            proj.id, status="imported", last_completed_stage="import_document"
        )
        self.web_story_page.set_story_text(result.title, result.file_name, result.raw_text)
        self.segments_panel.set_segments(result.segments)
        self._refresh_all_page_views()

    def open_extract_story_dialog(self) -> None:
        """Prompt user for a publicly accessible authorized webpage URL to extract a story."""
        url, ok = QInputDialog.getText(
            self,
            "Extract Authorized Web Story",
            "Public webpage URL (http:// or https://):",
        )
        if ok and url.strip():
            self.extract_story_url(url.strip())

    def extract_story_url(self, url: str) -> None:
        """Extract readable story text from an authorized webpage in a background QThread."""
        if self._has_busy_pipeline_worker():
            self.log_panel.append_log("WARN", "Another background task is currently running.")
            return
        worker = StoryExtractWorker(url, self)
        self._story_worker = worker
        worker.progress_changed.connect(self.log_panel.set_progress)
        worker.log_message.connect(self.log_panel.append_log)
        worker.story_extracted.connect(self._on_story_extracted)
        worker.extract_failed.connect(
            lambda msg: QMessageBox.warning(self, "Story Extraction Failed", msg)
        )
        worker.finished.connect(lambda: setattr(self, "_story_worker", None))
        self._track_worker(worker)
        worker.start()

    def _on_story_extracted(self, result: ExtractedStory) -> None:
        proj = self._repo.create_project(
            name=result.title[:120],
            source_type="web_story",
            source_path=result.url,
            source_language=self.settings_panel.current_settings().source_language,
            target_language=self.settings_panel.current_settings().target_language,
        )
        self._active_project_id = proj.id
        self._repo.save_segments(proj.id, result.segments)
        self._repo.update_checkpoint(
            proj.id, status="imported", last_completed_stage="extract_story"
        )
        self.web_story_page.set_story_text(result.title, result.url, result.raw_text)
        self.segments_panel.set_segments(result.segments)
        self._refresh_all_page_views()

    def _on_story_text_applied(self, edited_text: str) -> None:
        segments = split_story_to_segments(edited_text)
        if not segments:
            QMessageBox.warning(self, "Empty Story", "Could not build any story segments.")
            return
        if self._active_project_id is None:
            proj = self._repo.create_project(
                name="Edited Story",
                source_type="web_story",
                source_path="",
                source_language=self.settings_panel.current_settings().source_language,
                target_language=self.settings_panel.current_settings().target_language,
            )
            self._active_project_id = proj.id
        self._repo.save_segments(self._active_project_id, segments)
        self.segments_panel.set_segments(segments)
        self._refresh_all_page_views()
        self.log_panel.append_log(
            "INFO",
            f"Applied edited story text ({len(segments)} segment(s)).",
        )

    def start_story_visual_combine(self, visual_path: str) -> None:
        """Combine Khmer story narration & subtitles with an authorized image or video file."""
        if self._has_busy_pipeline_worker():
            self.log_panel.append_log("WARN", "Another background task is currently running.")
            return
        segments = self.segments_panel.segments()
        if not segments:
            QMessageBox.warning(self, "No Story Segments", "Extract or import a story first.")
            return

        exports_dir = self._storage_root / "exports"
        exports_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(visual_path).stem or "story"
        out_path = str(exports_dir / f"{stem}_khmer_story.mp4")

        self._stop_tts_preview()
        self.video_editor_page.set_rendering_busy(True)
        self.settings_panel.set_exporting(True)
        self.error_banner.clear()
        self.log_panel.set_progress(4, "Combining story audio & subtitles with visual...")
        self.pipeline_tracker.set_stage("rendering", 5, "Story MP4...")

        if self._active_project_id is not None:
            self._active_job_id = self._repo.start_job(
                self._active_project_id,
                "story_visual_render",
                f"Combining story with {Path(visual_path).name}",
            )

        worker = StoryVisualRenderWorker(
            visual_path=visual_path,
            segments=segments,
            output_mp4_path=out_path,
            subtitle_mode="burn_in",
            parent=self,
        )
        self._export_worker = worker
        worker.progress_changed.connect(self.log_panel.set_progress)
        worker.progress_changed.connect(
            lambda pct, _msg: self.pipeline_tracker.set_stage("rendering", pct, f"{pct}%")
        )
        worker.log_message.connect(self.log_panel.append_log)
        worker.render_succeeded.connect(self._on_final_render_succeeded)
        worker.render_failed.connect(self._on_export_failed)
        worker.finished.connect(self._on_export_finished)
        self._track_worker(worker)
        worker.start()

    def open_download_media_dialog(self) -> None:
        """Prompt for media URL + explicit legal/authorization confirmation."""
        dlg = QDialog(self)
        dlg.setWindowTitle("Download Authorized Media")
        dlg.resize(460, 170)
        layout = QVBoxLayout(dlg)

        url_input = QLineEdit()
        url_input.setPlaceholderText("https://...")
        auth_check = QCheckBox(
            "I confirm I own or am legally authorized to download this non-DRM media."
        )
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)

        layout.addWidget(QLabel("Media URL:"))
        layout.addWidget(url_input)
        layout.addWidget(auth_check)
        layout.addWidget(buttons)

        if dlg.exec() == QDialog.DialogCode.Accepted and url_input.text().strip():
            self.download_media_url(url_input.text().strip(), authorized=auth_check.isChecked())

    def download_media_url(
        self,
        url: str,
        authorized: bool,
        custom_filename: str = "",
        max_size_mb: int = 2048,
        check_duplicates: bool = True,
    ) -> None:
        """Download authorized media off-thread with validation, size limits & dedup."""
        if not authorized:
            msg = "Download blocked: confirm that you own or have legal permission to download this media."
            self.log_panel.append_log("WARN", msg)
            QMessageBox.warning(self, "Authorization Required", msg)
            return
        if self._has_busy_pipeline_worker():
            self.log_panel.append_log("WARN", "Another background task is currently running.")
            return

        project_id = self._ensure_active_project(
            name="Downloaded Media", source_type="video", source_path=url
        )
        out_dir = str(self._storage_root / "downloads")
        max_bytes = max(1, int(max_size_mb)) * 1024 * 1024

        self.media_library_page.set_download_busy(True)
        self.media_library_page.set_download_progress(0, "Validating source...")

        worker = MediaDownloadWorker(
            url=url,
            output_dir=out_dir,
            authorized=True,
            custom_filename=custom_filename or None,
            max_file_size_bytes=max_bytes,
            check_duplicates=check_duplicates,
            repo=self._repo,
            project_id=project_id,
            parent=self,
        )
        self._download_worker = worker
        worker.progress_changed.connect(self.log_panel.set_progress)
        worker.progress_changed.connect(self.media_library_page.set_download_progress)
        worker.log_message.connect(self.log_panel.append_log)
        worker.download_succeeded.connect(self._on_media_downloaded)
        worker.download_restricted.connect(self._on_media_download_restricted)
        worker.download_failed.connect(self._on_media_download_failed)
        worker.finished.connect(self._on_media_download_finished)
        self._track_worker(worker)
        worker.start()

    def cancel_active_download(self) -> None:
        """Cooperatively cancel the running authorized media download."""
        if self._download_worker is not None and self._download_worker.isRunning():
            self._download_worker.requestInterruption()
            self.media_library_page.set_download_progress(0, "Cancelling download...")
            self.log_panel.append_log("WARN", "Cancellation requested for media download.")

    def _on_media_download_restricted(self, msg: str) -> None:
        self.media_library_page.show_restricted_notice(msg)
        self.media_library_page.refresh()
        reply = QMessageBox.question(
            self,
            "Source Does Not Permit Downloading",
            (
                f"{msg}\n\n"
                "Would you like to import a local video file you already have permission to use?"
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.open_import_dialog()

    def _on_media_download_failed(self, msg: str) -> None:
        self.media_library_page.set_download_progress(0, msg)
        self.media_library_page.refresh()
        if "cancelled" not in msg.lower():
            QMessageBox.warning(self, "Media Download Failed", msg)

    def _on_media_download_finished(self) -> None:
        self.media_library_page.set_download_busy(False)
        self.media_library_page.refresh()
        self._download_worker = None

    def _on_media_downloaded(self, result: DownloadResult) -> None:
        self.media_library_page.refresh()
        self._refresh_dashboard_data()
        self.import_video(result.file_path, create_project=False)

    def open_projects_dialog(self) -> None:
        """Open Projects & Processing History manager for project switching/recovery."""
        dlg = ProjectsHistoryDialog(self._repo, self)
        dlg.project_open_requested.connect(self.recover_project)
        dlg.exec()

    def recover_project(self, project_id: int) -> None:
        """Load a saved SQLite project, its segments, and checkpoint state."""
        proj = self._repo.get_project(project_id)
        if proj is None:
            return
        self._active_project_id = proj.id
        segments = self._repo.load_segments(proj.id)
        self.segments_panel.set_segments(segments)
        proj_cfg = self._repo.get_project_settings(proj.id)
        if proj_cfg:
            self.settings_panel.apply_project_voice_settings(proj_cfg)
            self.khmer_voice_page.set_voice_controls(
                speed_rate=float(proj_cfg.get("tts_speed_rate", 1.0)),
                volume_percent=int(proj_cfg.get("tts_volume_percent", 100)),
                pitch_hz=int(proj_cfg.get("tts_pitch_hz", 0)),
            )
            if isinstance(proj_cfg.get("video_edit"), dict):
                self.video_editor_page.set_options(
                    VideoEditOptions.from_dict(proj_cfg["video_edit"])
                )

        if proj.source_type == "video" and proj.source_path and Path(proj.source_path).is_file():
            self.import_video(proj.source_path, create_project=False)

        completed_chunks = int(proj.checkpoint.get("completed_chunks", 0) or 0)
        total_chunks = int(proj.checkpoint.get("total_chunks", 0) or 0)
        resume_note = (
            f" (checkpoint: {completed_chunks}/{total_chunks} chunk(s))"
            if total_chunks > 0
            else ""
        )
        self.log_panel.append_log(
            "INFO",
            (
                f"Recovered project #{proj.id} '{proj.name}' "
                f"({len(segments)} segment(s), stage='{proj.last_completed_stage or 'created'}'{resume_note})."
            ),
        )

    def _on_settings_changed(self, settings: StudioSettings) -> None:
        self._save_project_voice_settings()
        self._refresh_all_page_views()
        key_state = "Configured" if settings.gemini_api_key else "Not set"
        orig_mix = "Muted" if settings.mute_original_audio else f"{settings.original_audio_volume}%"
        self.log_panel.append_log(
            "INFO",
            (
                f"Settings updated -> Source: {settings.source_language}, "
                f"ASR: {settings.whisper_model}, Gemini: {settings.gemini_model} "
                f"(API Key: {key_state}), TTS: {settings.tts_provider} ({settings.khmer_voice}), "
                f"Mix: Orig {orig_mix} / Khmer {settings.dub_audio_volume}%, "
                f"Burn Subs: {'On' if settings.burn_subtitles else 'Off'}"
            ),
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        """Stop playback, timers, temp audio, and wait for active QThread workers."""
        self._telemetry_timer.stop()
        self.video_preview.cleanup()
        self._tts_preview_player.stop()
        self._tts_preview_player.setSource(QUrl())
        self._tts_preview_player.setAudioOutput(None)
        for worker in list(self._active_workers):
            if worker.isRunning():
                worker.requestInterruption()
                worker.quit()
                worker.wait(2000)
        if self._tts_temp_dir is not None:
            self._tts_temp_dir.cleanup()
            self._tts_temp_dir = None
        super().closeEvent(event)
