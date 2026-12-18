"""Focused pipeline pages: Transcript Editor, Khmer AI Voice, Subtitle Editor, Video Editor."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.models import Segment, SegmentStatus, VideoInfo
from services.subtitles import (
    DEFAULT_MAX_CHARS_PER_LINE,
    SubtitleValidationError,
    add_subtitle_cue,
    apply_auto_wrap_to_segments,
    count_display_chars,
    delete_subtitle_cues,
    merge_subtitle_cues,
    normalize_khmer_unicode,
    parse_timestamp,
    resolve_source_id,
    shift_subtitle_sync,
    split_subtitle_cue,
    validate_time_range,
)
from services.rendering import NARRATION_MODES, SUBTITLE_EXPORT_MODES, RenderJobConfig
from services.video_editor import (
    RESOLUTION_PRESETS,
    SUBTITLE_PLACEMENTS,
    VideoEditOptions,
)
from ui.widgets.glossary_editor import GlossaryEditorWidget
from ui.widgets.timeline_widget import TimelineWidget
from utils.time_utils import format_timestamp
from utils.transcript_export import filter_segments


class TranscriptEditorPage(QWidget):
    """Focused view for video transcription, searching, editing, and TXT/JSON/SRT export."""

    transcribe_requested = Signal()
    resume_transcribe_requested = Signal()
    open_workspace_requested = Signal()
    original_text_edited = Signal(int, str)
    export_txt_requested = Signal()
    export_json_requested = Signal()
    export_srt_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._segments: list[Segment] = []
        self._visible_segments: list[Segment] = []
        self._is_populating = False
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        hdr = QHBoxLayout()
        title = QLabel("Transcript Editor")
        title.setObjectName("PageTitle")

        self.transcribe_btn = QPushButton("Transcribe Audio")
        self.transcribe_btn.setObjectName("TranscribeButton")
        self.transcribe_btn.setEnabled(False)
        self.transcribe_btn.clicked.connect(self.transcribe_requested.emit)

        self.resume_btn = QPushButton("Resume Long Video")
        self.resume_btn.setEnabled(False)
        self.resume_btn.clicked.connect(self.resume_transcribe_requested.emit)

        ws_btn = QPushButton("Open Video Translator")
        ws_btn.clicked.connect(self.open_workspace_requested.emit)

        hdr.addWidget(title)
        hdr.addStretch(1)
        hdr.addWidget(self.transcribe_btn)
        hdr.addWidget(self.resume_btn)
        hdr.addWidget(ws_btn)
        root.addLayout(hdr)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search transcript text or segment #...")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.textChanged.connect(self._apply_filter)

        self.match_label = QLabel("0 segments")
        self.match_label.setObjectName("MutedLabel")

        self.export_txt_btn = QPushButton("Export TXT")
        self.export_txt_btn.setEnabled(False)
        self.export_txt_btn.clicked.connect(self.export_txt_requested.emit)

        self.export_json_btn = QPushButton("Export JSON")
        self.export_json_btn.setEnabled(False)
        self.export_json_btn.clicked.connect(self.export_json_requested.emit)

        self.export_srt_btn = QPushButton("Export SRT")
        self.export_srt_btn.setEnabled(False)
        self.export_srt_btn.clicked.connect(self.export_srt_requested.emit)

        toolbar.addWidget(self.search_input, 1)
        toolbar.addWidget(self.match_label)
        toolbar.addWidget(self.export_txt_btn)
        toolbar.addWidget(self.export_json_btn)
        toolbar.addWidget(self.export_srt_btn)
        root.addLayout(toolbar)

        card = QFrame()
        card.setObjectName("PanelCard")
        c_layout = QVBoxLayout(card)
        c_layout.setContentsMargins(14, 14, 14, 14)

        self.stack = QStackedWidget()
        self.empty = QLabel("No transcript segments yet. Import a video and click 'Transcribe Audio'.")
        self.empty.setObjectName("MutedLabel")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["#", "Start", "End", "Confidence", "Original Transcript"]
        )
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setWordWrap(True)
        th = self.table.horizontalHeader()
        th.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.itemChanged.connect(self._on_item_changed)

        self.stack.addWidget(self.empty)
        self.stack.addWidget(self.table)
        c_layout.addWidget(self.stack)
        root.addWidget(card, 1)

    def set_video_loaded(self, has_video: bool) -> None:
        self.transcribe_btn.setEnabled(has_video)
        self.resume_btn.setEnabled(has_video)

    def set_segments(self, segments: list[Segment]) -> None:
        self._segments = list(segments)
        has_rows = bool(self._segments)
        self.export_txt_btn.setEnabled(has_rows)
        self.export_json_btn.setEnabled(has_rows)
        self.export_srt_btn.setEnabled(has_rows)
        self._apply_filter()

    def _apply_filter(self) -> None:
        query = self.search_input.text()
        self._visible_segments = filter_segments(self._segments, query)

        if not self._segments:
            self.match_label.setText("0 segments")
            self.empty.setText("No transcript segments yet. Import a video and click 'Transcribe Audio'.")
            self.stack.setCurrentIndex(0)
            return

        if not self._visible_segments:
            self.match_label.setText(f"0 / {len(self._segments)} matching")
            self.empty.setText(f"No segments match '{query.strip()}'.")
            self.stack.setCurrentIndex(0)
            return

        if query.strip():
            self.match_label.setText(f"{len(self._visible_segments)} / {len(self._segments)} matching")
        else:
            self.match_label.setText(f"{len(self._segments)} segment(s)")

        self.stack.setCurrentIndex(1)
        self._is_populating = True
        try:
            self.table.setRowCount(len(self._visible_segments))
            readonly_flags = Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled
            for row, seg in enumerate(self._visible_segments):
                idx_item = QTableWidgetItem(str(seg.index))
                idx_item.setFlags(readonly_flags)
                start_item = QTableWidgetItem(format_timestamp(seg.start_seconds))
                start_item.setFlags(readonly_flags)
                end_item = QTableWidgetItem(format_timestamp(seg.end_seconds))
                end_item.setFlags(readonly_flags)
                conf_str = f"{seg.confidence:.0%}" if seg.confidence is not None else "—"
                conf_item = QTableWidgetItem(conf_str)
                conf_item.setFlags(readonly_flags)
                conf_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

                text_item = QTableWidgetItem(seg.original_text)
                if seg.words:
                    preview = " ".join(w.get("word", "") for w in seg.words[:12])
                    text_item.setToolTip(
                        f"{len(seg.words)} word timestamp(s): {preview}"
                    )

                self.table.setItem(row, 0, idx_item)
                self.table.setItem(row, 1, start_item)
                self.table.setItem(row, 2, end_item)
                self.table.setItem(row, 3, conf_item)
                self.table.setItem(row, 4, text_item)
            self.table.resizeRowsToContents()
        finally:
            self._is_populating = False

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._is_populating or item.column() != 4:
            return
        row = item.row()
        if row < 0 or row >= len(self._visible_segments):
            return
        seg = self._visible_segments[row]
        new_text = item.text().strip()
        if new_text == seg.original_text:
            return
        seg.original_text = new_text
        self.original_text_edited.emit(seg.index, new_text)


class KhmerVoicePage(QWidget):
    """Khmer AI Voice Studio: voice preview, speed/pitch/volume, selective regen, timing adjustment."""

    generate_tts_requested = Signal()
    resume_tts_requested = Signal()
    generate_selected_requested = Signal(object)  # list[int]
    retry_failed_requested = Signal()
    voice_preview_requested = Signal(str)  # sample phrase
    manual_timing_requested = Signal(int, float, float, float)  # (idx, start, end, speed)
    voice_controls_changed = Signal()
    preview_audio_requested = Signal(int)
    open_workspace_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._segments: list[Segment] = []
        self._loading_controls = False
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        title = QLabel("Khmer AI Voice Studio")
        title.setObjectName("PageTitle")

        self.generate_btn = QPushButton("Generate Khmer Voice")
        self.generate_btn.setObjectName("TtsButton")
        self.generate_btn.setEnabled(False)
        self.generate_btn.clicked.connect(self.generate_tts_requested.emit)

        self.resume_btn = QPushButton("Resume Missing")
        self.resume_btn.setEnabled(False)
        self.resume_btn.setToolTip("Generate audio only for segments without valid WAV clips.")
        self.resume_btn.clicked.connect(self.resume_tts_requested.emit)

        self.regen_selected_btn = QPushButton("Regenerate Selected")
        self.regen_selected_btn.setEnabled(False)
        self.regen_selected_btn.clicked.connect(self._emit_selected_indices)

        self.retry_failed_btn = QPushButton("Retry Failed")
        self.retry_failed_btn.setEnabled(False)
        self.retry_failed_btn.clicked.connect(self.retry_failed_requested.emit)

        self.adjust_timing_btn = QPushButton("Adjust Timing...")
        self.adjust_timing_btn.setEnabled(False)
        self.adjust_timing_btn.clicked.connect(self._open_manual_timing_dialog)

        ws_btn = QPushButton("Settings")
        ws_btn.clicked.connect(self.open_workspace_requested.emit)

        hdr.addWidget(title)
        hdr.addStretch(1)
        hdr.addWidget(self.generate_btn)
        hdr.addWidget(self.resume_btn)
        hdr.addWidget(self.regen_selected_btn)
        hdr.addWidget(self.retry_failed_btn)
        hdr.addWidget(self.adjust_timing_btn)
        hdr.addWidget(ws_btn)
        root.addLayout(hdr)

        # Voice controls & live sample preview bar
        ctrl_card = QFrame()
        ctrl_card.setObjectName("SubCard")
        ctrl_layout = QHBoxLayout(ctrl_card)
        ctrl_layout.setContentsMargins(10, 8, 10, 8)
        ctrl_layout.setSpacing(10)

        self.speed_spin = QDoubleSpinBox()
        self.speed_spin.setRange(0.75, 1.30)
        self.speed_spin.setSingleStep(0.05)
        self.speed_spin.setValue(1.00)
        self.speed_spin.setSuffix("x")
        self.speed_spin.setToolTip("Base Khmer speech tempo (bounded 0.75x-1.30x to avoid extreme stretching).")
        self.speed_spin.valueChanged.connect(self._on_control_changed)

        self.volume_spin = QSpinBox()
        self.volume_spin.setRange(0, 200)
        self.volume_spin.setSingleStep(10)
        self.volume_spin.setValue(100)
        self.volume_spin.setSuffix("%")
        self.volume_spin.setToolTip("Khmer clip gain adjustment (100% = normal).")
        self.volume_spin.valueChanged.connect(self._on_control_changed)

        self.pitch_spin = QSpinBox()
        self.pitch_spin.setRange(-15, 15)
        self.pitch_spin.setValue(0)
        self.pitch_spin.setSuffix(" Hz")
        self.pitch_spin.setToolTip("Voice pitch adjustment when supported by the active provider.")
        self.pitch_spin.valueChanged.connect(self._on_control_changed)

        self.preview_sample_input = QLineEdit("សួស្តី តើអ្នកសុខសប្បាយជាទេ?")
        self.preview_sample_input.setPlaceholderText("Khmer sample text for voice preview...")
        self.preview_voice_btn = QPushButton("Preview Voice")
        self.preview_voice_btn.clicked.connect(
            lambda: self.voice_preview_requested.emit(self.preview_sample_input.text().strip())
        )

        ctrl_layout.addWidget(QLabel("Speed:"))
        ctrl_layout.addWidget(self.speed_spin)
        ctrl_layout.addWidget(QLabel("Vol:"))
        ctrl_layout.addWidget(self.volume_spin)
        ctrl_layout.addWidget(QLabel("Pitch:"))
        ctrl_layout.addWidget(self.pitch_spin)
        ctrl_layout.addWidget(self.preview_sample_input, 1)
        ctrl_layout.addWidget(self.preview_voice_btn)
        root.addWidget(ctrl_card)

        card = QFrame()
        card.setObjectName("PanelCard")
        c_layout = QVBoxLayout(card)
        c_layout.setContentsMargins(14, 14, 14, 14)

        self.stack = QStackedWidget()
        self.empty = QLabel(
            "No translated segments yet. Translate lines to Khmer, then click 'Generate Khmer Voice'."
        )
        self.empty.setObjectName("MutedLabel")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(
            ["#", "Khmer Text", "Target (s)", "Raw Dur (s)", "Fitted (s)", "Speed", "Status", "Preview"]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setWordWrap(True)
        th = self.table.horizontalHeader()
        th.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        th.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(7, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._refresh_button_states)

        self.stack.addWidget(self.empty)
        self.stack.addWidget(self.table)
        c_layout.addWidget(self.stack)
        root.addWidget(card, 1)

    def _on_control_changed(self) -> None:
        if not self._loading_controls:
            self.voice_controls_changed.emit()

    def set_voice_controls(
        self,
        *,
        speed_rate: float,
        volume_percent: int,
        pitch_hz: int,
    ) -> None:
        self._loading_controls = True
        try:
            self.speed_spin.setValue(max(0.75, min(1.30, float(speed_rate))))
            self.volume_spin.setValue(max(0, min(200, int(volume_percent))))
            self.pitch_spin.setValue(max(-15, min(15, int(pitch_hz))))
        finally:
            self._loading_controls = False

    def set_provider_capabilities(self, *, supports_pitch: bool) -> None:
        self.pitch_spin.setEnabled(supports_pitch)
        self.pitch_spin.setToolTip(
            "Adjust Khmer voice pitch in Hz."
            if supports_pitch
            else "Active TTS provider does not support native pitch adjustment."
        )

    def _refresh_button_states(self) -> None:
        has_segs = len(self._segments) > 0
        has_errors = any(s.status == SegmentStatus.ERROR for s in self._segments)
        selected_rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        self.generate_btn.setEnabled(has_segs)
        self.resume_btn.setEnabled(has_segs)
        self.retry_failed_btn.setEnabled(has_errors)
        self.regen_selected_btn.setEnabled(len(selected_rows) > 0)
        self.adjust_timing_btn.setEnabled(len(selected_rows) == 1)

    def _emit_selected_indices(self) -> None:
        indices: list[int] = []
        for idx_model in self.table.selectionModel().selectedRows():
            r = idx_model.row()
            if 0 <= r < len(self._segments):
                indices.append(self._segments[r].index)
        if indices:
            self.generate_selected_requested.emit(indices)

    def _open_manual_timing_dialog(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        r = rows[0].row()
        if r < 0 or r >= len(self._segments):
            return
        seg = self._segments[r]
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Manual Timing Correction - Segment #{seg.index}")
        form = QFormLayout(dlg)

        start_spin = QDoubleSpinBox()
        start_spin.setRange(0.0, 86400.0)
        start_spin.setDecimals(2)
        start_spin.setValue(seg.start_seconds)

        end_spin = QDoubleSpinBox()
        end_spin.setRange(0.2, 86400.0)
        end_spin.setDecimals(2)
        end_spin.setValue(max(seg.end_seconds, seg.start_seconds + 0.2))

        speed_spin = QDoubleSpinBox()
        speed_spin.setRange(0.75, 1.30)
        speed_spin.setSingleStep(0.05)
        speed_spin.setDecimals(2)
        speed_spin.setValue(max(0.75, min(1.30, seg.speed_factor or 1.0)))

        raw_info = QLabel(
            f"{seg.raw_audio_duration:.2f}s raw -> {seg.fitted_audio_duration:.2f}s fitted "
            f"(dialogue {max(0.2, seg.end_seconds - seg.start_seconds):.2f}s)"
        )
        raw_info.setObjectName("MutedLabel")

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)

        form.addRow("Measured Audio:", raw_info)
        form.addRow("Start Time (s):", start_spin)
        form.addRow("End Time (s):", end_spin)
        form.addRow("Manual Speed (x):", speed_spin)
        form.addRow(buttons)

        if dlg.exec() == QDialog.DialogCode.Accepted:
            s_val = start_spin.value()
            e_val = max(end_spin.value(), s_val + 0.2)
            self.manual_timing_requested.emit(seg.index, s_val, e_val, speed_spin.value())

    def set_segments(self, segments: list[Segment]) -> None:
        self._segments = list(segments)
        if not segments:
            self.stack.setCurrentIndex(0)
            self._refresh_button_states()
            return
        self.stack.setCurrentIndex(1)
        self.table.setRowCount(len(segments))
        for row, seg in enumerate(segments):
            target_dur = max(0.2, seg.end_seconds - seg.start_seconds)
            raw_str = f"{seg.raw_audio_duration:.2f}" if seg.raw_audio_duration > 0 else "--"
            fit_str = f"{seg.fitted_audio_duration:.2f}" if seg.fitted_audio_duration > 0 else "--"

            self.table.setItem(row, 0, QTableWidgetItem(str(seg.index)))
            self.table.setItem(row, 1, QTableWidgetItem(seg.khmer_text))
            self.table.setItem(row, 2, QTableWidgetItem(f"{target_dur:.2f}"))
            self.table.setItem(row, 3, QTableWidgetItem(raw_str))
            self.table.setItem(row, 4, QTableWidgetItem(fit_str))
            self.table.setItem(row, 5, QTableWidgetItem(f"{seg.speed_factor:.2f}x"))
            self.table.setItem(row, 6, QTableWidgetItem(seg.status.value))

            btn = QPushButton("▶")
            btn.setObjectName("RowPreviewButton")
            btn.setEnabled(bool(seg.audio_path))
            idx = seg.index
            btn.clicked.connect(lambda _c=False, i=idx: self.preview_audio_requested.emit(i))
            self.table.setCellWidget(row, 7, btn)
        self.table.resizeRowsToContents()
        self._refresh_button_states()


class SubtitleEditorPage(QWidget):
    """Khmer Subtitle & Translation Editor: SRT/VTT/JSON, wrap, split/merge, sync, preview & glossary."""

    import_srt_requested = Signal()
    import_subtitles_requested = Signal()
    export_srt_requested = Signal()
    export_khmer_srt_requested = Signal()
    export_subtitles_requested = Signal()
    open_workspace_requested = Signal()
    translate_requested = Signal()
    clear_cache_requested = Signal()
    khmer_text_edited = Signal(int, str)
    subtitle_cues_replaced = Signal(object)  # list[Segment]
    subtitle_preview_seek_requested = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._segments: list[Segment] = []
        self._visible_segments: list[Segment] = []
        self._is_populating = False
        self._loading_cue_editor = False
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        title = QLabel("Khmer Subtitle & Translation Editor")
        title.setObjectName("PageTitle")

        self.translate_btn = QPushButton("Translate to Khmer")
        self.translate_btn.setObjectName("TranslateButton")
        self.translate_btn.setEnabled(False)
        self.translate_btn.clicked.connect(self.translate_requested.emit)

        imp_btn = QPushButton("Import SRT/VTT/JSON")
        imp_btn.clicked.connect(self.import_subtitles_requested.emit)

        self.exp_btn = QPushButton("Export Original SRT")
        self.exp_btn.setEnabled(False)
        self.exp_btn.clicked.connect(self.export_srt_requested.emit)

        self.exp_km_btn = QPushButton("Export Khmer SRT")
        self.exp_km_btn.setEnabled(False)
        self.exp_km_btn.clicked.connect(self.export_khmer_srt_requested.emit)

        self.exp_any_btn = QPushButton("Export SRT/VTT/JSON")
        self.exp_any_btn.setObjectName("PrimaryButton")
        self.exp_any_btn.setEnabled(False)
        self.exp_any_btn.clicked.connect(self.export_subtitles_requested.emit)

        edit_ws_btn = QPushButton("Open Workspace")
        edit_ws_btn.clicked.connect(self.open_workspace_requested.emit)

        hdr.addWidget(title)
        hdr.addStretch(1)
        hdr.addWidget(self.translate_btn)
        hdr.addWidget(imp_btn)
        hdr.addWidget(self.exp_btn)
        hdr.addWidget(self.exp_km_btn)
        hdr.addWidget(self.exp_any_btn)
        hdr.addWidget(edit_ws_btn)
        root.addLayout(hdr)

        self.tabs = QTabWidget()

        # Tab 1: Translation & Full Subtitle Editor
        sub_tab = QWidget()
        sub_layout = QVBoxLayout(sub_tab)
        sub_layout.setContentsMargins(0, 8, 0, 0)
        sub_layout.setSpacing(8)

        # Row 1: Search + Cache
        filter_row = QHBoxLayout()
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search Chinese source, Khmer text, or segment #...")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.textChanged.connect(self._apply_filter)

        self.status_summary_label = QLabel("0 / 0 translated")
        self.status_summary_label.setObjectName("MutedLabel")

        self.clear_cache_btn = QPushButton("Clear Cache")
        self.clear_cache_btn.setToolTip("Clear cached Khmer translations in SQLite.")
        self.clear_cache_btn.clicked.connect(self.clear_cache_requested.emit)

        filter_row.addWidget(self.search_input, 1)
        filter_row.addWidget(self.status_summary_label)
        filter_row.addWidget(self.clear_cache_btn)
        sub_layout.addLayout(filter_row)

        # Row 2: Cue actions + Line Wrapping + Manual Sync
        tools_row = QHBoxLayout()
        tools_row.setSpacing(6)

        self.add_cue_btn = QPushButton("+ Add Cue")
        self.add_cue_btn.clicked.connect(self._on_add_cue)

        self.delete_cue_btn = QPushButton("Delete")
        self.delete_cue_btn.setEnabled(False)
        self.delete_cue_btn.clicked.connect(self._on_delete_cues)

        self.split_cue_btn = QPushButton("Split")
        self.split_cue_btn.setEnabled(False)
        self.split_cue_btn.clicked.connect(self._on_split_cue)

        self.merge_cue_btn = QPushButton("Merge")
        self.merge_cue_btn.setEnabled(False)
        self.merge_cue_btn.clicked.connect(self._on_merge_cues)

        self.wrap_limit_spin = QSpinBox()
        self.wrap_limit_spin.setRange(16, 80)
        self.wrap_limit_spin.setValue(DEFAULT_MAX_CHARS_PER_LINE)
        self.wrap_limit_spin.setSuffix(" ch/ln")
        self.wrap_limit_spin.setToolTip("Maximum Khmer grapheme clusters per subtitle line.")
        self.wrap_limit_spin.valueChanged.connect(lambda _v: self._refresh_cue_editor_panel())

        self.auto_wrap_btn = QPushButton("Auto-Wrap")
        self.auto_wrap_btn.setEnabled(False)
        self.auto_wrap_btn.clicked.connect(self._on_auto_wrap)

        self.sync_offset_spin = QDoubleSpinBox()
        self.sync_offset_spin.setRange(-3600.0, 3600.0)
        self.sync_offset_spin.setSingleStep(0.1)
        self.sync_offset_spin.setDecimals(2)
        self.sync_offset_spin.setValue(0.0)
        self.sync_offset_spin.setSuffix(" s")
        self.sync_offset_spin.setToolTip("Manual subtitle timestamp shift (+/- seconds).")

        self.apply_sync_btn = QPushButton("Shift Sync")
        self.apply_sync_btn.setEnabled(False)
        self.apply_sync_btn.clicked.connect(self._on_apply_sync)

        tools_row.addWidget(self.add_cue_btn)
        tools_row.addWidget(self.delete_cue_btn)
        tools_row.addWidget(self.split_cue_btn)
        tools_row.addWidget(self.merge_cue_btn)
        tools_row.addStretch(1)
        tools_row.addWidget(QLabel("Wrap:"))
        tools_row.addWidget(self.wrap_limit_spin)
        tools_row.addWidget(self.auto_wrap_btn)
        tools_row.addWidget(QLabel("Sync:"))
        tools_row.addWidget(self.sync_offset_spin)
        tools_row.addWidget(self.apply_sync_btn)
        sub_layout.addLayout(tools_row)

        card = QFrame()
        card.setObjectName("PanelCard")
        c_layout = QVBoxLayout(card)
        c_layout.setContentsMargins(14, 14, 14, 14)

        self.stack = QStackedWidget()
        self.empty = QLabel("No subtitles loaded yet. Import an .srt/.vtt/.json file or add a cue.")
        self.empty.setObjectName("MutedLabel")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["#", "Start", "End", "Chinese / Source", "Khmer Translation"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setWordWrap(True)
        th = self.table.horizontalHeader()
        th.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        th.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)

        self.stack.addWidget(self.empty)
        self.stack.addWidget(self.table)
        c_layout.addWidget(self.stack)
        sub_layout.addWidget(card, 1)

        # Bottom Detail Editor & Live Subtitle Preview Card
        detail_row = QHBoxLayout()
        detail_row.setSpacing(10)

        editor_card = QFrame()
        editor_card.setObjectName("SubCard")
        ed_layout = QVBoxLayout(editor_card)
        ed_layout.setContentsMargins(10, 10, 10, 10)
        ed_layout.setSpacing(6)

        time_bar = QHBoxLayout()
        time_bar.addWidget(QLabel("Start:"))
        self.cue_start_edit = QLineEdit()
        self.cue_start_edit.setPlaceholderText("00:00:00,000")
        time_bar.addWidget(self.cue_start_edit)
        time_bar.addWidget(QLabel("End:"))
        self.cue_end_edit = QLineEdit()
        self.cue_end_edit.setPlaceholderText("00:00:02,000")
        time_bar.addWidget(self.cue_end_edit)

        self.line_metrics_label = QLabel("No cue selected")
        self.line_metrics_label.setObjectName("MutedLabel")
        time_bar.addWidget(self.line_metrics_label, 1)

        self.apply_cue_btn = QPushButton("Apply Cue Edit")
        self.apply_cue_btn.setObjectName("PrimaryButton")
        self.apply_cue_btn.setEnabled(False)
        self.apply_cue_btn.clicked.connect(self._on_apply_detail_editor)
        time_bar.addWidget(self.apply_cue_btn)

        self.preview_seek_btn = QPushButton("Preview on Video")
        self.preview_seek_btn.setEnabled(False)
        self.preview_seek_btn.clicked.connect(self._on_seek_selected_cue)
        time_bar.addWidget(self.preview_seek_btn)
        ed_layout.addLayout(time_bar)

        self.cue_khmer_editor = QPlainTextEdit()
        self.cue_khmer_editor.setMaximumHeight(68)
        self.cue_khmer_editor.setPlaceholderText("Edit multi-line Khmer UTF-8 subtitle cue here...")
        self.cue_khmer_editor.textChanged.connect(self._on_detail_text_typing)
        ed_layout.addWidget(self.cue_khmer_editor)

        preview_card = QFrame()
        preview_card.setObjectName("SubCard")
        preview_card.setMinimumWidth(280)
        pv_layout = QVBoxLayout(preview_card)
        pv_layout.setContentsMargins(10, 10, 10, 10)
        pv_layout.setSpacing(6)
        pv_hdr = QLabel("Live Subtitle Preview")
        pv_hdr.setObjectName("SectionTitle")
        self.preview_meta_label = QLabel("--:--:--,mmm --> --:--:--,mmm")
        self.preview_meta_label.setObjectName("MutedLabel")
        self.preview_box = QLabel("Select a cue to preview rendered Khmer subtitles.")
        self.preview_box.setWordWrap(True)
        self.preview_box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_box.setMinimumHeight(60)
        self.preview_box.setStyleSheet(
            "background-color: #070B14; color: #F8FAFC; border: 1px solid #1E293B; "
            "border-radius: 6px; padding: 8px; font-size: 14px; font-weight: 600;"
        )
        pv_layout.addWidget(pv_hdr)
        pv_layout.addWidget(self.preview_meta_label)
        pv_layout.addWidget(self.preview_box, 1)

        detail_row.addWidget(editor_card, 3)
        detail_row.addWidget(preview_card, 2)
        sub_layout.addLayout(detail_row)

        # Tab 2: Glossary Editor
        glossary_tab = QFrame()
        glossary_tab.setObjectName("PanelCard")
        g_layout = QVBoxLayout(glossary_tab)
        g_layout.setContentsMargins(14, 14, 14, 14)
        self.glossary_editor = GlossaryEditorWidget()
        g_layout.addWidget(self.glossary_editor)

        self.tabs.addTab(sub_tab, "Subtitle & Translation Editor")
        self.tabs.addTab(glossary_tab, "Glossary Editor")
        root.addWidget(self.tabs, 1)

    def _selected_master_rows(self) -> list[int]:
        if self.table.selectionModel() is None:
            return []
        selected_vis = sorted(idx.row() for idx in self.table.selectionModel().selectedRows())
        id_map = {id(s): i for i, s in enumerate(self._segments)}
        rows: list[int] = []
        for r in selected_vis:
            if 0 <= r < len(self._visible_segments):
                pos = id_map.get(id(self._visible_segments[r]))
                if pos is not None:
                    rows.append(pos)
        return sorted(set(rows))

    def _refresh_tool_buttons(self) -> None:
        has = len(self._segments) > 0
        sel = self._selected_master_rows()
        is_contiguous = len(sel) >= 2 and (sel[-1] - sel[0] + 1 == len(sel))
        self.translate_btn.setEnabled(has)
        self.exp_btn.setEnabled(has)
        self.exp_km_btn.setEnabled(has)
        self.exp_any_btn.setEnabled(has)
        self.auto_wrap_btn.setEnabled(has)
        self.apply_sync_btn.setEnabled(has)
        self.delete_cue_btn.setEnabled(len(sel) > 0)
        self.split_cue_btn.setEnabled(len(sel) == 1)
        self.merge_cue_btn.setEnabled(is_contiguous)
        self.apply_cue_btn.setEnabled(len(sel) == 1)
        self.preview_seek_btn.setEnabled(len(sel) == 1)

    def set_segments(self, segments: list[Segment]) -> None:
        self._segments = list(segments)
        self._apply_filter()

    def _apply_filter(self) -> None:
        translated_n = sum(1 for s in self._segments if s.khmer_text.strip())
        self.status_summary_label.setText(f"{translated_n} / {len(self._segments)} translated")
        self._visible_segments = filter_segments(self._segments, self.search_input.text())

        if not self._segments:
            self.empty.setText("No subtitles loaded yet. Import an .srt/.vtt/.json file or add a cue.")
            self.stack.setCurrentIndex(0)
            self._refresh_tool_buttons()
            self._refresh_cue_editor_panel()
            return

        if not self._visible_segments:
            self.empty.setText("No segments match the current search filter.")
            self.stack.setCurrentIndex(0)
            self._refresh_tool_buttons()
            self._refresh_cue_editor_panel()
            return

        self.stack.setCurrentIndex(1)
        self._is_populating = True
        try:
            readonly = Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled
            self.table.setRowCount(len(self._visible_segments))
            for row, seg in enumerate(self._visible_segments):
                src_id = resolve_source_id(seg)
                idx_item = QTableWidgetItem(str(seg.index))
                idx_item.setFlags(readonly)
                idx_item.setToolTip(f"Preserved Source Segment ID: #{src_id}")
                s_item = QTableWidgetItem(format_timestamp(seg.start_seconds))
                e_item = QTableWidgetItem(format_timestamp(seg.end_seconds))
                orig_item = QTableWidgetItem(seg.original_text)
                orig_item.setFlags(readonly)
                kh_item = QTableWidgetItem(seg.khmer_text)

                self.table.setItem(row, 0, idx_item)
                self.table.setItem(row, 1, s_item)
                self.table.setItem(row, 2, e_item)
                self.table.setItem(row, 3, orig_item)
                self.table.setItem(row, 4, kh_item)
            self.table.resizeRowsToContents()
        finally:
            self._is_populating = False

        self._refresh_tool_buttons()
        self._refresh_cue_editor_panel()

    def _on_selection_changed(self) -> None:
        self._refresh_tool_buttons()
        self._refresh_cue_editor_panel()

    def _refresh_cue_editor_panel(self) -> None:
        sel = self._selected_master_rows()
        if len(sel) != 1:
            self._loading_cue_editor = True
            try:
                self.cue_start_edit.clear()
                self.cue_end_edit.clear()
                self.cue_khmer_editor.clear()
            finally:
                self._loading_cue_editor = False
            self.line_metrics_label.setText(
                f"{len(sel)} cue(s) selected" if sel else "No cue selected"
            )
            self.preview_meta_label.setText("--:--:--,mmm --> --:--:--,mmm")
            self.preview_box.setText("Select a single subtitle cue to edit & preview.")
            return

        seg = self._segments[sel[0]]
        self._loading_cue_editor = True
        try:
            self.cue_start_edit.setText(format_timestamp(seg.start_seconds))
            self.cue_end_edit.setText(format_timestamp(seg.end_seconds))
            self.cue_khmer_editor.setPlainText(seg.khmer_text)
        finally:
            self._loading_cue_editor = False
        self._update_preview_widgets(seg.start_seconds, seg.end_seconds, seg.khmer_text, resolve_source_id(seg))

    def _on_detail_text_typing(self) -> None:
        if self._loading_cue_editor:
            return
        sel = self._selected_master_rows()
        if len(sel) != 1:
            return
        seg = self._segments[sel[0]]
        self._update_preview_widgets(
            seg.start_seconds,
            seg.end_seconds,
            self.cue_khmer_editor.toPlainText(),
            resolve_source_id(seg),
        )

    def _update_preview_widgets(
        self, start_sec: float, end_sec: float, text: str, src_id: int
    ) -> None:
        norm = normalize_khmer_unicode(text).strip()
        lines = norm.split("\n") if norm else []
        max_len = max((count_display_chars(ln) for ln in lines), default=0)
        limit = self.wrap_limit_spin.value()
        over_flag = " [OVER LIMIT]" if max_len > limit else ""
        self.line_metrics_label.setText(
            f"src #{src_id} · {len(lines)} line(s) · {max_len}/{limit} chars{over_flag}"
        )
        dur = max(0.0, end_sec - start_sec)
        self.preview_meta_label.setText(
            f"{format_timestamp(start_sec)} --> {format_timestamp(end_sec)} ({dur:.2f}s)"
        )
        self.preview_box.setText(norm or "(empty subtitle)")

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._is_populating:
            return
        row = item.row()
        if row < 0 or row >= len(self._visible_segments):
            return
        seg = self._visible_segments[row]
        col = item.column()

        if col in (1, 2):
            try:
                s_val = parse_timestamp(self.table.item(row, 1).text())
                e_val = parse_timestamp(self.table.item(row, 2).text())
                s_val, e_val = validate_time_range(s_val, e_val)
            except SubtitleValidationError as exc:
                self._is_populating = True
                try:
                    self.table.item(row, 1).setText(format_timestamp(seg.start_seconds))
                    self.table.item(row, 2).setText(format_timestamp(seg.end_seconds))
                finally:
                    self._is_populating = False
                QMessageBox.warning(self, "Invalid Subtitle Timestamp", str(exc))
                return
            seg.start_seconds = s_val
            seg.end_seconds = e_val
            self._is_populating = True
            try:
                self.table.item(row, 1).setText(format_timestamp(s_val))
                self.table.item(row, 2).setText(format_timestamp(e_val))
            finally:
                self._is_populating = False
            self.subtitle_cues_replaced.emit(list(self._segments))
            self._refresh_cue_editor_panel()
            return

        if col != 4:
            return
        new_khmer = normalize_khmer_unicode(item.text()).strip()
        if new_khmer == seg.khmer_text:
            return
        seg.khmer_text = new_khmer
        if new_khmer and seg.status in (SegmentStatus.PENDING, SegmentStatus.TRANSCRIBED):
            seg.status = SegmentStatus.TRANSLATED
        self.khmer_text_edited.emit(seg.index, new_khmer)
        self._refresh_cue_editor_panel()

    def _on_apply_detail_editor(self) -> None:
        sel = self._selected_master_rows()
        if len(sel) != 1:
            return
        try:
            s_val = parse_timestamp(self.cue_start_edit.text())
            e_val = parse_timestamp(self.cue_end_edit.text())
            s_val, e_val = validate_time_range(s_val, e_val)
        except SubtitleValidationError as exc:
            QMessageBox.warning(self, "Invalid Subtitle Timestamp", str(exc))
            return

        seg = self._segments[sel[0]]
        seg.start_seconds = s_val
        seg.end_seconds = e_val
        seg.khmer_text = normalize_khmer_unicode(self.cue_khmer_editor.toPlainText()).strip()
        if seg.khmer_text and seg.status in (SegmentStatus.PENDING, SegmentStatus.TRANSCRIBED):
            seg.status = SegmentStatus.TRANSLATED
        self.subtitle_cues_replaced.emit(list(self._segments))

    def _on_seek_selected_cue(self) -> None:
        sel = self._selected_master_rows()
        if len(sel) == 1:
            self.subtitle_preview_seek_requested.emit(self._segments[sel[0]].start_seconds)

    def _on_add_cue(self) -> None:
        sel = self._selected_master_rows()
        after = sel[-1] if sel else None
        updated = add_subtitle_cue(self._segments, insert_after_row=after)
        self.subtitle_cues_replaced.emit(updated)

    def _on_delete_cues(self) -> None:
        sel = self._selected_master_rows()
        if not sel:
            return
        updated = delete_subtitle_cues(self._segments, sel)
        self.subtitle_cues_replaced.emit(updated)

    def _on_split_cue(self) -> None:
        sel = self._selected_master_rows()
        if len(sel) != 1:
            return
        try:
            updated = split_subtitle_cue(self._segments, sel[0])
            self.subtitle_cues_replaced.emit(updated)
        except SubtitleValidationError as exc:
            QMessageBox.warning(self, "Split Subtitle", str(exc))

    def _on_merge_cues(self) -> None:
        sel = self._selected_master_rows()
        try:
            updated = merge_subtitle_cues(self._segments, sel)
            self.subtitle_cues_replaced.emit(updated)
        except SubtitleValidationError as exc:
            QMessageBox.warning(self, "Merge Subtitles", str(exc))

    def _on_auto_wrap(self) -> None:
        if not self._segments:
            return
        updated = apply_auto_wrap_to_segments(
            self._segments,
            max_chars_per_line=self.wrap_limit_spin.value(),
            target="khmer",
        )
        self.subtitle_cues_replaced.emit(updated)

    def _on_apply_sync(self) -> None:
        if not self._segments:
            return
        offset = self.sync_offset_spin.value()
        if abs(offset) < 1e-6:
            return
        sel = self._selected_master_rows()
        try:
            updated = shift_subtitle_sync(
                self._segments,
                offset,
                row_indices=sel if sel else None,
            )
            self.subtitle_cues_replaced.emit(updated)
        except SubtitleValidationError as exc:
            QMessageBox.warning(self, "Invalid Sync Offset", str(exc))


class VideoEditorPage(QWidget):
    """Full non-destructive Video & Audio Editing Workspace with interactive timeline."""

    import_video_requested = Signal()
    export_mp4_requested = Signal()
    final_render_requested = Signal(object)  # RenderJobConfig template without segments
    cancel_render_requested = Signal()
    export_preview_requested = Signal()
    open_workspace_requested = Signal()
    play_pause_requested = Signal()
    seek_requested = Signal(float)
    edit_options_changed = Signal(object)  # VideoEditOptions

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._loading = False
        self._sub_color = "#FFFFFF"
        self._sub_bg_color = "#000000"
        self._playhead_seconds = 0.0
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        title = QLabel("Video & Audio Editor")
        title.setObjectName("PageTitle")

        imp_btn = QPushButton("Import Video")
        imp_btn.clicked.connect(self.import_video_requested.emit)

        self.quality_mode_combo = QComboBox()
        self.quality_mode_combo.addItem("Final Export Quality (libx264 CRF 20)", "final")
        self.quality_mode_combo.addItem("Preview Quality (Fast 720p ultrafast)", "preview")
        self.quality_mode_combo.setToolTip(
            "Clearly distinguishes fast low-res Preview Quality from full Final Export Quality."
        )
        self.quality_mode_combo.currentIndexChanged.connect(self._emit_options)

        self.preview_render_btn = QPushButton("Render Fast Preview")
        self.preview_render_btn.setEnabled(False)
        self.preview_render_btn.clicked.connect(self.export_preview_requested.emit)

        self.export_btn = QPushButton("Export Final MP4")
        self.export_btn.setObjectName("ExportButton")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self.export_mp4_requested.emit)

        ws_btn = QPushButton("Open Video Translator")
        ws_btn.clicked.connect(self.open_workspace_requested.emit)

        hdr.addWidget(title)
        hdr.addStretch(1)
        hdr.addWidget(imp_btn)
        hdr.addWidget(self.quality_mode_combo)
        hdr.addWidget(self.preview_render_btn)
        hdr.addWidget(self.export_btn)
        hdr.addWidget(ws_btn)
        root.addLayout(hdr)

        # Interactive Timeline & Transport Card
        tl_card = QFrame()
        tl_card.setObjectName("PanelCard")
        tl_layout = QVBoxLayout(tl_card)
        tl_layout.setContentsMargins(14, 12, 14, 12)
        tl_layout.setSpacing(8)

        self.summary_label = QLabel(
            "No video imported yet. Import a video to configure timeline, crop, resize, subtitles, and audio mix."
        )
        self.summary_label.setObjectName("MutedLabel")
        self.summary_label.setWordWrap(True)
        tl_layout.addWidget(self.summary_label)

        self.timeline = TimelineWidget()
        self.timeline.seek_requested.connect(self._on_timeline_seek)
        tl_layout.addWidget(self.timeline)

        transport_row = QHBoxLayout()
        self.play_pause_btn = QPushButton("Play / Pause")
        self.play_pause_btn.setObjectName("PlayButton")
        self.play_pause_btn.setEnabled(False)
        self.play_pause_btn.clicked.connect(self.play_pause_requested.emit)

        self.playhead_label = QLabel("Playhead: 00:00:00")
        self.playhead_label.setObjectName("MutedLabel")

        self.mark_in_btn = QPushButton("Set Trim Start")
        self.mark_in_btn.clicked.connect(self._mark_trim_in)
        self.mark_out_btn = QPushButton("Set Trim End")
        self.mark_out_btn.clicked.connect(self._mark_trim_out)
        self.reset_edits_btn = QPushButton("Reset Edits")
        self.reset_edits_btn.clicked.connect(lambda: self.set_options(VideoEditOptions()))

        transport_row.addWidget(self.play_pause_btn)
        transport_row.addWidget(self.playhead_label)
        transport_row.addStretch(1)
        transport_row.addWidget(self.mark_in_btn)
        transport_row.addWidget(self.mark_out_btn)
        transport_row.addWidget(self.reset_edits_btn)
        tl_layout.addLayout(transport_row)
        root.addWidget(tl_card)

        # Scrollable Tabs for Video/Subtitles and Audio Mix/BGM/Sync
        self.edit_tabs = QTabWidget()

        # Tab 1: Video Geometry, Speed & Subtitle Style
        vid_tab = QWidget()
        vid_scroll = QScrollArea()
        vid_scroll.setWidgetResizable(True)
        vid_scroll.setFrameShape(QFrame.Shape.NoFrame)
        vid_inner = QWidget()
        vid_layout = QHBoxLayout(vid_inner)
        vid_layout.setContentsMargins(6, 8, 6, 8)
        vid_layout.setSpacing(12)

        geom_card = QFrame()
        geom_card.setObjectName("PanelCard")
        g_form = QFormLayout(geom_card)
        g_form.setContentsMargins(12, 12, 12, 12)
        g_form.setSpacing(8)
        g_title = QLabel("Trim, Crop, Resize & Speed")
        g_title.setObjectName("SectionTitle")
        g_form.addRow(g_title)

        self.trim_start_spin = QDoubleSpinBox()
        self.trim_start_spin.setRange(0.0, 86400.0)
        self.trim_start_spin.setDecimals(2)
        self.trim_start_spin.setSuffix(" s")
        self.trim_start_spin.valueChanged.connect(self._on_trim_changed)

        self.trim_end_spin = QDoubleSpinBox()
        self.trim_end_spin.setRange(0.0, 86400.0)
        self.trim_end_spin.setDecimals(2)
        self.trim_end_spin.setSuffix(" s (0=end)")
        self.trim_end_spin.valueChanged.connect(self._on_trim_changed)

        self.speed_spin = QDoubleSpinBox()
        self.speed_spin.setRange(0.25, 4.0)
        self.speed_spin.setSingleStep(0.05)
        self.speed_spin.setDecimals(2)
        self.speed_spin.setValue(1.0)
        self.speed_spin.setSuffix("x")
        self.speed_spin.valueChanged.connect(self._emit_options)

        self.resolution_combo = QComboBox()
        self.resolution_combo.addItems(list(RESOLUTION_PRESETS.keys()))
        self.resolution_combo.currentTextChanged.connect(self._emit_options)

        crop_row = QHBoxLayout()
        self.crop_x_spin = self._make_px_spin("X:")
        self.crop_y_spin = self._make_px_spin("Y:")
        self.crop_w_spin = self._make_px_spin("W:")
        self.crop_h_spin = self._make_px_spin("H:")
        for w in (self.crop_x_spin, self.crop_y_spin, self.crop_w_spin, self.crop_h_spin):
            w.valueChanged.connect(self._emit_options)
            crop_row.addWidget(w)

        g_form.addRow("Trim Start:", self.trim_start_spin)
        g_form.addRow("Trim End:", self.trim_end_spin)
        g_form.addRow("Playback Speed:", self.speed_spin)
        g_form.addRow("Resolution / Resize:", self.resolution_combo)
        g_form.addRow("Crop (X/Y/W/H px):", crop_row)

        sub_card = QFrame()
        sub_card.setObjectName("PanelCard")
        s_form = QFormLayout(sub_card)
        s_form.setContentsMargins(12, 12, 12, 12)
        s_form.setSpacing(8)
        s_title = QLabel("Subtitle Placement & Style")
        s_title.setObjectName("SectionTitle")
        s_form.addRow(s_title)

        self.burn_subs_checkbox = QCheckBox("Burn Khmer subtitles into exported MP4")
        self.burn_subs_checkbox.toggled.connect(self._emit_options)

        self.sub_placement_combo = QComboBox()
        self.sub_placement_combo.addItems(list(SUBTITLE_PLACEMENTS))
        self.sub_placement_combo.currentTextChanged.connect(self._emit_options)

        self.sub_font_size_spin = QSpinBox()
        self.sub_font_size_spin.setRange(12, 64)
        self.sub_font_size_spin.setValue(24)
        self.sub_font_size_spin.setSuffix(" pt")
        self.sub_font_size_spin.valueChanged.connect(self._emit_options)

        color_row = QHBoxLayout()
        self.sub_color_btn = QPushButton("Text #FFFFFF")
        self.sub_color_btn.clicked.connect(self._pick_sub_color)
        self.sub_bg_color_btn = QPushButton("Bg #000000")
        self.sub_bg_color_btn.clicked.connect(self._pick_sub_bg_color)
        color_row.addWidget(self.sub_color_btn)
        color_row.addWidget(self.sub_bg_color_btn)

        self.sub_bg_opacity_spin = QSpinBox()
        self.sub_bg_opacity_spin.setRange(0, 100)
        self.sub_bg_opacity_spin.setValue(65)
        self.sub_bg_opacity_spin.setSuffix("%")
        self.sub_bg_opacity_spin.valueChanged.connect(self._emit_options)

        self.sub_margin_v_spin = QSpinBox()
        self.sub_margin_v_spin.setRange(0, 200)
        self.sub_margin_v_spin.setValue(28)
        self.sub_margin_v_spin.setSuffix(" px")
        self.sub_margin_v_spin.valueChanged.connect(self._emit_options)

        self.subtitle_style_preview = QLabel("សួស្តី! នេះជាការសាកល្បងអក្សររត់។")
        self.subtitle_style_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.subtitle_style_preview.setMinimumHeight(44)

        s_form.addRow(self.burn_subs_checkbox)
        s_form.addRow("Placement:", self.sub_placement_combo)
        s_form.addRow("Font Size:", self.sub_font_size_spin)
        s_form.addRow("Colors:", color_row)
        s_form.addRow("Background Opacity:", self.sub_bg_opacity_spin)
        s_form.addRow("Position Offset (Margin):", self.sub_margin_v_spin)
        s_form.addRow("Style Preview:", self.subtitle_style_preview)

        vid_layout.addWidget(geom_card, 1)
        vid_layout.addWidget(sub_card, 1)
        vid_scroll.setWidget(vid_inner)
        vid_outer = QVBoxLayout(vid_tab)
        vid_outer.setContentsMargins(0, 0, 0, 0)
        vid_outer.addWidget(vid_scroll)

        # Tab 2: Audio Mix, Fades, BGM & Sync
        aud_tab = QWidget()
        aud_layout = QHBoxLayout(aud_tab)
        aud_layout.setContentsMargins(6, 8, 6, 8)
        aud_layout.setSpacing(12)

        mix_card = QFrame()
        mix_card.setObjectName("PanelCard")
        m_form = QFormLayout(mix_card)
        m_form.setContentsMargins(12, 12, 12, 12)
        m_form.setSpacing(8)
        m_title = QLabel("Original & Khmer Narration Mix")
        m_title.setObjectName("SectionTitle")
        m_form.addRow(m_title)

        self.orig_vol_spin = QSpinBox()
        self.orig_vol_spin.setRange(0, 200)
        self.orig_vol_spin.setValue(15)
        self.orig_vol_spin.setSuffix("%")
        self.orig_vol_spin.valueChanged.connect(self._emit_options)

        self.mute_orig_checkbox = QCheckBox("Mute original audio track")
        self.mute_orig_checkbox.toggled.connect(self._emit_options)

        self.dub_vol_spin = QSpinBox()
        self.dub_vol_spin.setRange(0, 200)
        self.dub_vol_spin.setValue(100)
        self.dub_vol_spin.setSuffix("%")
        self.dub_vol_spin.valueChanged.connect(self._emit_options)

        self.mute_dub_checkbox = QCheckBox("Mute Khmer narration track")
        self.mute_dub_checkbox.toggled.connect(self._emit_options)

        self.dub_sync_spin = QDoubleSpinBox()
        self.dub_sync_spin.setRange(-30.0, 30.0)
        self.dub_sync_spin.setSingleStep(0.1)
        self.dub_sync_spin.setDecimals(2)
        self.dub_sync_spin.setSuffix(" s")
        self.dub_sync_spin.setToolTip("Shift Khmer audio & subtitle synchronization (+/- seconds).")
        self.dub_sync_spin.valueChanged.connect(self._emit_options)

        self.normalize_checkbox = QCheckBox("Normalize output audio (loudnorm)")
        self.normalize_checkbox.toggled.connect(self._emit_options)

        m_form.addRow("Original Volume:", self.orig_vol_spin)
        m_form.addRow(self.mute_orig_checkbox)
        m_form.addRow("Khmer Narration Volume:", self.dub_vol_spin)
        m_form.addRow(self.mute_dub_checkbox)
        m_form.addRow("Audio Sync Offset:", self.dub_sync_spin)
        m_form.addRow(self.normalize_checkbox)

        bgm_card = QFrame()
        bgm_card.setObjectName("PanelCard")
        b_form = QFormLayout(bgm_card)
        b_form.setContentsMargins(12, 12, 12, 12)
        b_form.setSpacing(8)
        b_title = QLabel("Fades & Background Music")
        b_title.setObjectName("SectionTitle")
        b_form.addRow(b_title)

        self.fade_in_spin = QDoubleSpinBox()
        self.fade_in_spin.setRange(0.0, 15.0)
        self.fade_in_spin.setSingleStep(0.25)
        self.fade_in_spin.setDecimals(2)
        self.fade_in_spin.setSuffix(" s")
        self.fade_in_spin.valueChanged.connect(self._emit_options)

        self.fade_out_spin = QDoubleSpinBox()
        self.fade_out_spin.setRange(0.0, 15.0)
        self.fade_out_spin.setSingleStep(0.25)
        self.fade_out_spin.setDecimals(2)
        self.fade_out_spin.setSuffix(" s")
        self.fade_out_spin.valueChanged.connect(self._emit_options)

        bgm_row = QHBoxLayout()
        self.bgm_path_input = QLineEdit()
        self.bgm_path_input.setPlaceholderText("Optional BGM file (.mp3, .wav, .aac)...")
        self.bgm_path_input.editingFinished.connect(self._emit_options)
        browse_bgm = QPushButton("Browse...")
        browse_bgm.clicked.connect(self._browse_bgm_file)
        clear_bgm = QPushButton("Clear")
        clear_bgm.clicked.connect(self._clear_bgm)
        bgm_row.addWidget(self.bgm_path_input, 1)
        bgm_row.addWidget(browse_bgm)
        bgm_row.addWidget(clear_bgm)

        self.bgm_vol_spin = QSpinBox()
        self.bgm_vol_spin.setRange(0, 150)
        self.bgm_vol_spin.setValue(20)
        self.bgm_vol_spin.setSuffix("%")
        self.bgm_vol_spin.valueChanged.connect(self._emit_options)

        self.bgm_loop_checkbox = QCheckBox("Loop BGM to match video duration")
        self.bgm_loop_checkbox.setChecked(True)
        self.bgm_loop_checkbox.toggled.connect(self._emit_options)

        b_form.addRow("Audio Fade In:", self.fade_in_spin)
        b_form.addRow("Audio Fade Out:", self.fade_out_spin)
        b_form.addRow("Background Music:", bgm_row)
        b_form.addRow("BGM Volume:", self.bgm_vol_spin)
        b_form.addRow(self.bgm_loop_checkbox)

        aud_layout.addWidget(mix_card, 1)
        aud_layout.addWidget(bgm_card, 1)

        self.edit_tabs.addTab(vid_tab, "Video, Crop, Resize & Subtitles")
        self.edit_tabs.addTab(aud_tab, "Audio Mix, Fades & BGM")

        # Tab 3: Final MP4 Render & Export History
        render_tab = QWidget()
        render_scroll = QScrollArea()
        render_scroll.setWidgetResizable(True)
        render_scroll.setFrameShape(QFrame.Shape.NoFrame)
        render_inner = QWidget()
        r_layout = QHBoxLayout(render_inner)
        r_layout.setContentsMargins(6, 8, 6, 8)
        r_layout.setSpacing(12)

        cfg_card = QFrame()
        cfg_card.setObjectName("PanelCard")
        rf = QFormLayout(cfg_card)
        rf.setContentsMargins(12, 12, 12, 12)
        rf.setSpacing(8)
        rf_title = QLabel("Final MP4 Render Settings (NVENC / libx264)")
        rf_title.setObjectName("SectionTitle")
        rf.addRow(rf_title)

        src_row = QHBoxLayout()
        self.render_video_input = QLineEdit()
        self.render_video_input.setPlaceholderText("Select original source video...")
        browse_src_btn = QPushButton("Browse...")
        browse_src_btn.clicked.connect(self._browse_render_video)
        src_row.addWidget(self.render_video_input, 1)
        src_row.addWidget(browse_src_btn)

        self.narration_mode_combo = QComboBox()
        self.narration_mode_combo.addItem("Project Khmer TTS Narration", "project_tts")
        self.narration_mode_combo.addItem("Custom Khmer Audio File (.wav/.mp3)", "custom_wav")
        self.narration_mode_combo.addItem("Original Audio Only (No Khmer Voice)", "none")
        self.narration_mode_combo.currentIndexChanged.connect(self._on_narration_mode_changed)

        nar_row = QHBoxLayout()
        self.custom_narration_input = QLineEdit()
        self.custom_narration_input.setPlaceholderText("Optional custom narration WAV/MP3 path...")
        self.custom_narration_input.setEnabled(False)
        self.browse_narration_btn = QPushButton("Browse...")
        self.browse_narration_btn.setEnabled(False)
        self.browse_narration_btn.clicked.connect(self._browse_custom_narration)
        nar_row.addWidget(self.custom_narration_input, 1)
        nar_row.addWidget(self.browse_narration_btn)

        self.subtitle_mode_combo = QComboBox()
        self.subtitle_mode_combo.addItem("No Subtitles", "none")
        self.subtitle_mode_combo.addItem("Burn-In Styled Khmer Subtitles", "burn_in")
        self.subtitle_mode_combo.addItem("Soft MP4 Subtitle Track (mov_text)", "soft_mux")
        self.subtitle_mode_combo.addItem("Both Burn-In + Soft Track", "both")

        sub_row = QHBoxLayout()
        self.custom_sub_input = QLineEdit()
        self.custom_sub_input.setPlaceholderText("Use active subtitles (or pick .srt/.vtt file)...")
        browse_sub_btn = QPushButton("Browse...")
        browse_sub_btn.clicked.connect(self._browse_custom_sub)
        sub_row.addWidget(self.custom_sub_input, 1)
        sub_row.addWidget(browse_sub_btn)

        self.encoder_combo = QComboBox()
        self.encoder_combo.addItem("Auto (h264_nvenc p4/hq VBR CQ23 -> libx264)", "auto")
        self.encoder_combo.addItem("NVIDIA NVENC (h264_nvenc)", "h264_nvenc")
        self.encoder_combo.addItem("CPU Software (libx264 CRF 20)", "libx264")
        self.encoder_combo.addItem("Stream Copy (when no video edits)", "copy")

        self.nvenc_badge = QLabel("NVENC: Checking...")
        self.nvenc_badge.setObjectName("MutedLabel")

        self.fps_combo = QComboBox()
        self.fps_combo.addItem("Keep Source FPS", 0.0)
        for fps_v in (24.0, 25.0, 30.0, 60.0):
            self.fps_combo.addItem(f"{fps_v:g} fps", fps_v)

        out_dir_row = QHBoxLayout()
        self.output_dir_input = QLineEdit()
        self.output_dir_input.setPlaceholderText("Output directory (defaults to storage/exports)...")
        browse_dir_btn = QPushButton("Browse...")
        browse_dir_btn.clicked.connect(self._browse_output_dir)
        out_dir_row.addWidget(self.output_dir_input, 1)
        out_dir_row.addWidget(browse_dir_btn)

        self.output_filename_input = QLineEdit()
        self.output_filename_input.setPlaceholderText("episode_khmer_final.mp4")

        btn_row = QHBoxLayout()
        self.render_final_btn = QPushButton("Render Final MP4")
        self.render_final_btn.setObjectName("ExportButton")
        self.render_final_btn.clicked.connect(self._emit_final_render)
        self.cancel_render_btn = QPushButton("Cancel Render")
        self.cancel_render_btn.setEnabled(False)
        self.cancel_render_btn.clicked.connect(self.cancel_render_requested.emit)
        btn_row.addWidget(self.render_final_btn, 1)
        btn_row.addWidget(self.cancel_render_btn)

        audio_spec_lbl = QLabel("Audio Encoding: AAC · 192 kbps · 44100 Hz · Stereo (1 Render Worker)")
        audio_spec_lbl.setObjectName("MutedLabel")

        rf.addRow("Original Video:", src_row)
        rf.addRow("Khmer Narration:", self.narration_mode_combo)
        rf.addRow("Custom Audio:", nar_row)
        rf.addRow("Subtitle Mode:", self.subtitle_mode_combo)
        rf.addRow("Subtitle File:", sub_row)
        rf.addRow("Video Encoder:", self.encoder_combo)
        rf.addRow("GPU Status:", self.nvenc_badge)
        rf.addRow("Output Frame Rate:", self.fps_combo)
        rf.addRow("Output Directory:", out_dir_row)
        rf.addRow("Filename:", self.output_filename_input)
        rf.addRow(audio_spec_lbl)
        rf.addRow(btn_row)

        hist_card = QFrame()
        hist_card.setObjectName("PanelCard")
        hl = QVBoxLayout(hist_card)
        hl.setContentsMargins(12, 12, 12, 12)
        hl.setSpacing(8)
        hl_title = QLabel("Export History (Validated MP4 Outputs)")
        hl_title.setObjectName("SectionTitle")
        hl.addWidget(hl_title)

        self.export_history_table = QTableWidget(0, 7)
        self.export_history_table.setHorizontalHeaderLabels(
            ["Output File", "Encoder", "Resolution", "Duration", "Size", "Subtitles", "Status"]
        )
        self.export_history_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.export_history_table.verticalHeader().setVisible(False)
        eh = self.export_history_table.horizontalHeader()
        eh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col_i in range(1, 7):
            eh.setSectionResizeMode(col_i, QHeaderView.ResizeMode.ResizeToContents)
        hl.addWidget(self.export_history_table, 1)

        r_layout.addWidget(cfg_card, 1)
        r_layout.addWidget(hist_card, 1)
        render_scroll.setWidget(render_inner)
        render_outer = QVBoxLayout(render_tab)
        render_outer.setContentsMargins(0, 0, 0, 0)
        render_outer.addWidget(render_scroll)

        self.edit_tabs.addTab(render_tab, "Final MP4 Render & History")
        root.addWidget(self.edit_tabs, 1)

        self._refresh_style_preview()

    @staticmethod
    def _make_px_spin(prefix: str) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(0, 7680)
        spin.setPrefix(prefix)
        spin.setSpecialValueText(f"{prefix}0")
        return spin

    def _on_timeline_seek(self, sec: float) -> None:
        self.set_playhead_seconds(sec)
        self.seek_requested.emit(sec)

    def set_playhead_seconds(self, sec: float) -> None:
        self._playhead_seconds = max(0.0, float(sec))
        self.playhead_label.setText(
            f"Playhead: {format_timestamp(self._playhead_seconds, include_millis=False)}"
        )
        self.timeline.set_position(self._playhead_seconds)

    def _mark_trim_in(self) -> None:
        self.trim_start_spin.setValue(round(self._playhead_seconds, 2))

    def _mark_trim_out(self) -> None:
        self.trim_end_spin.setValue(round(self._playhead_seconds, 2))

    def _on_trim_changed(self) -> None:
        ts = self.trim_start_spin.value() or None
        te = self.trim_end_spin.value() or None
        self.timeline.set_trim_range(ts, te)
        self._emit_options()

    def _pick_sub_color(self) -> None:
        color = QColorDialog.getColor(QColor(self._sub_color), self, "Select Subtitle Text Color")
        if color.isValid():
            self._sub_color = color.name().upper()
            self.sub_color_btn.setText(f"Text {self._sub_color}")
            self._emit_options()

    def _pick_sub_bg_color(self) -> None:
        color = QColorDialog.getColor(QColor(self._sub_bg_color), self, "Select Subtitle Background")
        if color.isValid():
            self._sub_bg_color = color.name().upper()
            self.sub_bg_color_btn.setText(f"Bg {self._sub_bg_color}")
            self._emit_options()

    def _browse_bgm_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Background Music Track",
            "",
            "Audio Files (*.mp3 *.wav *.aac *.m4a *.flac *.ogg);;All Files (*.*)",
        )
        if path:
            self.bgm_path_input.setText(path)
            self._emit_options()

    def _browse_render_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Original Video",
            "",
            "Video Files (*.mp4 *.mkv *.mov *.avi *.webm);;All Files (*.*)",
        )
        if path:
            self.render_video_input.setText(path)

    def _on_narration_mode_changed(self) -> None:
        custom = str(self.narration_mode_combo.currentData() or "") == "custom_wav"
        self.custom_narration_input.setEnabled(custom)
        self.browse_narration_btn.setEnabled(custom)

    def _browse_custom_narration(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Khmer Narration Track",
            "",
            "Audio Files (*.wav *.mp3 *.aac *.m4a);;All Files (*.*)",
        )
        if path:
            self.custom_narration_input.setText(path)

    def _browse_custom_sub(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Subtitle File",
            "",
            "Subtitle Files (*.srt *.vtt *.json);;All Files (*.*)",
        )
        if path:
            self.custom_sub_input.setText(path)

    def _browse_output_dir(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self, "Select Output Directory", self.output_dir_input.text().strip()
        )
        if directory:
            self.output_dir_input.setText(directory)

    def set_nvenc_status(self, available: bool, message: str) -> None:
        self.nvenc_badge.setText(
            f"NVENC: Ready (h264_nvenc p4/hq CQ23)" if available else f"NVENC Unavailable ({message})"
        )
        self.nvenc_badge.setToolTip(message)

    def set_rendering_busy(self, busy: bool) -> None:
        self.render_final_btn.setDisabled(busy)
        self.render_final_btn.setText("Rendering..." if busy else "Render Final MP4")
        self.cancel_render_btn.setEnabled(busy)

    def set_export_history(self, rows: list[dict[str, object]]) -> None:
        from pathlib import Path as _Path

        self.export_history_table.setRowCount(len(rows))
        for r, entry in enumerate(rows):
            out_p = str(entry.get("output_path") or "")
            name = _Path(out_p).name if out_p else "-"
            size_b = int(entry.get("file_size_bytes") or 0)
            size_str = f"{size_b / (1024 * 1024):.2f} MB" if size_b > 0 else "-"
            dur_s = float(entry.get("duration_seconds") or 0.0)
            vals = [
                name,
                str(entry.get("encoder_used") or "-"),
                str(entry.get("resolution") or "-"),
                f"{dur_s:.2f}s" if dur_s > 0 else "-",
                size_str,
                str(entry.get("subtitle_mode") or "none"),
                str(entry.get("status") or "-"),
            ]
            for c, val in enumerate(vals):
                item = QTableWidgetItem(val)
                if c == 0 and out_p:
                    item.setToolTip(out_p)
                self.export_history_table.setItem(r, c, item)
        self.export_history_table.resizeRowsToContents()

    def build_render_job_config(self, segments: list[Segment]) -> RenderJobConfig:
        """Assemble RenderJobConfig from VideoEditorPage final render & edit controls."""
        opts = self.current_options()
        sub_mode = str(self.subtitle_mode_combo.currentData() or "none")
        if opts.burn_subtitles and sub_mode == "none":
            sub_mode = "burn_in"
        return RenderJobConfig(
            video_path=self.render_video_input.text().strip(),
            segments=list(segments),
            output_directory=self.output_dir_input.text().strip(),
            output_filename=self.output_filename_input.text().strip(),
            narration_mode=str(self.narration_mode_combo.currentData() or "project_tts"),
            custom_narration_path=self.custom_narration_input.text().strip(),
            subtitle_mode=sub_mode,
            custom_subtitle_path=self.custom_sub_input.text().strip(),
            encoder=str(self.encoder_combo.currentData() or "auto"),
            output_fps=float(self.fps_combo.currentData() or 0.0),
            audio_codec="aac",
            audio_bitrate="192k",
            audio_sample_rate=44100,
            edit_options=opts,
        )

    def _emit_final_render(self) -> None:
        self.final_render_requested.emit(self.build_render_job_config([]))

    def _clear_bgm(self) -> None:
        self.bgm_path_input.clear()
        self._emit_options()

    def _refresh_style_preview(self) -> None:
        bg = QColor(self._sub_bg_color)
        alpha = int(round((self.sub_bg_opacity_spin.value() / 100.0) * 255))
        preview_pt = max(11, min(26, int(round(self.sub_font_size_spin.value() * 0.65))))
        self.subtitle_style_preview.setStyleSheet(
            f"background-color: rgba({bg.red()}, {bg.green()}, {bg.blue()}, {alpha}); "
            f"color: {self._sub_color}; font-size: {preview_pt}px; font-weight: 600; "
            f"border-radius: 6px; padding: 6px 10px; border: 1px solid #263552;"
        )

    def current_options(self) -> VideoEditOptions:
        """Build a clean VideoEditOptions snapshot from the editing controls."""
        ts = self.trim_start_spin.value()
        te = self.trim_end_spin.value()
        return VideoEditOptions(
            playback_speed=round(self.speed_spin.value(), 2),
            trim_start_seconds=ts if ts > 0.0 else None,
            trim_end_seconds=te if te > 0.0 else None,
            crop_x=self.crop_x_spin.value(),
            crop_y=self.crop_y_spin.value(),
            crop_width=self.crop_w_spin.value(),
            crop_height=self.crop_h_spin.value(),
            resolution_preset=self.resolution_combo.currentText(),
            quality_mode=str(self.quality_mode_combo.currentData() or "final"),
            burn_subtitles=self.burn_subs_checkbox.isChecked(),
            subtitle_placement=self.sub_placement_combo.currentText(),
            subtitle_font_size=self.sub_font_size_spin.value(),
            subtitle_color=self._sub_color,
            subtitle_bg_color=self._sub_bg_color,
            subtitle_bg_opacity=self.sub_bg_opacity_spin.value(),
            subtitle_margin_v=self.sub_margin_v_spin.value(),
            original_volume=self.orig_vol_spin.value(),
            dub_volume=self.dub_vol_spin.value(),
            mute_original=self.mute_orig_checkbox.isChecked(),
            mute_dub=self.mute_dub_checkbox.isChecked(),
            dub_sync_offset_seconds=round(self.dub_sync_spin.value(), 2),
            audio_fade_in_seconds=round(self.fade_in_spin.value(), 2),
            audio_fade_out_seconds=round(self.fade_out_spin.value(), 2),
            bgm_path=self.bgm_path_input.text().strip(),
            bgm_volume=self.bgm_vol_spin.value(),
            bgm_loop=self.bgm_loop_checkbox.isChecked(),
            normalize_audio=self.normalize_checkbox.isChecked(),
        )

    def set_options(self, options: VideoEditOptions) -> None:
        """Restore non-destructive edit settings onto the editor controls."""
        self._loading = True
        try:
            self.trim_start_spin.setValue(float(options.trim_start_seconds or 0.0))
            self.trim_end_spin.setValue(float(options.trim_end_seconds or 0.0))
            self.speed_spin.setValue(max(0.25, min(4.0, float(options.playback_speed))))
            if self.resolution_combo.findText(options.resolution_preset) >= 0:
                self.resolution_combo.setCurrentText(options.resolution_preset)
            q_idx = self.quality_mode_combo.findData(options.quality_mode)
            if q_idx >= 0:
                self.quality_mode_combo.setCurrentIndex(q_idx)
            self.crop_x_spin.setValue(max(0, int(options.crop_x)))
            self.crop_y_spin.setValue(max(0, int(options.crop_y)))
            self.crop_w_spin.setValue(max(0, int(options.crop_width)))
            self.crop_h_spin.setValue(max(0, int(options.crop_height)))
            self.burn_subs_checkbox.setChecked(bool(options.burn_subtitles))
            if self.sub_placement_combo.findText(options.subtitle_placement) >= 0:
                self.sub_placement_combo.setCurrentText(options.subtitle_placement)
            self.sub_font_size_spin.setValue(max(12, min(64, int(options.subtitle_font_size))))
            self._sub_color = options.subtitle_color or "#FFFFFF"
            self.sub_color_btn.setText(f"Text {self._sub_color}")
            self._sub_bg_color = options.subtitle_bg_color or "#000000"
            self.sub_bg_color_btn.setText(f"Bg {self._sub_bg_color}")
            self.sub_bg_opacity_spin.setValue(max(0, min(100, int(options.subtitle_bg_opacity))))
            self.sub_margin_v_spin.setValue(max(0, min(200, int(options.subtitle_margin_v))))
            self.orig_vol_spin.setValue(max(0, min(200, int(options.original_volume))))
            self.mute_orig_checkbox.setChecked(bool(options.mute_original))
            self.dub_vol_spin.setValue(max(0, min(200, int(options.dub_volume))))
            self.mute_dub_checkbox.setChecked(bool(options.mute_dub))
            self.dub_sync_spin.setValue(float(options.dub_sync_offset_seconds))
            self.fade_in_spin.setValue(float(options.audio_fade_in_seconds))
            self.fade_out_spin.setValue(float(options.audio_fade_out_seconds))
            self.bgm_path_input.setText(options.bgm_path or "")
            self.bgm_vol_spin.setValue(max(0, min(150, int(options.bgm_volume))))
            self.bgm_loop_checkbox.setChecked(bool(options.bgm_loop))
            self.normalize_checkbox.setChecked(bool(options.normalize_audio))
            self.timeline.set_trim_range(options.trim_start_seconds, options.trim_end_seconds)
            self._refresh_style_preview()
        finally:
            self._loading = False
        self.edit_options_changed.emit(self.current_options())

    def _emit_options(self) -> None:
        self._refresh_style_preview()
        if not self._loading:
            self.edit_options_changed.emit(self.current_options())

    def update_state(
        self,
        video: VideoInfo | None,
        has_tts: bool,
        speed: float,
        mute_orig: bool,
        orig_vol: int,
        dub_vol: int,
        burn_subs: bool,
        segments: list[Segment] | None = None,
    ) -> None:
        opts = self.current_options()
        has_bgm = bool(opts.bgm_path)
        can_export = video is not None and (has_tts or not opts.mute_original or has_bgm)
        self.export_btn.setEnabled(can_export and (has_tts or has_bgm))
        self.preview_render_btn.setEnabled(video is not None)
        self.play_pause_btn.setEnabled(video is not None)
        if segments is not None:
            self.timeline.set_segments(segments)

        if video is None:
            self.timeline.set_duration(0.0)
            self.summary_label.setText(
                "No video imported yet. Import a video to configure timeline, crop, resize, subtitles, and audio mix."
            )
            return

        if not self.render_video_input.text().strip():
            self.render_video_input.setText(video.file_path)
        if not self.output_filename_input.text().strip():
            from pathlib import Path as _Path

            self.output_filename_input.setText(f"{_Path(video.file_path).stem}_khmer_final.mp4")

        self.timeline.set_duration(video.duration_seconds)
        mix = "Original Muted" if mute_orig else f"Original {orig_vol}%"
        dub_desc = "Muted" if opts.mute_dub else f"{dub_vol}%"
        qual_desc = "Preview (Fast 720p)" if opts.quality_mode == "preview" else "Final (High Quality)"
        self.summary_label.setText(
            f"Loaded Video: {video.file_name} ({video.resolution_label}, {format_timestamp(video.duration_seconds, include_millis=False)}) | Mode: {qual_desc}\n"
            f"Mix: {mix} + Khmer {dub_desc}"
            + (f" + BGM ({opts.bgm_volume}%)" if has_bgm else "")
            + f" | Speed: {opts.playback_speed:.2f}x | Res: {opts.resolution_preset} | Subs: {'Burn On' if burn_subs else 'Off'}"
        )
