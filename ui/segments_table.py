"""Right panel: Segments table (#, Start, End, Original, Khmer, Status)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.models import Segment, SegmentStatus
from utils.time_utils import format_timestamp

SEGMENT_COLUMNS = ["#", "Start", "End", "Original", "Khmer", "Status", "Preview"]
KHMER_COLUMN_INDEX = 4
STATUS_COLUMN_INDEX = 5
PREVIEW_COLUMN_INDEX = 6

_STATUS_COLORS = {
    SegmentStatus.PENDING: "#8B949E",
    SegmentStatus.TRANSCRIBED: "#79C0FF",
    SegmentStatus.TRANSLATED: "#D2A8FF",
    SegmentStatus.SYNTHESIZED: "#F2CC60",
    SegmentStatus.OK: "#56D364",
    SegmentStatus.OVERFLOW: "#F2CC60",
    SegmentStatus.DONE: "#56D364",
    SegmentStatus.ERROR: "#F85149",
}


class SegmentsTablePanel(QFrame):
    """Right panel displaying timed speech segments, editable Khmer, status, and audio preview."""

    segment_selected = Signal(float)  # start_seconds
    segments_changed = Signal(int)  # segment count
    segments_edited = Signal()  # emitted when user edits/adds/deletes subtitle rows
    tts_availability_changed = Signal(bool)  # True when >=1 segment has audio_path
    preview_audio_requested = Signal(int)  # segment index
    import_srt_requested = Signal()
    export_srt_requested = Signal()
    export_khmer_srt_requested = Signal()
    log_message = Signal(str, str)  # (level, message)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PanelCard")
        self.setMinimumWidth(420)
        self._segments: list[Segment] = []
        self._playing_index: int | None = None
        self._is_populating = False
        self._build_ui()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(14, 14, 14, 14)
        root_layout.setSpacing(10)

        header_row = QHBoxLayout()
        header = QLabel("Segments")
        header.setObjectName("PanelTitle")

        self.count_label = QLabel("0 segments")
        self.count_label.setObjectName("MutedLabel")

        self.import_srt_button = QPushButton("Import SRT")
        self.import_srt_button.setToolTip("Load timed segments from an .srt subtitle file.")
        self.import_srt_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.import_srt_button.clicked.connect(self.import_srt_requested.emit)

        self.export_srt_button = QPushButton("Export SRT")
        self.export_srt_button.setToolTip("Export current segments to an .srt subtitle file.")
        self.export_srt_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_srt_button.clicked.connect(self.export_srt_requested.emit)
        self.export_srt_button.setEnabled(False)

        self.export_khmer_srt_button = QPushButton("Khmer SRT")
        self.export_khmer_srt_button.setToolTip("Export Khmer translated subtitles to an .srt file.")
        self.export_khmer_srt_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_khmer_srt_button.clicked.connect(self.export_khmer_srt_requested.emit)
        self.export_khmer_srt_button.setEnabled(False)

        self.edit_row_button = QPushButton("Edit")
        self.edit_row_button.setToolTip("Edit selected subtitle timestamps, original text, and Khmer text.")
        self.edit_row_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.edit_row_button.clicked.connect(self.edit_selected_segment)
        self.edit_row_button.setEnabled(False)

        self.add_row_button = QPushButton("+ Row")
        self.add_row_button.setToolTip("Insert a new subtitle segment.")
        self.add_row_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.add_row_button.clicked.connect(self.add_empty_segment)

        self.delete_row_button = QPushButton("- Row")
        self.delete_row_button.setToolTip("Delete the selected subtitle segment.")
        self.delete_row_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.delete_row_button.clicked.connect(self.delete_selected_segment)
        self.delete_row_button.setEnabled(False)

        self.sample_button = QPushButton("Load Sample Rows")
        self.sample_button.setToolTip(
            "Populate sample UI rows to verify Khmer rendering and table layout."
        )
        self.sample_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sample_button.clicked.connect(self.load_sample_segments)

        self.clear_button = QPushButton("Clear")
        self.clear_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_button.clicked.connect(self.clear_segments)
        self.clear_button.setEnabled(False)

        header_row.addWidget(header)
        header_row.addSpacing(8)
        header_row.addWidget(self.count_label)
        header_row.addStretch(1)
        header_row.addWidget(self.import_srt_button)
        header_row.addWidget(self.export_srt_button)
        header_row.addWidget(self.export_khmer_srt_button)
        header_row.addWidget(self.edit_row_button)
        header_row.addWidget(self.add_row_button)
        header_row.addWidget(self.delete_row_button)
        header_row.addWidget(self.sample_button)
        header_row.addWidget(self.clear_button)
        root_layout.addLayout(header_row)

        self.table = QTableWidget(0, len(SEGMENT_COLUMNS))
        self.table.setHorizontalHeaderLabels(SEGMENT_COLUMNS)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.table.setWordWrap(True)
        self.table.verticalHeader().setVisible(False)
        self.table.cellClicked.connect(self._on_cell_clicked)
        self.table.itemChanged.connect(self._on_item_changed)

        header_view = self.table.horizontalHeader()
        header_view.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header_view.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header_view.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header_view.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        header_view.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        header_view.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        header_view.setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)

        root_layout.addWidget(self.table, 1)

        footer_hint = QLabel(
            "Tip: Click a row to seek video; double-click the Khmer column to edit."
        )
        footer_hint.setObjectName("MutedLabel")
        root_layout.addWidget(footer_hint)

    @staticmethod
    def _make_readonly(item: QTableWidgetItem) -> QTableWidgetItem:
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        return item

    def _build_status_item(self, seg: Segment) -> QTableWidgetItem:
        status_item = QTableWidgetItem(seg.status.value)
        status_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        status_color = _STATUS_COLORS.get(seg.status, "#C9D1D9")
        status_item.setForeground(QColor(status_color))
        seg_dur = max(0.0, seg.end_seconds - seg.start_seconds)
        if seg.status == SegmentStatus.OVERFLOW and seg.fitted_audio_duration > 0:
            status_item.setToolTip(
                f"Overflow: {seg.fitted_audio_duration:.2f}s > {seg_dur:.2f}s "
                f"(max {seg.speed_factor:.2f}x speed from {seg.raw_audio_duration:.2f}s). "
                "Shorten Khmer text and regenerate."
            )
        elif seg.status == SegmentStatus.OK and seg.fitted_audio_duration > 0:
            status_item.setToolTip(
                f"OK: {seg.fitted_audio_duration:.2f}s fits {seg_dur:.2f}s "
                f"(speed {seg.speed_factor:.2f}x)."
            )
        return self._make_readonly(status_item)

    @staticmethod
    def _has_valid_audio(seg: Segment) -> bool:
        return bool(seg.audio_path and Path(seg.audio_path).is_file())

    def _build_preview_widget(self, seg: Segment) -> QWidget:
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        btn = QPushButton("■" if self._playing_index == seg.index else "▶")
        btn.setObjectName("RowPreviewButton")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        has_audio = self._has_valid_audio(seg)
        btn.setEnabled(has_audio)
        btn.setToolTip(
            "Play or stop this segment's generated Khmer voice."
            if has_audio
            else "Generate Khmer voice first to preview audio."
        )
        seg_index = seg.index
        btn.clicked.connect(lambda _checked=False, idx=seg_index: self.preview_audio_requested.emit(idx))
        layout.addWidget(btn)
        return container

    def _populate_row(self, row: int, seg: Segment) -> None:
        idx_item = self._make_readonly(QTableWidgetItem(str(seg.index)))
        idx_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        start_item = self._make_readonly(
            QTableWidgetItem(format_timestamp(seg.start_seconds))
        )
        start_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        end_item = self._make_readonly(
            QTableWidgetItem(format_timestamp(seg.end_seconds))
        )
        end_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        orig_item = self._make_readonly(QTableWidgetItem(seg.original_text))

        khmer_item = QTableWidgetItem(seg.khmer_text)
        khmer_item.setFlags(khmer_item.flags() | Qt.ItemFlag.ItemIsEditable)
        khmer_item.setToolTip("Double-click to edit Khmer translation.")

        status_item = self._build_status_item(seg)

        self.table.setItem(row, 0, idx_item)
        self.table.setItem(row, 1, start_item)
        self.table.setItem(row, 2, end_item)
        self.table.setItem(row, 3, orig_item)
        self.table.setItem(row, KHMER_COLUMN_INDEX, khmer_item)
        self.table.setItem(row, STATUS_COLUMN_INDEX, status_item)
        self.table.setItem(
            row, PREVIEW_COLUMN_INDEX, self._make_readonly(QTableWidgetItem(""))
        )
        self.table.setCellWidget(row, PREVIEW_COLUMN_INDEX, self._build_preview_widget(seg))

    def _refresh_footer_state(self) -> None:
        count = len(self._segments)
        self.count_label.setText(f"{count} segment" if count == 1 else f"{count} segments")
        has_rows = count > 0
        self.clear_button.setEnabled(has_rows)
        self.export_srt_button.setEnabled(has_rows)
        self.export_khmer_srt_button.setEnabled(has_rows)
        self.edit_row_button.setEnabled(has_rows)
        self.delete_row_button.setEnabled(has_rows)
        self.segments_changed.emit(count)
        self.tts_availability_changed.emit(any(self._has_valid_audio(s) for s in self._segments))

    def add_empty_segment(self) -> None:
        """Append a new blank subtitle segment at the end of the timeline."""
        last_end = self._segments[-1].end_seconds if self._segments else 0.0
        new_seg = Segment(
            index=len(self._segments) + 1,
            start_seconds=round(last_end + 0.1 if self._segments else 0.0, 3),
            end_seconds=round(last_end + 2.5, 3),
            original_text="",
            khmer_text="",
            status=SegmentStatus.PENDING,
        )
        self.append_segment(new_seg)
        self.table.selectRow(len(self._segments) - 1)
        self.segments_edited.emit()

    def delete_selected_segment(self) -> None:
        """Remove the currently selected subtitle row and renumber remaining rows."""
        row = self.table.currentRow()
        if not (0 <= row < len(self._segments)):
            return
        del self._segments[row]
        for idx, seg in enumerate(self._segments, start=1):
            seg.index = idx
        self.set_segments(self._segments)
        self.segments_edited.emit()

    def edit_selected_segment(self) -> None:
        """Open a modal editor for the selected segment's timing and subtitle text."""
        row = self.table.currentRow()
        if row < 0 and self._segments:
            row = 0
        if not (0 <= row < len(self._segments)):
            return
        seg = self._segments[row]

        dlg = QDialog(self)
        dlg.setWindowTitle(f"Edit Subtitle Segment #{seg.index}")
        dlg.resize(480, 340)
        form = QFormLayout(dlg)

        start_spin = QDoubleSpinBox()
        start_spin.setRange(0.0, 86400.0)
        start_spin.setDecimals(3)
        start_spin.setValue(seg.start_seconds)

        end_spin = QDoubleSpinBox()
        end_spin.setRange(0.0, 86400.0)
        end_spin.setDecimals(3)
        end_spin.setValue(max(seg.start_seconds, seg.end_seconds))

        orig_edit = QPlainTextEdit(seg.original_text)
        orig_edit.setFixedHeight(80)
        khmer_edit = QPlainTextEdit(seg.khmer_text)
        khmer_edit.setFixedHeight(90)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)

        form.addRow("Start (s):", start_spin)
        form.addRow("End (s):", end_spin)
        form.addRow("Original:", orig_edit)
        form.addRow("Khmer:", khmer_edit)
        form.addRow(buttons)

        if dlg.exec() == QDialog.DialogCode.Accepted:
            seg.start_seconds = round(start_spin.value(), 3)
            seg.end_seconds = round(max(seg.start_seconds, end_spin.value()), 3)
            seg.original_text = orig_edit.toPlainText().strip()
            new_khmer = khmer_edit.toPlainText().strip()
            if new_khmer != seg.khmer_text:
                seg.khmer_text = new_khmer
                seg.audio_path = ""
                if new_khmer and seg.status in (SegmentStatus.PENDING, SegmentStatus.TRANSCRIBED):
                    seg.status = SegmentStatus.TRANSLATED
            self.set_segments(self._segments)
            self.table.selectRow(row)
            self.segments_edited.emit()

    def update_segment_item(self, updated: Segment) -> None:
        """Update a single segment row in place (used during live TTS synthesis)."""
        self.update_segments_batch([updated])

    def set_preview_playing_index(self, segment_index: int | None) -> None:
        """Update row preview button labels to indicate which segment is currently playing."""
        self._playing_index = segment_index
        for row, seg in enumerate(self._segments):
            widget = self.table.cellWidget(row, PREVIEW_COLUMN_INDEX)
            if widget is None:
                continue
            btn = widget.findChild(QPushButton)
            if btn is not None:
                btn.setText("■" if segment_index == seg.index else "▶")

    def segments(self) -> list[Segment]:
        """Return a shallow copy of the current segments list."""
        return list(self._segments)

    def set_segments(self, segments: list[Segment]) -> None:
        """Replace all rows in the segments table."""
        self._segments = list(segments)
        self._is_populating = True
        try:
            self.table.setRowCount(len(self._segments))
            for row, seg in enumerate(self._segments):
                self._populate_row(row, seg)
        finally:
            self._is_populating = False

        self.table.resizeRowsToContents()
        self._refresh_footer_state()

    def append_segment(self, segment: Segment) -> None:
        """Append a single segment row to the table."""
        row = len(self._segments)
        self._segments.append(segment)
        self._is_populating = True
        try:
            self.table.insertRow(row)
            self._populate_row(row, segment)
        finally:
            self._is_populating = False
        self.table.resizeRowToContents(row)
        self._refresh_footer_state()

    def update_segments_batch(self, updated_batch: list[Segment]) -> None:
        """Update Khmer text, status, and audio preview controls for segments in place."""
        row_by_index = {seg.index: row for row, seg in enumerate(self._segments)}
        self._is_populating = True
        updated_rows: list[int] = []
        try:
            for updated in updated_batch:
                row = row_by_index.get(updated.index)
                if row is None:
                    continue
                self._segments[row] = updated
                khmer_item = self.table.item(row, KHMER_COLUMN_INDEX)
                if khmer_item is not None:
                    khmer_item.setText(updated.khmer_text)
                self.table.setItem(
                    row, STATUS_COLUMN_INDEX, self._build_status_item(updated)
                )
                self.table.setCellWidget(
                    row, PREVIEW_COLUMN_INDEX, self._build_preview_widget(updated)
                )
                updated_rows.append(row)
        finally:
            self._is_populating = False

        for row in updated_rows:
            self.table.resizeRowToContents(row)
        self.tts_availability_changed.emit(any(self._has_valid_audio(s) for s in self._segments))

    def load_sample_segments(self) -> None:
        """Populate Phase 1 UI preview rows to verify table columns and Khmer script."""
        samples = [
            Segment(
                index=1,
                start_seconds=0.0,
                end_seconds=3.45,
                original_text="Welcome to Video Translator Studio.",
                khmer_text="សូមស្វាគមន៍មកកាន់កម្មវិធី Video Translator Studio។",
                status=SegmentStatus.DONE,
            ),
            Segment(
                index=2,
                start_seconds=3.50,
                end_seconds=7.80,
                original_text="This is a Phase 1 UI layout preview for Khmer dubbing.",
                khmer_text="នេះគឺជាផ្ទាំងសាកល្បងដំណាក់កាលទី ១ សម្រាប់ការបញ្ចូលសំឡេងជាភាសាខ្មែរ។",
                status=SegmentStatus.TRANSLATED,
            ),
            Segment(
                index=3,
                start_seconds=8.00,
                end_seconds=12.20,
                original_text="Speech recognition and TTS synthesis arrive in later phases.",
                khmer_text="មុខងារបម្លែងសំឡេង និងការបង្កើតសំឡេងនិយាយនឹងមកដល់ក្នុងដំណាក់កាលបន្ទាប់។",
                status=SegmentStatus.PENDING,
            ),
        ]
        self.set_segments(samples)
        self.log_message.emit("INFO", "Loaded 3 sample rows in the Segments table (UI preview).")

    def clear_segments(self) -> None:
        """Remove all rows from the segments table."""
        self.set_segments([])
        self.log_message.emit("INFO", "Cleared Segments table.")

    def _on_cell_clicked(self, row: int, _column: int) -> None:
        if 0 <= row < len(self._segments):
            self.segment_selected.emit(self._segments[row].start_seconds)

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._is_populating or item.column() != KHMER_COLUMN_INDEX:
            return
        row = item.row()
        if not (0 <= row < len(self._segments)):
            return

        seg = self._segments[row]
        new_text = item.text()
        if new_text == seg.khmer_text:
            return

        seg.khmer_text = new_text
        seg.audio_path = ""
        seg.raw_audio_duration = 0.0
        seg.fitted_audio_duration = 0.0
        seg.speed_factor = 1.0
        if new_text.strip() and seg.status in (
            SegmentStatus.PENDING,
            SegmentStatus.TRANSCRIBED,
            SegmentStatus.OK,
            SegmentStatus.OVERFLOW,
            SegmentStatus.ERROR,
        ):
            seg.status = SegmentStatus.TRANSLATED
        self._is_populating = True
        try:
            self.table.setItem(
                row, STATUS_COLUMN_INDEX, self._build_status_item(seg)
            )
            self.table.setCellWidget(
                row, PREVIEW_COLUMN_INDEX, self._build_preview_widget(seg)
            )
        finally:
            self._is_populating = False
        self.tts_availability_changed.emit(any(self._has_valid_audio(s) for s in self._segments))
        self.table.resizeRowToContents(row)
        self.segments_edited.emit()
