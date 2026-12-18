"""Specialized workspace pages: Website Story Translator, Media Library, History, Settings."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.models import Segment
from core.translator import get_default_prompt_path
from database.repository import ProjectRepository
from infrastructure.cuda_runtime import CudaInitStatus, GpuInferenceTestResult
from infrastructure.hardware import HardwareProfile, format_hardware_summary
from services.media_downloader import (
    MediaDownloadError,
    clean_temporary_storage,
    compute_file_sha256,
    delete_library_media_file,
    rename_library_media_file,
    summarize_media_storage,
    validate_media_source,
)


class WebsiteStoryPage(QWidget):
    """Extract stories from authorized public URLs or documents and translate to Khmer."""

    extract_url_requested = Signal(str)
    import_document_requested = Signal()
    story_text_applied = Signal(str)
    translate_requested = Signal()
    tts_requested = Signal()
    open_subtitles_requested = Signal()
    combine_visual_requested = Signal(str)
    open_workspace_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        title = QLabel("Website Story & Document Translator")
        title.setObjectName("PageTitle")
        subtitle = QLabel(
            "Extract publicly accessible stories (no paywall/DRM/CAPTCHA bypass) or import TXT, DOCX, PDF, and EPUB files."
        )
        subtitle.setObjectName("MutedLabel")
        subtitle.setWordWrap(True)
        root.addWidget(title)
        root.addWidget(subtitle)

        controls_card = QFrame()
        controls_card.setObjectName("PanelCard")
        c_layout = QVBoxLayout(controls_card)
        c_layout.setContentsMargins(14, 14, 14, 14)
        c_layout.setSpacing(10)

        url_row = QHBoxLayout()
        self.url_input = QLineEdit()
        self.url_input.setPlaceholderText("https://example.com/public-story-chapter")
        self.extract_btn = QPushButton("Extract Story")
        self.extract_btn.setObjectName("PrimaryButton")
        self.extract_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.extract_btn.clicked.connect(self._on_extract)

        self.import_doc_btn = QPushButton("Import TXT / DOCX / PDF / EPUB")
        self.import_doc_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.import_doc_btn.clicked.connect(self.import_document_requested.emit)

        url_row.addWidget(self.url_input, 1)
        url_row.addWidget(self.extract_btn)
        url_row.addWidget(self.import_doc_btn)
        c_layout.addLayout(url_row)

        action_row = QHBoxLayout()
        self.translate_btn = QPushButton("Translate Story to Khmer")
        self.translate_btn.setObjectName("TranslateButton")
        self.translate_btn.setEnabled(False)
        self.translate_btn.clicked.connect(self.translate_requested.emit)

        self.tts_btn = QPushButton("Generate Khmer Voice")
        self.tts_btn.setObjectName("TtsButton")
        self.tts_btn.setEnabled(False)
        self.tts_btn.clicked.connect(self.tts_requested.emit)

        self.subtitles_btn = QPushButton("Edit Subtitles")
        self.subtitles_btn.setEnabled(False)
        self.subtitles_btn.clicked.connect(self.open_subtitles_requested.emit)

        self.combine_visual_btn = QPushButton("Combine with Image/Video...")
        self.combine_visual_btn.setObjectName("ExportButton")
        self.combine_visual_btn.setEnabled(False)
        self.combine_visual_btn.clicked.connect(self._on_combine_visual_clicked)

        self.workspace_btn = QPushButton("Open in Segments Workspace")
        self.workspace_btn.clicked.connect(self.open_workspace_requested.emit)

        action_row.addWidget(self.translate_btn)
        action_row.addWidget(self.tts_btn)
        action_row.addWidget(self.subtitles_btn)
        action_row.addWidget(self.combine_visual_btn)
        action_row.addStretch(1)
        action_row.addWidget(self.workspace_btn)
        c_layout.addLayout(action_row)
        root.addWidget(controls_card)

        preview_card = QFrame()
        preview_card.setObjectName("PanelCard")
        p_layout = QVBoxLayout(preview_card)
        p_layout.setContentsMargins(14, 14, 14, 14)

        self.stack = QStackedWidget()
        self.empty_label = QLabel(
            "No story or document loaded yet. Enter a public story URL or import a document above."
        )
        self.empty_label.setObjectName("MutedLabel")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.story_tabs = QTabWidget()

        self.story_table = QTableWidget(0, 3)
        self.story_table.setHorizontalHeaderLabels(["#", "Original Story Line", "Khmer Translation"])
        self.story_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.story_table.verticalHeader().setVisible(False)
        self.story_table.setWordWrap(True)
        hdr = self.story_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)

        edit_tab = QWidget()
        e_layout = QVBoxLayout(edit_tab)
        e_layout.setContentsMargins(8, 8, 8, 8)
        e_layout.setSpacing(8)

        edit_hdr = QHBoxLayout()
        self.story_source_label = QLabel("Extracted / Imported Story Text")
        self.story_source_label.setObjectName("MutedLabel")
        self.apply_story_edit_btn = QPushButton("Apply Story Edits & Re-Segment")
        self.apply_story_edit_btn.setObjectName("PrimaryButton")
        self.apply_story_edit_btn.setEnabled(False)
        self.apply_story_edit_btn.clicked.connect(self._on_apply_story_edit)
        edit_hdr.addWidget(self.story_source_label, 1)
        edit_hdr.addWidget(self.apply_story_edit_btn)
        e_layout.addLayout(edit_hdr)

        self.story_text_editor = QPlainTextEdit()
        self.story_text_editor.setPlaceholderText(
            "Extracted story text appears here. Edit the original text if needed, then click 'Apply Story Edits & Re-Segment'."
        )
        self.story_text_editor.textChanged.connect(
            lambda: self.apply_story_edit_btn.setEnabled(bool(self.story_text_editor.toPlainText().strip()))
        )
        e_layout.addWidget(self.story_text_editor, 1)

        self.story_tabs.addTab(self.story_table, "Story Segments & Khmer")
        self.story_tabs.addTab(edit_tab, "Edit Extracted Story")

        self.stack.addWidget(self.empty_label)
        self.stack.addWidget(self.story_tabs)
        p_layout.addWidget(self.stack, 1)
        root.addWidget(preview_card, 1)

    def _on_extract(self) -> None:
        url = self.url_input.text().strip()
        if not url:
            QMessageBox.information(self, "Enter URL", "Please enter a public http/https story URL.")
            return
        self.extract_url_requested.emit(url)

    def _on_apply_story_edit(self) -> None:
        edited = self.story_text_editor.toPlainText().strip()
        if not edited:
            QMessageBox.warning(self, "Empty Story", "Story text cannot be empty.")
            return
        self.story_text_applied.emit(edited)

    def _on_combine_visual_clicked(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Authorized Image or Video Source",
            "",
            "Visual Sources (*.png *.jpg *.jpeg *.webp *.bmp *.mp4 *.mkv *.mov *.avi *.webm)",
        )
        if file_path:
            self.combine_visual_requested.emit(file_path)

    def set_story_text(self, title: str, source: str, raw_text: str) -> None:
        label_parts = [p for p in (title.strip(), source.strip()) if p]
        self.story_source_label.setText(" | ".join(label_parts) or "Extracted Story Text")
        self.story_text_editor.blockSignals(True)
        self.story_text_editor.setPlainText(raw_text)
        self.story_text_editor.blockSignals(False)
        self.apply_story_edit_btn.setEnabled(bool(raw_text.strip()))
        if raw_text.strip():
            self.stack.setCurrentIndex(1)

    def set_segments(self, segments: list[Segment]) -> None:
        has_segs = len(segments) > 0
        self.translate_btn.setEnabled(has_segs)
        self.tts_btn.setEnabled(has_segs)
        self.subtitles_btn.setEnabled(has_segs)
        self.combine_visual_btn.setEnabled(has_segs)
        if not has_segs:
            self.stack.setCurrentIndex(0)
            self.story_table.setRowCount(0)
            return
        self.stack.setCurrentIndex(1)
        if not self.story_text_editor.toPlainText().strip():
            self.set_story_text(
                "Story Segments",
                "",
                "\n".join(seg.original_text for seg in segments if seg.original_text.strip()),
            )
        self.story_table.setRowCount(len(segments))
        for row, seg in enumerate(segments):
            self.story_table.setItem(row, 0, QTableWidgetItem(str(seg.index)))
            self.story_table.setItem(row, 1, QTableWidgetItem(seg.original_text))
            self.story_table.setItem(row, 2, QTableWidgetItem(seg.khmer_text))
        self.story_table.resizeRowsToContents()


class MediaLibraryPage(QWidget):
    """Authorized media downloader, history tracker, duplicate detector, and storage manager."""

    download_requested = Signal(str, bool)  # (url, authorized)
    download_configured_requested = Signal(str, bool, str, int, bool)  # (url, auth, filename, max_mb, dedup)
    cancel_download_requested = Signal()
    import_local_video_requested = Signal()
    load_video_requested = Signal(str)

    def __init__(
        self,
        storage_dir: Path,
        repo: ProjectRepository | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._storage_dir = storage_dir
        self._repo = repo
        self._file_paths: list[str] = []
        self._history_ids: list[int] = []
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        title = QLabel("Media Library & Authorized Downloader")
        title.setObjectName("PageTitle")
        root.addWidget(title)

        dl_card = QFrame()
        dl_card.setObjectName("PanelCard")
        dl_layout = QVBoxLayout(dl_card)
        dl_layout.setContentsMargins(14, 14, 14, 14)
        dl_layout.setSpacing(8)

        dl_title = QLabel("Download User-Authorized Media (No DRM / No Security Bypass)")
        dl_title.setObjectName("PanelTitle")
        dl_layout.addWidget(dl_title)

        url_row = QHBoxLayout()
        self.url_input = QLineEdit()
        self.url_input.setPlaceholderText("https://... (direct MP4/audio or permitted public media page)")
        self.url_input.textChanged.connect(self._on_url_text_changed)

        self.download_btn = QPushButton("Download Media")
        self.download_btn.setObjectName("PrimaryButton")
        self.download_btn.clicked.connect(self._on_download)

        self.cancel_download_btn = QPushButton("Cancel")
        self.cancel_download_btn.setEnabled(False)
        self.cancel_download_btn.clicked.connect(self.cancel_download_requested.emit)

        self.import_local_btn = QPushButton("Import Local Video...")
        self.import_local_btn.clicked.connect(self.import_local_video_requested.emit)

        url_row.addWidget(self.url_input, 1)
        url_row.addWidget(self.download_btn)
        url_row.addWidget(self.cancel_download_btn)
        url_row.addWidget(self.import_local_btn)
        dl_layout.addLayout(url_row)

        opts_row = QHBoxLayout()
        self.filename_input = QLineEdit()
        self.filename_input.setPlaceholderText("Optional custom filename (e.g. drama_ep01.mp4)")

        max_lbl = QLabel("Max size:")
        self.max_size_spin = QSpinBox()
        self.max_size_spin.setRange(10, 20480)
        self.max_size_spin.setValue(2048)
        self.max_size_spin.setSuffix(" MB")

        self.dedup_checkbox = QCheckBox("Skip duplicate downloads (URL / SHA-256)")
        self.dedup_checkbox.setChecked(True)

        opts_row.addWidget(QLabel("Save as:"))
        opts_row.addWidget(self.filename_input, 1)
        opts_row.addWidget(max_lbl)
        opts_row.addWidget(self.max_size_spin)
        opts_row.addWidget(self.dedup_checkbox)
        dl_layout.addLayout(opts_row)

        self.source_hint_label = QLabel(
            "Enter an HTTP/HTTPS URL you own or have legal permission to download."
        )
        self.source_hint_label.setObjectName("MutedLabel")
        self.source_hint_label.setWordWrap(True)
        dl_layout.addWidget(self.source_hint_label)

        self.auth_checkbox = QCheckBox(
            "I confirm I own or am legally authorized to download this non-DRM media."
        )
        dl_layout.addWidget(self.auth_checkbox)

        prog_row = QHBoxLayout()
        self.download_progress = QProgressBar()
        self.download_progress.setRange(0, 100)
        self.download_progress.setValue(0)
        self.download_progress.setTextVisible(True)
        self.download_status_label = QLabel("Idle")
        self.download_status_label.setObjectName("MutedLabel")
        prog_row.addWidget(self.download_progress, 1)
        prog_row.addWidget(self.download_status_label)
        dl_layout.addLayout(prog_row)

        self.blocked_banner = QFrame()
        self.blocked_banner.setObjectName("ErrorBanner")
        self.blocked_banner.setVisible(False)
        bb_layout = QHBoxLayout(self.blocked_banner)
        bb_layout.setContentsMargins(10, 8, 10, 8)
        self.blocked_label = QLabel("")
        self.blocked_label.setWordWrap(True)
        self.blocked_import_btn = QPushButton("Import Authorized Local Video...")
        self.blocked_import_btn.setObjectName("PrimaryButton")
        self.blocked_import_btn.clicked.connect(self.import_local_video_requested.emit)
        bb_layout.addWidget(self.blocked_label, 1)
        bb_layout.addWidget(self.blocked_import_btn)
        dl_layout.addWidget(self.blocked_banner)

        root.addWidget(dl_card)

        lib_card = QFrame()
        lib_card.setObjectName("PanelCard")
        lib_layout = QVBoxLayout(lib_card)
        lib_layout.setContentsMargins(14, 14, 14, 14)
        lib_layout.setSpacing(8)

        self.storage_summary_label = QLabel("Storage: scanning workspace...")
        self.storage_summary_label.setObjectName("MutedLabel")
        lib_layout.addWidget(self.storage_summary_label)

        self.library_tabs = QTabWidget()

        # Tab 1: Workspace Media Library
        files_tab = QWidget()
        f_layout = QVBoxLayout(files_tab)
        f_layout.setContentsMargins(4, 8, 4, 4)
        f_layout.setSpacing(8)

        hdr_row = QHBoxLayout()
        self.load_btn = QPushButton("Load in Video Translator")
        self.load_btn.setEnabled(False)
        self.load_btn.clicked.connect(self._on_load_selected)

        self.rename_btn = QPushButton("Rename...")
        self.rename_btn.setEnabled(False)
        self.rename_btn.clicked.connect(self._on_rename_selected)

        self.delete_btn = QPushButton("Delete")
        self.delete_btn.setEnabled(False)
        self.delete_btn.clicked.connect(self._on_delete_selected)

        self.find_dups_btn = QPushButton("Find Duplicates")
        self.find_dups_btn.clicked.connect(self._on_find_duplicates)

        self.clean_storage_btn = QPushButton("Clean Temp / Cache")
        self.clean_storage_btn.clicked.connect(self._on_clean_storage)

        open_dir_btn = QPushButton("Open Folder")
        open_dir_btn.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._storage_dir)))
        )

        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh)

        hdr_row.addWidget(self.load_btn)
        hdr_row.addWidget(self.rename_btn)
        hdr_row.addWidget(self.delete_btn)
        hdr_row.addStretch(1)
        hdr_row.addWidget(self.find_dups_btn)
        hdr_row.addWidget(self.clean_storage_btn)
        hdr_row.addWidget(open_dir_btn)
        hdr_row.addWidget(refresh_btn)
        f_layout.addLayout(hdr_row)

        self.stack = QStackedWidget()
        self.empty_label = QLabel(
            "No downloaded, imported, or exported media files in storage yet."
        )
        self.empty_label.setObjectName("MutedLabel")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["File Name", "Folder", "Size (MB)", "SHA-256", "Path"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.itemSelectionChanged.connect(self._on_library_selection_changed)
        th = self.table.horizontalHeader()
        th.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)

        self.stack.addWidget(self.empty_label)
        self.stack.addWidget(self.table)
        f_layout.addWidget(self.stack, 1)

        # Tab 2: Download History (SQLite)
        hist_tab = QWidget()
        h_layout = QVBoxLayout(hist_tab)
        h_layout.setContentsMargins(4, 8, 4, 4)
        h_layout.setSpacing(8)

        hist_hdr = QHBoxLayout()
        self.remove_history_btn = QPushButton("Remove Selected Entry")
        self.remove_history_btn.setEnabled(False)
        self.remove_history_btn.clicked.connect(self._on_remove_history_selected)
        hist_refresh_btn = QPushButton("Refresh History")
        hist_refresh_btn.clicked.connect(self.refresh)
        hist_hdr.addStretch(1)
        hist_hdr.addWidget(self.remove_history_btn)
        hist_hdr.addWidget(hist_refresh_btn)
        h_layout.addLayout(hist_hdr)

        self.history_table = QTableWidget(0, 6)
        self.history_table.setHorizontalHeaderLabels(
            ["Status", "Filename / Title", "Method", "Size (MB)", "URL / Notes", "Recorded"]
        )
        self.history_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.history_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.history_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.itemSelectionChanged.connect(
            lambda: self.remove_history_btn.setEnabled(
                0 <= self.history_table.currentRow() < len(self._history_ids)
            )
        )
        hh = self.history_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        h_layout.addWidget(self.history_table, 1)

        self.library_tabs.addTab(files_tab, "Media Library")
        self.library_tabs.addTab(hist_tab, "Download History")
        lib_layout.addWidget(self.library_tabs, 1)
        root.addWidget(lib_card, 1)

    def _on_url_text_changed(self, text: str) -> None:
        raw = text.strip()
        self.blocked_banner.setVisible(False)
        if not raw:
            self.source_hint_label.setText(
                "Enter an HTTP/HTTPS URL you own or have legal permission to download."
            )
            return
        try:
            # Skip live DNS lookup while typing; strict DNS verification runs on download.
            info = validate_media_source(
                raw,
                custom_filename=self.filename_input.text(),
                dns_resolver=lambda _h: [],
            )
            mode = "Direct media stream" if info.source_kind == "direct_http" else "Public media page (official yt-dlp extractor)"
            self.source_hint_label.setText(
                f"Valid URL ({mode}) -> suggested filename: {info.suggested_filename}"
            )
        except Exception as exc:
            self.source_hint_label.setText(f"Source blocked/invalid: {exc}")

    def _on_library_selection_changed(self) -> None:
        has_sel = 0 <= self.table.currentRow() < len(self._file_paths)
        self.load_btn.setEnabled(has_sel)
        self.rename_btn.setEnabled(has_sel)
        self.delete_btn.setEnabled(has_sel)

    def set_download_busy(self, busy: bool) -> None:
        self.download_btn.setEnabled(not busy)
        self.cancel_download_btn.setEnabled(busy)
        if busy:
            self.blocked_banner.setVisible(False)

    def set_download_progress(self, pct: int, message: str) -> None:
        self.download_progress.setValue(max(0, min(100, int(pct))))
        self.download_status_label.setText(message)

    def show_restricted_notice(self, message: str) -> None:
        self.blocked_label.setText(
            f"{message}\nYou can import a local video file you already have permission to use."
        )
        self.blocked_banner.setVisible(True)
        self.download_status_label.setText("Source restricted")

    def _on_download(self) -> None:
        url = self.url_input.text().strip()
        if not url:
            QMessageBox.information(self, "Enter URL", "Please enter a media URL.")
            return
        self.blocked_banner.setVisible(False)
        self.download_requested.emit(url, self.auth_checkbox.isChecked())
        self.download_configured_requested.emit(
            url,
            self.auth_checkbox.isChecked(),
            self.filename_input.text().strip(),
            self.max_size_spin.value(),
            self.dedup_checkbox.isChecked(),
        )

    def _on_load_selected(self) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self._file_paths):
            self.load_video_requested.emit(self._file_paths[row])

    def _on_rename_selected(self) -> None:
        row = self.table.currentRow()
        if not (0 <= row < len(self._file_paths)):
            return
        old_path = Path(self._file_paths[row])
        new_name, ok = QInputDialog.getText(
            self, "Rename Media File", "New filename:", text=old_path.name
        )
        if not ok or not new_name.strip():
            return
        try:
            rename_library_media_file(old_path, new_name.strip(), repo=self._repo)
            self.refresh()
        except Exception as exc:
            QMessageBox.warning(self, "Rename Failed", str(exc))

    def _on_delete_selected(self) -> None:
        row = self.table.currentRow()
        if not (0 <= row < len(self._file_paths)):
            return
        target = Path(self._file_paths[row])
        reply = QMessageBox.question(
            self,
            "Delete Media File",
            f"Delete '{target.name}' from workspace storage?\n({target})",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            delete_library_media_file(target)
            self.refresh()

    def _on_find_duplicates(self) -> None:
        if not self._file_paths:
            QMessageBox.information(self, "Check Duplicates", "Media Library is empty.")
            return
        by_hash: dict[str, list[Path]] = {}
        for p_str in self._file_paths:
            p = Path(p_str)
            if p.is_file():
                digest = compute_file_sha256(p)
                by_hash.setdefault(digest, []).append(p)
        dups = [paths for paths in by_hash.values() if len(paths) > 1]
        if not dups:
            QMessageBox.information(
                self, "No Duplicates Found", "All media files in workspace storage are unique."
            )
            return
        lines = []
        for group in dups:
            lines.append(" • " + " == ".join(f"{p.name} ({p.parent.name})" for p in group))
        QMessageBox.information(
            self,
            f"Found {len(dups)} Duplicate Group(s)",
            "Identical SHA-256 media files detected:\n\n" + "\n".join(lines),
        )

    def _on_clean_storage(self) -> None:
        removed, freed = clean_temporary_storage(self._storage_dir)
        self.refresh()
        QMessageBox.information(
            self,
            "Storage Cleaned",
            f"Removed {removed} temporary/cache file(s), freeing {freed / (1024 * 1024):.2f} MB.",
        )

    def _on_remove_history_selected(self) -> None:
        row = self.history_table.currentRow()
        if self._repo is not None and 0 <= row < len(self._history_ids):
            self._repo.delete_download_history_entry(self._history_ids[row])
            self.refresh()

    def refresh(self) -> None:
        exts = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".mp3", ".wav", ".m4a"}
        files: list[Path] = []
        if self._storage_dir.is_dir():
            for p in sorted(self._storage_dir.rglob("*"), key=lambda x: x.stat().st_mtime, reverse=True):
                if p.is_file() and p.suffix.lower() in exts:
                    files.append(p)
        self._file_paths = [str(p) for p in files]

        summary = summarize_media_storage(self._storage_dir)
        self.storage_summary_label.setText(
            f"Files: {summary.media_file_count} | "
            f"Used: {summary.total_bytes / (1024 * 1024):.2f} MB "
            f"(Downloads: {summary.downloads_bytes / (1024 * 1024):.2f} MB, "
            f"Exports: {summary.exports_bytes / (1024 * 1024):.2f} MB, "
            f"Temp/Cache: {summary.cache_temp_bytes / (1024 * 1024):.2f} MB) | "
            f"Free Disk: {summary.free_disk_bytes / (1024 ** 3):.1f} GB"
        )

        hash_by_path: dict[str, str] = {}
        if self._repo is not None:
            for item in self._repo.list_download_history(limit=200):
                if item["local_path"] and item["sha256_hash"]:
                    hash_by_path[item["local_path"]] = item["sha256_hash"]

        if not files:
            self.stack.setCurrentIndex(0)
            self.table.setRowCount(0)
            self.load_btn.setEnabled(False)
            self.rename_btn.setEnabled(False)
            self.delete_btn.setEnabled(False)
        else:
            self.stack.setCurrentIndex(1)
            self.table.setRowCount(len(files))
            for row, p in enumerate(files):
                size_bytes = p.stat().st_size
                size_mb = size_bytes / (1024**2)
                digest = hash_by_path.get(str(p), "")
                if not digest and size_bytes <= 25 * 1024 * 1024:
                    digest = compute_file_sha256(p)
                self.table.setItem(row, 0, QTableWidgetItem(p.name))
                self.table.setItem(row, 1, QTableWidgetItem(p.parent.name))
                self.table.setItem(row, 2, QTableWidgetItem(f"{size_mb:.2f}"))
                self.table.setItem(row, 3, QTableWidgetItem(digest[:12] if digest else "—"))
                self.table.setItem(row, 4, QTableWidgetItem(str(p)))

        if self._repo is not None:
            rows = self._repo.list_download_history(limit=50)
            self._history_ids = [int(r["id"]) for r in rows]
            self.history_table.setRowCount(len(rows))
            for r_idx, item in enumerate(rows):
                size_mb = int(item.get("file_size_bytes") or 0) / (1024**2)
                created = item.get("created_at")
                ts_str = created.strftime("%Y-%m-%d %H:%M") if hasattr(created, "strftime") else ""
                note = item.get("error_message") or item.get("url") or ""
                self.history_table.setItem(r_idx, 0, QTableWidgetItem(str(item["status"])))
                self.history_table.setItem(
                    r_idx, 1, QTableWidgetItem(item.get("filename") or item.get("title") or "")
                )
                self.history_table.setItem(r_idx, 2, QTableWidgetItem(item.get("source_kind") or ""))
                self.history_table.setItem(r_idx, 3, QTableWidgetItem(f"{size_mb:.2f}"))
                self.history_table.setItem(r_idx, 4, QTableWidgetItem(note))
                self.history_table.setItem(r_idx, 5, QTableWidgetItem(ts_str))


class HistoryPage(QWidget):
    """Persistent SQLite project list and processing job history with recovery."""

    open_project_requested = Signal(int)

    def __init__(self, repo: ProjectRepository, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._repo = repo
        self._project_ids: list[int] = []
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        hdr = QHBoxLayout()
        title = QLabel("Projects & Processing History")
        title.setObjectName("PageTitle")
        self.open_btn = QPushButton("Open / Recover Project")
        self.open_btn.setObjectName("PrimaryButton")
        self.open_btn.setEnabled(False)
        self.open_btn.clicked.connect(self._on_open)

        self.delete_btn = QPushButton("Delete Project")
        self.delete_btn.setEnabled(False)
        self.delete_btn.clicked.connect(self._on_delete)

        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh)

        hdr.addWidget(title)
        hdr.addStretch(1)
        hdr.addWidget(self.open_btn)
        hdr.addWidget(self.delete_btn)
        hdr.addWidget(refresh_btn)
        root.addLayout(hdr)

        proj_card = QFrame()
        proj_card.setObjectName("PanelCard")
        p_layout = QVBoxLayout(proj_card)
        p_layout.setContentsMargins(14, 14, 14, 14)

        self.proj_stack = QStackedWidget()
        self.proj_empty = QLabel("No saved projects found in SQLite.")
        self.proj_empty.setObjectName("MutedLabel")
        self.proj_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.proj_table = QTableWidget(0, 6)
        self.proj_table.setHorizontalHeaderLabels(
            ["ID", "Name", "Type", "Segments", "Status", "Last Stage"]
        )
        self.proj_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.proj_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.proj_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.proj_table.verticalHeader().setVisible(False)
        self.proj_table.itemSelectionChanged.connect(self._on_selection)
        ph = self.proj_table.horizontalHeader()
        ph.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        ph.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        ph.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        ph.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        ph.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        ph.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)

        self.proj_stack.addWidget(self.proj_empty)
        self.proj_stack.addWidget(self.proj_table)
        p_layout.addWidget(self.proj_stack)
        root.addWidget(proj_card, 1)

        job_card = QFrame()
        job_card.setObjectName("PanelCard")
        j_layout = QVBoxLayout(job_card)
        j_layout.setContentsMargins(14, 14, 14, 14)
        j_title = QLabel("Job Execution Log")
        j_title.setObjectName("PanelTitle")
        j_layout.addWidget(j_title)

        self.job_stack = QStackedWidget()
        self.job_empty = QLabel("No processing jobs recorded yet.")
        self.job_empty.setObjectName("MutedLabel")
        self.job_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.job_table = QTableWidget(0, 5)
        self.job_table.setHorizontalHeaderLabels(
            ["Job", "Project", "Stage", "Status", "Message"]
        )
        self.job_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.job_table.verticalHeader().setVisible(False)
        jh = self.job_table.horizontalHeader()
        jh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        jh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        jh.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        jh.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        jh.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)

        self.job_stack.addWidget(self.job_empty)
        self.job_stack.addWidget(self.job_table)
        j_layout.addWidget(self.job_stack)
        root.addWidget(job_card, 1)

    def refresh(self) -> None:
        projects = self._repo.list_projects()
        self._project_ids = [p.id for p in projects]
        if not projects:
            self.proj_stack.setCurrentIndex(0)
            self.open_btn.setEnabled(False)
            self.delete_btn.setEnabled(False)
        else:
            self.proj_stack.setCurrentIndex(1)
            self.proj_table.setRowCount(len(projects))
            for row, p in enumerate(projects):
                for col, val in enumerate(
                    [str(p.id), p.name, p.source_type, str(p.segment_count), p.status, p.last_completed_stage or "-"]
                ):
                    item = QTableWidgetItem(val)
                    if col != 1:
                        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.proj_table.setItem(row, col, item)
            self._on_selection()

        jobs = self._repo.list_history(limit=100)
        if not jobs:
            self.job_stack.setCurrentIndex(0)
        else:
            self.job_stack.setCurrentIndex(1)
            self.job_table.setRowCount(len(jobs))
            for row, j in enumerate(jobs):
                for col, val in enumerate(
                    [str(j.id), j.project_name, j.stage, f"{j.status} ({j.progress_percent}%)", j.message]
                ):
                    self.job_table.setItem(row, col, QTableWidgetItem(val))

    def _on_selection(self) -> None:
        valid = 0 <= self.proj_table.currentRow() < len(self._project_ids)
        self.open_btn.setEnabled(valid)
        self.delete_btn.setEnabled(valid)

    def _on_open(self) -> None:
        row = self.proj_table.currentRow()
        if 0 <= row < len(self._project_ids):
            self.open_project_requested.emit(self._project_ids[row])

    def _on_delete(self) -> None:
        row = self.proj_table.currentRow()
        if 0 <= row < len(self._project_ids):
            self._repo.delete_project(self._project_ids[row])
            self.refresh()


class AppSettingsPage(QWidget):
    """Full-page application settings: CUDA diagnostics, Test GPU, explicit fallback & prompt editor."""

    test_gpu_requested = Signal()
    refresh_cuda_requested = Signal()
    cpu_fallback_toggled = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._build_ui()
        self.reload_prompt()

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

        title = QLabel("Settings & CUDA Diagnostics")
        title.setObjectName("PageTitle")
        root.addWidget(title)

        hw_card = QFrame()
        hw_card.setObjectName("PanelCard")
        hw_layout = QVBoxLayout(hw_card)
        hw_layout.setContentsMargins(14, 14, 14, 14)
        hw_layout.setSpacing(8)

        hw_hdr = QHBoxLayout()
        hw_title = QLabel("Faster-Whisper CUDA, cuBLAS & cuDNN Diagnostics")
        hw_title.setObjectName("PanelTitle")
        self.test_gpu_btn = QPushButton("Test GPU (large-v3-turbo CUDA)")
        self.test_gpu_btn.setObjectName("PrimaryButton")
        self.test_gpu_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.test_gpu_btn.clicked.connect(self.test_gpu_requested.emit)

        self.refresh_cuda_btn = QPushButton("Refresh Diagnostics")
        self.refresh_cuda_btn.clicked.connect(self.refresh_cuda_requested.emit)

        hw_hdr.addWidget(hw_title)
        hw_hdr.addStretch(1)
        hw_hdr.addWidget(self.refresh_cuda_btn)
        hw_hdr.addWidget(self.test_gpu_btn)
        hw_layout.addLayout(hw_hdr)

        self.hw_details = QLabel("Detecting hardware profile...")
        self.hw_details.setObjectName("MutedLabel")
        self.hw_details.setWordWrap(True)
        hw_layout.addWidget(self.hw_details)

        self.cuda_diag_box = QPlainTextEdit()
        self.cuda_diag_box.setReadOnly(True)
        self.cuda_diag_box.setMinimumHeight(170)
        self.cuda_diag_box.setPlainText("Initializing Windows CUDA DLL discovery...")
        hw_layout.addWidget(self.cuda_diag_box)

        opt_row = QHBoxLayout()
        self.explicit_cpu_fallback_check = QCheckBox(
            "Explicit CPU fallback (int8): allow falling back to CPU when CUDA DLLs are missing or GPU inference fails"
        )
        self.explicit_cpu_fallback_check.toggled.connect(self.cpu_fallback_toggled.emit)
        self.gpu_test_status_label = QLabel("GPU Verification: Not tested yet (never assumed active)")
        self.gpu_test_status_label.setObjectName("MutedLabel")
        opt_row.addWidget(self.explicit_cpu_fallback_check, 1)
        opt_row.addWidget(self.gpu_test_status_label)
        hw_layout.addLayout(opt_row)

        root.addWidget(hw_card)

        prompt_card = QFrame()
        prompt_card.setObjectName("PanelCard")
        p_layout = QVBoxLayout(prompt_card)
        p_layout.setContentsMargins(14, 14, 14, 14)
        p_layout.setSpacing(8)

        p_hdr = QHBoxLayout()
        p_title = QLabel("Khmer Translation System Prompt (prompts/translate.txt)")
        p_title.setObjectName("PanelTitle")
        reload_btn = QPushButton("Reload")
        reload_btn.clicked.connect(self.reload_prompt)
        save_btn = QPushButton("Save Prompt")
        save_btn.setObjectName("PrimaryButton")
        save_btn.clicked.connect(self.save_prompt)
        p_hdr.addWidget(p_title)
        p_hdr.addStretch(1)
        p_hdr.addWidget(reload_btn)
        p_hdr.addWidget(save_btn)
        p_layout.addLayout(p_hdr)

        self.prompt_editor = QPlainTextEdit()
        self.prompt_editor.setMinimumHeight(240)
        p_layout.addWidget(self.prompt_editor, 1)
        root.addWidget(prompt_card, 1)

        scroll.setWidget(content)
        outer.addWidget(scroll)

    def update_hardware_info(
        self,
        profile: HardwareProfile,
        ffmpeg_ok: bool,
        ffmpeg_msg: str,
        cuda_status: CudaInitStatus | None = None,
    ) -> None:
        missing_txt = "; ".join(profile.missing_cuda_dlls) if profile.missing_cuda_dlls else "None"
        self.hw_details.setText(
            f"{format_hardware_summary(profile)}\n"
            f"FFmpeg: {'Ready — ' + ffmpeg_msg if ffmpeg_ok else 'Missing — ' + ffmpeg_msg}\n"
            f"CUDA DLLs: cuBLAS={'OK' if profile.cublas_available else 'Missing'}, "
            f"cuDNN={'OK' if profile.cudnn_available else 'Missing'} | "
            f"Missing: {missing_txt}"
        )
        if cuda_status is not None:
            self.cuda_diag_box.setPlainText(cuda_status.format_diagnostic_report())

    def set_gpu_test_busy(self, busy: bool) -> None:
        self.test_gpu_btn.setEnabled(not busy)
        self.test_gpu_btn.setText(
            "Testing large-v3-turbo CUDA..." if busy else "Test GPU (large-v3-turbo CUDA)"
        )

    def apply_gpu_test_result(
        self,
        result: GpuInferenceTestResult,
        *,
        cpu_name: str = "CPU",
    ) -> None:
        self.cuda_diag_box.setPlainText(result.diagnostic.format_diagnostic_report())
        if result.verified_gpu_active:
            gpu_label = result.diagnostic.gpu_name or "NVIDIA GPU"
            self.gpu_test_status_label.setText(
                f"GPU: {gpu_label} (CUDA, {result.actual_compute_type}) — verified in {result.elapsed_seconds:.2f}s"
            )
        elif result.success:
            self.gpu_test_status_label.setText(
                f"CPU: {cpu_name} ({result.actual_compute_type}) — explicit fallback verified"
            )
        else:
            self.gpu_test_status_label.setText(
                f"CPU: {cpu_name} (int8) — CUDA test failed ({result.actual_device})"
            )

    def set_verified_device_from_transcription(
        self,
        device: str,
        compute_type: str,
        *,
        gpu_name: str = "NVIDIA GPU",
        cpu_name: str = "CPU",
    ) -> None:
        if device == "cuda":
            self.gpu_test_status_label.setText(
                f"GPU: {gpu_name} (CUDA, {compute_type or 'float16'}) — verified by transcription"
            )
        else:
            self.gpu_test_status_label.setText(
                f"CPU: {cpu_name} ({compute_type or 'int8'}) — active transcription device"
            )

    def reload_prompt(self) -> None:
        path = get_default_prompt_path()
        if path.is_file():
            self.prompt_editor.setPlainText(path.read_text(encoding="utf-8"))

    def save_prompt(self) -> None:
        path = get_default_prompt_path()
        text = self.prompt_editor.toPlainText().strip()
        if not text:
            QMessageBox.warning(self, "Empty Prompt", "Translation prompt cannot be empty.")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
        QMessageBox.information(self, "Saved", f"Updated translation prompt:\n{path}")
