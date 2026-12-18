"""Left panel: Import Video button, media info summary, and dubbing settings."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.models import StudioSettings, VideoInfo
from core.translator import DEFAULT_GEMINI_MODEL
from core.tts import TTS_PROVIDERS, voices_for_provider
from infrastructure.credentials import get_gemini_api_key, set_gemini_api_key
from services.translation.base import PROVIDER_LABELS
from utils.config_helper import load_local_settings, save_local_settings
from utils.time_utils import format_file_size, format_timestamp


class SettingsPanel(QFrame):
    """Left panel containing content import, AI pipeline, editing, and project controls."""

    import_requested = Signal()
    extract_audio_requested = Signal()
    import_document_requested = Signal()
    extract_story_requested = Signal()
    download_media_requested = Signal()
    projects_requested = Signal()
    transcribe_requested = Signal()
    translate_requested = Signal()
    generate_tts_requested = Signal()
    export_video_requested = Signal()
    glossary_requested = Signal()
    settings_changed = Signal(object)  # StudioSettings

    def __init__(
        self,
        parent: QWidget | None = None,
        config_path: Path | str | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("PanelCard")
        self.setMinimumWidth(265)
        self._config_path = Path(config_path) if config_path is not None else None
        self._settings = StudioSettings()
        self._has_video = False
        self._has_segments = False
        self._has_tts_audio = False
        self._loading_settings = True
        self._build_ui()
        self._load_persisted_settings()
        self._loading_settings = False
        self._sync_settings_snapshot()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(14, 14, 14, 14)
        root_layout.setSpacing(10)

        header = QLabel("Settings")
        header.setObjectName("PanelTitle")
        root_layout.addWidget(header)

        self.import_button = QPushButton("Import Video")
        self.import_button.setObjectName("PrimaryButton")
        self.import_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.import_button.setMinimumHeight(38)
        self.import_button.setToolTip("Import MP4, MKV, MOV, AVI, or WEBM (or drag-and-drop onto window).")
        self.import_button.clicked.connect(self.import_requested.emit)
        root_layout.addWidget(self.import_button)

        self.extract_audio_button = QPushButton("Extract Audio (16kHz WAV)")
        self.extract_audio_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.extract_audio_button.setMinimumHeight(32)
        self.extract_audio_button.setEnabled(False)
        self.extract_audio_button.setToolTip(
            "Extract audio track into the project's temporary folder without modifying the source video."
        )
        self.extract_audio_button.clicked.connect(self.extract_audio_requested.emit)
        root_layout.addWidget(self.extract_audio_button)

        sources_row1 = QHBoxLayout()
        sources_row1.setSpacing(6)
        self.import_doc_button = QPushButton("Import Doc")
        self.import_doc_button.setObjectName("InlineButton")
        self.import_doc_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.import_doc_button.setToolTip("Import TXT, DOCX, PDF, or EPUB story/script.")
        self.import_doc_button.clicked.connect(self.import_document_requested.emit)

        self.extract_story_button = QPushButton("Web Story")
        self.extract_story_button.setObjectName("InlineButton")
        self.extract_story_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.extract_story_button.setToolTip("Extract written story from an authorized public URL.")
        self.extract_story_button.clicked.connect(self.extract_story_requested.emit)

        sources_row1.addWidget(self.import_doc_button)
        sources_row1.addWidget(self.extract_story_button)
        root_layout.addLayout(sources_row1)

        sources_row2 = QHBoxLayout()
        sources_row2.setSpacing(6)
        self.download_media_button = QPushButton("Download Media")
        self.download_media_button.setObjectName("InlineButton")
        self.download_media_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.download_media_button.setToolTip("Download legally authorized, non-DRM media.")
        self.download_media_button.clicked.connect(self.download_media_requested.emit)

        self.projects_button = QPushButton("Projects & History")
        self.projects_button.setObjectName("InlineButton")
        self.projects_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.projects_button.setToolTip("Open saved SQLite projects, history, and job recovery.")
        self.projects_button.clicked.connect(self.projects_requested.emit)

        sources_row2.addWidget(self.download_media_button)
        sources_row2.addWidget(self.projects_button)
        root_layout.addLayout(sources_row2)

        self.transcribe_button = QPushButton("Transcribe Audio")
        self.transcribe_button.setObjectName("TranscribeButton")
        self.transcribe_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.transcribe_button.setMinimumHeight(36)
        self.transcribe_button.setEnabled(False)
        self.transcribe_button.setToolTip(
            "Extract 16kHz mono WAV with FFmpeg and transcribe using faster-whisper."
        )
        self.transcribe_button.clicked.connect(self.transcribe_requested.emit)
        root_layout.addWidget(self.transcribe_button)

        self.translate_button = QPushButton("Translate to Khmer")
        self.translate_button.setObjectName("TranslateButton")
        self.translate_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.translate_button.setMinimumHeight(36)
        self.translate_button.setEnabled(False)
        self.translate_button.setToolTip(
            "Translate all segments to natural conversational Khmer using the Gemini API."
        )
        self.translate_button.clicked.connect(self.translate_requested.emit)
        root_layout.addWidget(self.translate_button)

        self.generate_tts_button = QPushButton("Generate Khmer Voice")
        self.generate_tts_button.setObjectName("TtsButton")
        self.generate_tts_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.generate_tts_button.setMinimumHeight(36)
        self.generate_tts_button.setEnabled(False)
        self.generate_tts_button.setToolTip(
            "Synthesize Khmer speech for every translated segment and fit each clip to its duration."
        )
        self.generate_tts_button.clicked.connect(self.generate_tts_requested.emit)
        root_layout.addWidget(self.generate_tts_button)

        self.export_video_button = QPushButton("Export Dubbed MP4")
        self.export_video_button.setObjectName("ExportButton")
        self.export_video_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_video_button.setMinimumHeight(36)
        self.export_video_button.setEnabled(False)
        self.export_video_button.setToolTip(
            "Mix original audio and Khmer voice clips, then export final MP4 via FFmpeg."
        )
        self.export_video_button.clicked.connect(self.export_video_requested.emit)
        root_layout.addWidget(self.export_video_button)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 4, 4, 0)
        content_layout.setSpacing(14)

        # Media metadata card
        media_card = QFrame()
        media_card.setObjectName("SubCard")
        media_layout = QVBoxLayout(media_card)
        media_layout.setContentsMargins(12, 10, 12, 10)
        media_layout.setSpacing(6)

        media_title = QLabel("Loaded Media")
        media_title.setObjectName("SectionTitle")
        media_layout.addWidget(media_title)

        self.thumbnail_label = QLabel("Drop or import video\n(MP4 · MKV · MOV · AVI · WEBM)")
        self.thumbnail_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumbnail_label.setFixedHeight(105)
        self.thumbnail_label.setStyleSheet(
            "background-color: #090F1D; border: 1px dashed #263552; "
            "border-radius: 6px; color: #64748B; font-size: 11px;"
        )
        media_layout.addWidget(self.thumbnail_label)

        self.file_name_label = QLabel("No video loaded")
        self.file_name_label.setObjectName("ValueLabel")
        self.file_name_label.setWordWrap(True)
        media_layout.addWidget(self.file_name_label)

        meta_form = QFormLayout()
        meta_form.setContentsMargins(0, 4, 0, 0)
        meta_form.setSpacing(4)
        meta_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)

        self.duration_value = QLabel("--:--")
        self.resolution_value = QLabel("--")
        self.fps_value = QLabel("--")
        self.audio_value = QLabel("--")
        self.codec_value = QLabel("--")
        self.size_value = QLabel("--")
        for lbl in (
            self.duration_value,
            self.resolution_value,
            self.fps_value,
            self.audio_value,
            self.codec_value,
            self.size_value,
        ):
            lbl.setObjectName("MutedLabel")
            lbl.setWordWrap(True)

        meta_form.addRow(self._muted("Duration:"), self.duration_value)
        meta_form.addRow(self._muted("Resolution:"), self.resolution_value)
        meta_form.addRow(self._muted("Frame Rate:"), self.fps_value)
        meta_form.addRow(self._muted("Audio:"), self.audio_value)
        meta_form.addRow(self._muted("Codecs:"), self.codec_value)
        meta_form.addRow(self._muted("Size:"), self.size_value)
        media_layout.addLayout(meta_form)
        content_layout.addWidget(media_card)

        # Translation & Speech Settings
        speech_section = QLabel("Speech & Translation")
        speech_section.setObjectName("SectionTitle")
        content_layout.addWidget(speech_section)

        speech_form = QFormLayout()
        speech_form.setSpacing(8)
        speech_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self.source_lang_combo = QComboBox()
        self.source_lang_combo.addItems(
            [
                "Chinese",
                "Auto Detect",
                "English",
                "Japanese",
                "Korean",
                "Thai",
                "Vietnamese",
                "French",
            ]
        )
        self.source_lang_combo.currentTextChanged.connect(self._emit_settings)

        self.target_lang_combo = QComboBox()
        self.target_lang_combo.addItems(["Khmer (km)"])
        self.target_lang_combo.setEnabled(False)
        self.target_lang_combo.setToolTip("Target dubbing language is Khmer.")

        self.model_combo = QComboBox()
        self.model_combo.addItems(
            ["large-v3-turbo", "large-v3", "medium", "small", "base", "tiny"]
        )
        self.model_combo.setCurrentText(self._settings.whisper_model)
        self.model_combo.currentTextChanged.connect(self._emit_settings)

        self.batch_size_combo = QComboBox()
        self.batch_size_combo.addItems(["2", "4", "6", "8"])
        self.batch_size_combo.setCurrentText(str(self._settings.whisper_batch_size))
        self.batch_size_combo.setToolTip(
            "Faster-Whisper CTranslate2 batch size (automatically reduced if CUDA runs out of VRAM)."
        )
        self.batch_size_combo.currentTextChanged.connect(self._emit_settings)

        self.asr_device_combo = QComboBox()
        self.asr_device_combo.addItem("Auto (Prefer CUDA)", "auto")
        self.asr_device_combo.addItem("CUDA GPU (Strict)", "cuda")
        self.asr_device_combo.addItem("CPU Only (int8)", "cpu")
        self.asr_device_combo.setToolTip(
            "Select Faster-Whisper execution device. Failed CUDA initialization raises an error unless explicit CPU fallback is enabled."
        )
        self.asr_device_combo.currentIndexChanged.connect(self._on_asr_policy_changed)

        self.allow_cpu_fallback_checkbox = QCheckBox("Allow CPU fallback if CUDA fails")
        self.allow_cpu_fallback_checkbox.setChecked(self._settings.allow_cpu_fallback)
        self.allow_cpu_fallback_checkbox.setToolTip(
            "Off by default: Hakz Tool will not silently downgrade to CPU when CUDA DLLs fail unless explicitly checked."
        )
        self.allow_cpu_fallback_checkbox.toggled.connect(self._on_asr_policy_changed)

        self.translation_provider_combo = QComboBox()
        for pid, plabel in PROVIDER_LABELS.items():
            self.translation_provider_combo.addItem(plabel, pid)
        self.translation_provider_combo.currentIndexChanged.connect(
            self._on_translation_provider_changed
        )

        self.gemini_model_combo = QComboBox()
        self.gemini_model_combo.setEditable(True)
        self.gemini_model_combo.addItems(
            [
                DEFAULT_GEMINI_MODEL,
                "gemini-flash-latest",
                "gemini-2.5-flash",
                "gemini-3.6-flash",
                "gpt-4o-mini",
                "deepseek-chat",
                "qwen2.5:7b",
            ]
        )
        self.gemini_model_combo.setCurrentText(self._settings.gemini_model)
        self.gemini_model_combo.setToolTip("Translation model name for the selected provider.")
        self.gemini_model_combo.currentTextChanged.connect(self._on_gemini_config_edited)

        self.translation_base_url_input = QLineEdit()
        self.translation_base_url_input.setPlaceholderText("Default endpoint (optional override)")
        self.translation_base_url_input.setToolTip(
            "Custom OpenAI-compatible or Ollama base URL (leave blank for Gemini default)."
        )
        self.translation_base_url_input.textChanged.connect(self._on_gemini_config_edited)

        chunk_row = QWidget()
        chunk_row_layout = QHBoxLayout(chunk_row)
        chunk_row_layout.setContentsMargins(0, 0, 0, 0)
        chunk_row_layout.setSpacing(6)

        self.chunk_chars_spin = QSpinBox()
        self.chunk_chars_spin.setRange(100, 800)
        self.chunk_chars_spin.setSingleStep(50)
        self.chunk_chars_spin.setValue(self._settings.translation_chunk_chars)
        self.chunk_chars_spin.setSuffix(" ch")
        self.chunk_chars_spin.setToolTip("Target Chinese characters per translation chunk (max 800).")
        self.chunk_chars_spin.valueChanged.connect(self._emit_settings)

        self.concurrency_spin = QSpinBox()
        self.concurrency_spin.setRange(1, 5)
        self.concurrency_spin.setValue(self._settings.translation_concurrent_requests)
        self.concurrency_spin.setSuffix(" req")
        self.concurrency_spin.setToolTip("Concurrent translation API requests (default 3).")
        self.concurrency_spin.valueChanged.connect(self._emit_settings)

        chunk_row_layout.addWidget(self.chunk_chars_spin, 1)
        chunk_row_layout.addWidget(self.concurrency_spin, 1)

        self.translation_cache_checkbox = QCheckBox("Cache translations in SQLite")
        self.translation_cache_checkbox.setChecked(self._settings.translation_cache_enabled)
        self.translation_cache_checkbox.toggled.connect(self._emit_settings)

        self.glossary_button = QPushButton("Glossary Editor...")
        self.glossary_button.setObjectName("InlineButton")
        self.glossary_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.glossary_button.setToolTip(
            "Manage consistent Khmer names, locations, titles, family terms, and terminology."
        )
        self.glossary_button.clicked.connect(self.glossary_requested.emit)

        api_key_row = QWidget()
        api_key_layout = QHBoxLayout(api_key_row)
        api_key_layout.setContentsMargins(0, 0, 0, 0)
        api_key_layout.setSpacing(6)

        self.gemini_api_key_input = QLineEdit()
        self.gemini_api_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.gemini_api_key_input.setPlaceholderText("Enter Gemini API key...")
        self.gemini_api_key_input.setToolTip(
            "Saved locally on this machine and masked by default."
        )
        self.gemini_api_key_input.textChanged.connect(self._on_gemini_config_edited)

        self.toggle_api_key_button = QPushButton("Show")
        self.toggle_api_key_button.setObjectName("InlineButton")
        self.toggle_api_key_button.setCheckable(True)
        self.toggle_api_key_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle_api_key_button.setToolTip("Show or hide the Gemini API key.")
        self.toggle_api_key_button.toggled.connect(self._toggle_api_key_visibility)

        api_key_layout.addWidget(self.gemini_api_key_input, 1)
        api_key_layout.addWidget(self.toggle_api_key_button)

        speech_form.addRow(self._muted("Source:"), self.source_lang_combo)
        speech_form.addRow(self._muted("Target:"), self.target_lang_combo)
        speech_form.addRow(self._muted("ASR Model:"), self.model_combo)
        speech_form.addRow(self._muted("Batch Size:"), self.batch_size_combo)
        speech_form.addRow(self._muted("ASR Device:"), self.asr_device_combo)
        speech_form.addRow(self._muted("Translator:"), self.translation_provider_combo)
        speech_form.addRow(self._muted("Model:"), self.gemini_model_combo)
        speech_form.addRow(self._muted("Base URL:"), self.translation_base_url_input)
        speech_form.addRow(self._muted("API Key:"), api_key_row)
        speech_form.addRow(self._muted("Chunk / Par:"), chunk_row)
        content_layout.addLayout(speech_form)
        content_layout.addWidget(self.allow_cpu_fallback_checkbox)
        content_layout.addWidget(self.translation_cache_checkbox)
        content_layout.addWidget(self.glossary_button)

        # Khmer Dubbing & Audio Mix Settings
        dub_section = QLabel("Khmer Voice & Audio Mix")
        dub_section.setObjectName("SectionTitle")
        content_layout.addWidget(dub_section)

        self.tts_provider_combo = QComboBox()
        self.tts_provider_combo.addItems(TTS_PROVIDERS)
        self.tts_provider_combo.setCurrentText(self._settings.tts_provider)
        self.tts_provider_combo.currentTextChanged.connect(self._on_tts_provider_changed)
        content_layout.addWidget(self._muted("TTS Provider:"))
        content_layout.addWidget(self.tts_provider_combo)

        self.voice_combo = QComboBox()
        self.voice_combo.addItems(voices_for_provider(self._settings.tts_provider))
        self.voice_combo.currentTextChanged.connect(self._emit_settings)
        content_layout.addWidget(self._muted("Khmer Voice:"))
        content_layout.addWidget(self.voice_combo)

        self.tts_cache_checkbox = QCheckBox("Cache generated TTS audio")
        self.tts_cache_checkbox.setChecked(self._settings.tts_cache_enabled)
        self.tts_cache_checkbox.toggled.connect(self._emit_settings)
        content_layout.addWidget(self.tts_cache_checkbox)

        orig_row, self.orig_vol_slider, self.orig_vol_label = self._create_slider_row(
            "Original Audio", self._settings.original_audio_volume
        )
        content_layout.addWidget(orig_row)

        self.mute_orig_checkbox = QCheckBox("Mute original audio completely")
        self.mute_orig_checkbox.toggled.connect(self._on_mute_original_toggled)
        content_layout.addWidget(self.mute_orig_checkbox)

        dub_row, self.dub_vol_slider, self.dub_vol_label = self._create_slider_row(
            "Khmer Dub Audio", self._settings.dub_audio_volume
        )
        content_layout.addWidget(dub_row)

        self.burn_subs_checkbox = QCheckBox("Burn Khmer subtitles into video")
        self.burn_subs_checkbox.toggled.connect(self._emit_settings)
        content_layout.addWidget(self.burn_subs_checkbox)

        # Video & Audio Editing controls
        edit_section = QLabel("Video & Audio Editing")
        edit_section.setObjectName("SectionTitle")
        content_layout.addWidget(edit_section)

        edit_form = QFormLayout()
        edit_form.setSpacing(6)
        edit_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self.export_speed_combo = QComboBox()
        self.export_speed_combo.addItems(["0.75x", "1.0x", "1.25x", "1.5x", "2.0x"])
        self.export_speed_combo.setCurrentText("1.0x")
        self.export_speed_combo.setToolTip("Playback speed applied to exported MP4.")
        self.export_speed_combo.currentTextChanged.connect(self._emit_settings)

        trim_row = QWidget()
        trim_layout = QHBoxLayout(trim_row)
        trim_layout.setContentsMargins(0, 0, 0, 0)
        trim_layout.setSpacing(6)
        self.trim_start_input = QLineEdit()
        self.trim_start_input.setPlaceholderText("Start (s)")
        self.trim_start_input.editingFinished.connect(self._emit_settings)
        self.trim_end_input = QLineEdit()
        self.trim_end_input.setPlaceholderText("End (s)")
        self.trim_end_input.editingFinished.connect(self._emit_settings)
        trim_layout.addWidget(self.trim_start_input)
        trim_layout.addWidget(self.trim_end_input)

        edit_form.addRow(self._muted("Export Speed:"), self.export_speed_combo)
        edit_form.addRow(self._muted("Trim Range:"), trim_row)
        content_layout.addLayout(edit_form)

        self.normalize_audio_checkbox = QCheckBox("Normalize output audio (loudnorm)")
        self.normalize_audio_checkbox.toggled.connect(self._emit_settings)
        content_layout.addWidget(self.normalize_audio_checkbox)

        # Status note card
        note_card = QFrame()
        note_card.setObjectName("SubCard")
        note_layout = QVBoxLayout(note_card)
        note_layout.setContentsMargins(10, 8, 10, 8)
        note_label = QLabel(
            "Hakz Tool: Chinese-to-Khmer AI drama dubbing, story/document import, "
            "chunked 60+ min transcription with SQLite checkpoint recovery, and MP4 export."
        )
        note_label.setObjectName("MutedLabel")
        note_label.setWordWrap(True)
        note_layout.addWidget(note_label)
        content_layout.addWidget(note_card)

        content_layout.addStretch(1)
        scroll.setWidget(content)
        root_layout.addWidget(scroll, 1)

    @staticmethod
    def _muted(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("MutedLabel")
        return label

    def _create_slider_row(self, title: str, initial: int) -> tuple[QWidget, QSlider, QLabel]:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        title_lbl = self._muted(title)
        val_lbl = QLabel(f"{initial}%")
        val_lbl.setObjectName("ValueLabel")
        top.addWidget(title_lbl)
        top.addStretch(1)
        top.addWidget(val_lbl)

        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(0, 100)
        slider.setValue(initial)
        slider.valueChanged.connect(lambda v: val_lbl.setText(f"{v}%"))
        slider.valueChanged.connect(self._emit_settings)

        layout.addLayout(top)
        layout.addWidget(slider)
        return container, slider, val_lbl

    def _load_persisted_settings(self) -> None:
        saved = load_local_settings(self._config_path)
        api_key = get_gemini_api_key(self._config_path)
        gemini_model = str(saved.get("gemini_model", "") or "").strip()
        provider_id = str(saved.get("translation_provider", "") or "").strip()
        base_url = str(saved.get("translation_base_url", "") or "").strip()
        if api_key:
            self.gemini_api_key_input.setText(api_key)
        if provider_id:
            p_idx = self.translation_provider_combo.findData(provider_id)
            if p_idx >= 0:
                self.translation_provider_combo.setCurrentIndex(p_idx)
        if base_url:
            self.translation_base_url_input.setText(base_url)
        if gemini_model:
            self.gemini_model_combo.setCurrentText(gemini_model)
        dev_mode = str(saved.get("whisper_device_mode", "auto") or "auto")
        dev_idx = self.asr_device_combo.findData(dev_mode)
        if dev_idx >= 0:
            self.asr_device_combo.setCurrentIndex(dev_idx)
        if "allow_cpu_fallback" in saved:
            self.allow_cpu_fallback_checkbox.setChecked(bool(saved["allow_cpu_fallback"]))

    def _on_asr_policy_changed(self) -> None:
        self._sync_settings_snapshot()
        if not self._loading_settings:
            save_local_settings(
                {
                    "whisper_device_mode": str(self.asr_device_combo.currentData() or "auto"),
                    "allow_cpu_fallback": self.allow_cpu_fallback_checkbox.isChecked(),
                },
                config_path=self._config_path,
            )
            self.settings_changed.emit(self._settings)

    def set_cpu_fallback_enabled(self, enabled: bool) -> None:
        self.allow_cpu_fallback_checkbox.setChecked(bool(enabled))

    def _toggle_api_key_visibility(self, visible: bool) -> None:
        self.gemini_api_key_input.setEchoMode(
            QLineEdit.EchoMode.Normal if visible else QLineEdit.EchoMode.Password
        )
        self.toggle_api_key_button.setText("Hide" if visible else "Show")

    def _on_translation_provider_changed(self) -> None:
        provider_id = str(self.translation_provider_combo.currentData() or "gemini")
        if provider_id == "ollama":
            self.translation_base_url_input.setPlaceholderText("http://127.0.0.1:11434/v1")
            if self.gemini_model_combo.currentText().startswith("gemini"):
                self.gemini_model_combo.setCurrentText("qwen2.5:7b")
        elif provider_id == "openai_compatible":
            self.translation_base_url_input.setPlaceholderText("https://api.openai.com/v1")
            if self.gemini_model_combo.currentText().startswith("gemini"):
                self.gemini_model_combo.setCurrentText("gpt-4o-mini")
        else:
            self.translation_base_url_input.setPlaceholderText("Default endpoint (optional override)")
            if not self.gemini_model_combo.currentText().startswith("gemini"):
                self.gemini_model_combo.setCurrentText(DEFAULT_GEMINI_MODEL)
        self._on_gemini_config_edited()

    def _on_gemini_config_edited(self) -> None:
        self._sync_settings_snapshot()
        if not self._loading_settings:
            self.save_gemini_settings()
            self.settings_changed.emit(self._settings)

    def save_gemini_settings(self) -> None:
        """Persist API key (DPAPI encrypted on Windows) and translation provider config locally."""
        set_gemini_api_key(
            self.gemini_api_key_input.text().strip(),
            config_path=self._config_path,
        )
        save_local_settings(
            {
                "translation_provider": str(
                    self.translation_provider_combo.currentData() or "gemini"
                ),
                "translation_base_url": self.translation_base_url_input.text().strip(),
                "gemini_model": self.gemini_model_combo.currentText().strip() or DEFAULT_GEMINI_MODEL,
            },
            config_path=self._config_path,
        )

    def _on_tts_provider_changed(self, provider: str) -> None:
        self.voice_combo.blockSignals(True)
        self.voice_combo.clear()
        self.voice_combo.addItems(voices_for_provider(provider))
        self.voice_combo.blockSignals(False)
        self._emit_settings()

    def _on_mute_original_toggled(self, muted: bool) -> None:
        self.orig_vol_slider.setDisabled(muted)
        self._emit_settings()

    @staticmethod
    def _parse_optional_seconds(raw: str) -> float | None:
        text = (raw or "").strip()
        if not text:
            return None
        try:
            val = float(text)
            return max(0.0, val)
        except ValueError:
            return None

    def _sync_settings_snapshot(self) -> None:
        try:
            speed = float(self.export_speed_combo.currentText().rstrip("x"))
        except ValueError:
            speed = 1.0

        try:
            batch_size = int(self.batch_size_combo.currentText())
        except ValueError:
            batch_size = 4

        self._settings = StudioSettings(
            source_language=self.source_lang_combo.currentText(),
            target_language=self.target_lang_combo.currentText(),
            whisper_model=self.model_combo.currentText(),
            whisper_batch_size=batch_size if batch_size in (2, 4, 6, 8) else 4,
            whisper_device_mode=str(self.asr_device_combo.currentData() or "auto"),
            allow_cpu_fallback=self.allow_cpu_fallback_checkbox.isChecked(),
            beam_size=self._settings.beam_size,
            cpu_threads=self._settings.cpu_threads,
            model_workers=self._settings.model_workers,
            vad_filter=self._settings.vad_filter,
            word_timestamps=self._settings.word_timestamps,
            condition_on_previous_text=self._settings.condition_on_previous_text,
            gemini_api_key=self.gemini_api_key_input.text().strip(),
            gemini_model=self.gemini_model_combo.currentText().strip() or DEFAULT_GEMINI_MODEL,
            translation_provider=str(
                self.translation_provider_combo.currentData() or "gemini"
            ),
            translation_base_url=self.translation_base_url_input.text().strip(),
            translation_chunk_chars=self.chunk_chars_spin.value(),
            translation_max_chunk_chars=max(
                800 if str(self.translation_provider_combo.currentData() or "gemini") != "ollama" else 600,
                self.chunk_chars_spin.value(),
            ),
            translation_concurrent_requests=self.concurrency_spin.value(),
            translation_cache_enabled=self.translation_cache_checkbox.isChecked(),
            tts_provider=self.tts_provider_combo.currentText(),
            khmer_voice=self.voice_combo.currentText(),
            tts_speed_rate=self._settings.tts_speed_rate,
            tts_volume_percent=self._settings.tts_volume_percent,
            tts_pitch_hz=self._settings.tts_pitch_hz,
            tts_max_workers=self._settings.tts_max_workers,
            tts_concurrent_requests=self._settings.tts_concurrent_requests,
            tts_batch_size=self._settings.tts_batch_size,
            tts_cache_enabled=self.tts_cache_checkbox.isChecked(),
            original_audio_volume=self.orig_vol_slider.value(),
            dub_audio_volume=self.dub_vol_slider.value(),
            mute_original_audio=self.mute_orig_checkbox.isChecked(),
            burn_subtitles=self.burn_subs_checkbox.isChecked(),
            playback_speed=max(0.25, min(4.0, speed)),
            trim_start_seconds=self._parse_optional_seconds(self.trim_start_input.text()),
            trim_end_seconds=self._parse_optional_seconds(self.trim_end_input.text()),
            normalize_audio=self.normalize_audio_checkbox.isChecked(),
        )

    def _emit_settings(self) -> None:
        self._sync_settings_snapshot()
        if not self._loading_settings:
            self.settings_changed.emit(self._settings)

    def apply_project_voice_settings(self, voice_cfg: dict[str, object]) -> None:
        """Restore per-project TTS voice settings onto SettingsPanel."""
        if not voice_cfg:
            return
        self._loading_settings = True
        try:
            provider = str(voice_cfg.get("tts_provider") or "")
            if provider and self.tts_provider_combo.findText(provider) >= 0:
                self.tts_provider_combo.setCurrentText(provider)
                self.voice_combo.clear()
                self.voice_combo.addItems(voices_for_provider(provider))
            voice = str(voice_cfg.get("khmer_voice") or "")
            if voice and self.voice_combo.findText(voice) >= 0:
                self.voice_combo.setCurrentText(voice)
            if "tts_cache_enabled" in voice_cfg:
                self.tts_cache_checkbox.setChecked(bool(voice_cfg["tts_cache_enabled"]))
            self._sync_settings_snapshot()
        finally:
            self._loading_settings = False

    def current_settings(self) -> StudioSettings:
        """Return the active UI settings snapshot."""
        self._sync_settings_snapshot()
        return self._settings

    def _refresh_action_buttons(self, is_busy: bool = False) -> None:
        self.import_button.setDisabled(is_busy)
        self.extract_audio_button.setEnabled(self._has_video and not is_busy)
        self.import_doc_button.setDisabled(is_busy)
        self.extract_story_button.setDisabled(is_busy)
        self.download_media_button.setDisabled(is_busy)
        self.transcribe_button.setEnabled(self._has_video and not is_busy)
        self.translate_button.setEnabled(self._has_segments and not is_busy)
        self.generate_tts_button.setEnabled(self._has_segments and not is_busy)
        self.export_video_button.setEnabled(
            self._has_video and self._has_tts_audio and not is_busy
        )

    def set_video_info(self, info: VideoInfo) -> None:
        """Update the Loaded Media card with probed metadata and thumbnail."""
        self._has_video = True
        self.file_name_label.setText(info.file_name)
        self.file_name_label.setToolTip(info.file_path)
        self.duration_value.setText(format_timestamp(info.duration_seconds, include_millis=False))
        self.resolution_value.setText(info.resolution_label)
        self.fps_value.setText(info.fps_label)
        self.audio_value.setText(info.audio_summary)
        self.codec_value.setText(f"{info.video_codec} / {info.audio_codec}")
        self.size_value.setText(format_file_size(info.file_size_bytes))

        if info.thumbnail_path and Path(info.thumbnail_path).is_file():
            pix = QPixmap(info.thumbnail_path)
            if not pix.isNull():
                scaled = pix.scaled(
                    220,
                    100,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                self.thumbnail_label.setPixmap(scaled)
                self.thumbnail_label.setText("")
            else:
                self.thumbnail_label.setPixmap(QPixmap())
                self.thumbnail_label.setText("Thumbnail ready")
        else:
            self.thumbnail_label.setPixmap(QPixmap())
            self.thumbnail_label.setText(info.file_name)

        self._refresh_action_buttons(is_busy=False)

    def set_extracting_audio(self, is_busy: bool) -> None:
        """Disable conflicting actions while standalone audio extraction runs."""
        self._refresh_action_buttons(is_busy=is_busy)
        self.extract_audio_button.setText(
            "Extracting Audio..." if is_busy else "Extract Audio (16kHz WAV)"
        )

    def set_has_segments(self, has_segments: bool) -> None:
        """Enable or disable translation and TTS depending on whether segments exist."""
        self._has_segments = has_segments
        self._refresh_action_buttons(is_busy=False)

    def set_has_tts_audio(self, has_tts_audio: bool) -> None:
        """Enable or disable Export Dubbed MP4 based on generated voice clips."""
        self._has_tts_audio = has_tts_audio
        self._refresh_action_buttons(is_busy=False)

    def set_importing(self, is_busy: bool) -> None:
        """Disable primary actions while probing video."""
        self._refresh_action_buttons(is_busy=is_busy)
        self.import_button.setText("Importing..." if is_busy else "Import Video")

    def set_transcribing(self, is_busy: bool) -> None:
        """Disable controls while speech-to-text is running."""
        self._refresh_action_buttons(is_busy=is_busy)
        self.transcribe_button.setText("Transcribing..." if is_busy else "Transcribe Audio")
        self.model_combo.setDisabled(is_busy)
        self.batch_size_combo.setDisabled(is_busy)
        self.asr_device_combo.setDisabled(is_busy)
        self.allow_cpu_fallback_checkbox.setDisabled(is_busy)
        self.source_lang_combo.setDisabled(is_busy)

    def set_translating(self, is_busy: bool) -> None:
        """Disable conflicting actions while Gemini translation is running."""
        self._refresh_action_buttons(is_busy=is_busy)
        self.translate_button.setText("Translating..." if is_busy else "Translate to Khmer")
        self.source_lang_combo.setDisabled(is_busy)
        self.gemini_model_combo.setDisabled(is_busy)
        self.translation_provider_combo.setDisabled(is_busy)
        self.translation_base_url_input.setDisabled(is_busy)
        self.gemini_api_key_input.setDisabled(is_busy)
        self.chunk_chars_spin.setDisabled(is_busy)
        self.concurrency_spin.setDisabled(is_busy)

    def set_synthesizing(self, is_busy: bool) -> None:
        """Disable conflicting actions while Khmer TTS generation is running."""
        self._refresh_action_buttons(is_busy=is_busy)
        self.generate_tts_button.setText(
            "Generating Voice..." if is_busy else "Generate Khmer Voice"
        )
        self.tts_provider_combo.setDisabled(is_busy)
        self.voice_combo.setDisabled(is_busy)

    def set_exporting(self, is_busy: bool) -> None:
        """Disable conflicting actions while FFmpeg MP4 export is running."""
        self._refresh_action_buttons(is_busy=is_busy)
        self.export_video_button.setText("Exporting MP4..." if is_busy else "Export Dubbed MP4")
        self.orig_vol_slider.setDisabled(is_busy or self.mute_orig_checkbox.isChecked())
        self.dub_vol_slider.setDisabled(is_busy)
        self.mute_orig_checkbox.setDisabled(is_busy)
        self.burn_subs_checkbox.setDisabled(is_busy)
