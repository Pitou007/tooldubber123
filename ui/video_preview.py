"""Center panel: Video preview player with Play/Pause, seek bar, and volume."""

from __future__ import annotations

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

from core.models import Segment
from services.subtitles import active_subtitle_at, normalize_khmer_unicode
from utils.time_utils import format_timestamp


class VideoPreviewPanel(QFrame):
    """Center panel housing the QMediaPlayer preview and playback controls."""

    log_message = Signal(str, str)  # (level, message)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PanelCard")
        self.setMinimumWidth(360)

        self._duration_ms: int = 0
        self._is_seeking: bool = False
        self._has_media: bool = False
        self._subtitle_segments: list[Segment] = []

        self.audio_output = QAudioOutput(self)
        self.audio_output.setVolume(0.85)

        self.media_player = QMediaPlayer(self)
        self.media_player.setAudioOutput(self.audio_output)

        self._build_ui()
        self._connect_player_signals()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(14, 14, 14, 14)
        root_layout.setSpacing(10)

        header_row = QHBoxLayout()
        header = QLabel("Video Preview")
        header.setObjectName("PanelTitle")
        self.now_playing_label = QLabel("No video selected")
        self.now_playing_label.setObjectName("MutedLabel")
        header_row.addWidget(header)
        header_row.addStretch(1)
        header_row.addWidget(self.now_playing_label)
        root_layout.addLayout(header_row)

        # Video viewport with empty-state placeholder + bottom live subtitle preview strip
        viewport_frame = QFrame()
        viewport_frame.setStyleSheet(
            "background-color: #080B10; border: 1px solid #242C3A; border-radius: 8px;"
        )
        viewport_outer = QVBoxLayout(viewport_frame)
        viewport_outer.setContentsMargins(0, 0, 0, 0)
        viewport_outer.setSpacing(0)

        self._viewport_stack = QStackedLayout()
        self._viewport_stack.setContentsMargins(0, 0, 0, 0)

        empty_widget = QWidget()
        empty_layout = QVBoxLayout(empty_widget)
        empty_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.setSpacing(6)

        empty_title = QLabel("No Video Loaded")
        empty_title.setStyleSheet("font-size: 16px; font-weight: 700; color: #C9D1D9; border: none;")
        empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        empty_hint = QLabel("Click 'Import Video' in the Settings panel to preview playback.")
        empty_hint.setStyleSheet("font-size: 12px; color: #8B949E; border: none;")
        empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)

        empty_layout.addWidget(empty_title)
        empty_layout.addWidget(empty_hint)

        self.video_widget = QVideoWidget()
        self.media_player.setVideoOutput(self.video_widget)

        self._viewport_stack.addWidget(empty_widget)
        self._viewport_stack.addWidget(self.video_widget)
        self._viewport_stack.setCurrentIndex(0)

        self.subtitle_overlay_label = QLabel("")
        self.subtitle_overlay_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.subtitle_overlay_label.setWordWrap(True)
        self.subtitle_overlay_label.setStyleSheet(
            "background-color: rgba(8, 11, 16, 220); color: #F8FAFC; "
            "font-size: 14px; font-weight: 600; padding: 6px 12px; border: none; "
            "border-top: 1px solid #1E293B;"
        )
        self.subtitle_overlay_label.setVisible(False)

        viewport_outer.addLayout(self._viewport_stack, 1)
        viewport_outer.addWidget(self.subtitle_overlay_label)

        root_layout.addWidget(viewport_frame, 1)

        # Seek slider + time readout
        seek_row = QHBoxLayout()
        seek_row.setSpacing(10)

        self.seek_slider = QSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 0)
        self.seek_slider.setEnabled(False)
        self.seek_slider.sliderPressed.connect(self._on_slider_pressed)
        self.seek_slider.sliderReleased.connect(self._on_slider_released)
        self.seek_slider.sliderMoved.connect(self._on_slider_moved)

        self.time_label = QLabel("00:00 / 00:00")
        self.time_label.setObjectName("MutedLabel")
        self.time_label.setMinimumWidth(96)
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        seek_row.addWidget(self.seek_slider, 1)
        seek_row.addWidget(self.time_label)
        root_layout.addLayout(seek_row)

        # Transport controls: Play/Pause + Volume
        controls_row = QHBoxLayout()
        controls_row.setSpacing(10)

        self.play_pause_button = QPushButton("Play")
        self.play_pause_button.setObjectName("PlayButton")
        self.play_pause_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.play_pause_button.setEnabled(False)
        self.play_pause_button.clicked.connect(self.toggle_play_pause)

        vol_label = QLabel("Volume")
        vol_label.setObjectName("MutedLabel")

        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(85)
        self.volume_slider.setMaximumWidth(130)
        self.volume_slider.valueChanged.connect(self._on_volume_changed)

        self.volume_value_label = QLabel("85%")
        self.volume_value_label.setObjectName("MutedLabel")
        self.volume_value_label.setMinimumWidth(36)

        speed_label = QLabel("Speed")
        speed_label.setObjectName("MutedLabel")

        self.playback_speed_combo = QComboBox()
        self.playback_speed_combo.addItems(["0.5x", "0.75x", "1.0x", "1.25x", "1.5x", "2.0x"])
        self.playback_speed_combo.setCurrentText("1.0x")
        self.playback_speed_combo.setEnabled(False)
        self.playback_speed_combo.setToolTip("Preview playback speed.")
        self.playback_speed_combo.currentTextChanged.connect(self._on_playback_speed_changed)

        controls_row.addWidget(self.play_pause_button)
        controls_row.addSpacing(8)
        controls_row.addWidget(speed_label)
        controls_row.addWidget(self.playback_speed_combo)
        controls_row.addStretch(1)
        controls_row.addWidget(vol_label)
        controls_row.addWidget(self.volume_slider)
        controls_row.addWidget(self.volume_value_label)
        root_layout.addLayout(controls_row)

    def _connect_player_signals(self) -> None:
        self.media_player.positionChanged.connect(self._on_position_changed)
        self.media_player.durationChanged.connect(self._on_duration_changed)
        self.media_player.playbackStateChanged.connect(self._on_playback_state_changed)
        self.media_player.errorOccurred.connect(self._on_media_error)

    def load_video(self, file_path: str, display_name: str | None = None) -> None:
        """Load a local video file into the preview player."""
        self.media_player.stop()
        self._has_media = True
        self._viewport_stack.setCurrentIndex(1)
        self.now_playing_label.setText(display_name or file_path)
        self.media_player.setSource(QUrl.fromLocalFile(file_path))
        self.play_pause_button.setEnabled(True)
        self.play_pause_button.setText("Play")
        self.seek_slider.setEnabled(True)
        self.seek_slider.setValue(0)
        self.playback_speed_combo.setEnabled(True)
        self._on_playback_speed_changed(self.playback_speed_combo.currentText())

    def toggle_play_pause(self) -> None:
        """Toggle between playing and paused states."""
        if not self._has_media:
            return
        if self.media_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.media_player.pause()
        else:
            self.media_player.play()

    def seek_to_seconds(self, seconds: float) -> None:
        """Seek playback to the given timestamp in seconds."""
        if not self._has_media:
            self.update_subtitle_for_position(int(max(0.0, seconds) * 1000))
            return
        target_ms = max(0, int(seconds * 1000))
        self.media_player.setPosition(target_ms)
        self.update_subtitle_for_position(target_ms)

    def set_subtitle_segments(self, segments: list[Segment]) -> None:
        """Update timed segments shown live in the video subtitle preview strip."""
        self._subtitle_segments = list(segments)
        self.update_subtitle_for_position(self.media_player.position())

    def update_subtitle_for_position(self, position_ms: int) -> None:
        """Render the active Khmer (or fallback source) cue for `position_ms`."""
        cue = active_subtitle_at(self._subtitle_segments, max(0.0, position_ms / 1000.0))
        if cue is None:
            self.subtitle_overlay_label.clear()
            self.subtitle_overlay_label.setVisible(False)
            return
        text = normalize_khmer_unicode(cue.khmer_text or cue.original_text).strip()
        self.subtitle_overlay_label.setText(text)
        self.subtitle_overlay_label.setVisible(bool(text))

    def apply_subtitle_style(
        self,
        *,
        placement: str = "Bottom",
        font_size: int = 24,
        text_color: str = "#FFFFFF",
        bg_color: str = "#000000",
        bg_opacity: int = 65,
    ) -> None:
        """Apply subtitle color, background opacity, font size, and alignment to preview strip."""
        preview_px = max(11, min(28, int(round(font_size * 0.65))))
        cleaned_bg = (bg_color or "#000000").lstrip("#")
        if len(cleaned_bg) == 6:
            r, g, b = int(cleaned_bg[0:2], 16), int(cleaned_bg[2:4], 16), int(cleaned_bg[4:6], 16)
        else:
            r, g, b = 0, 0, 0
        alpha = max(0, min(255, int(round((bg_opacity / 100.0) * 255))))
        align_css = "top" if placement == "Top" else ("center" if placement == "Middle" else "bottom")
        self.subtitle_overlay_label.setStyleSheet(
            f"background-color: rgba({r}, {g}, {b}, {alpha}); color: {text_color or '#FFFFFF'}; "
            f"font-size: {preview_px}px; font-weight: 600; padding: 6px 12px; border: none; "
            f"border-top: 1px solid #1E293B; qproperty-alignment: AlignCenter;"
        )
        self.subtitle_overlay_label.setToolTip(f"Preview subtitle style ({align_css}, {font_size}pt)")

    def stop_playback(self) -> None:
        """Stop playback cleanly (e.g., on window close)."""
        self.media_player.stop()

    def cleanup(self) -> None:
        """Release multimedia resources cleanly before widget destruction."""
        self.media_player.stop()
        self.media_player.setSource(QUrl())
        self.media_player.setVideoOutput(None)
        self.media_player.setAudioOutput(None)

    def _on_slider_pressed(self) -> None:
        self._is_seeking = True

    def _on_slider_released(self) -> None:
        self._is_seeking = False
        self.media_player.setPosition(self.seek_slider.value())

    def _on_slider_moved(self, position_ms: int) -> None:
        self._update_time_label(position_ms, self._duration_ms)
        self.update_subtitle_for_position(position_ms)

    def _on_position_changed(self, position_ms: int) -> None:
        if not self._is_seeking:
            self.seek_slider.setValue(position_ms)
            self._update_time_label(position_ms, self._duration_ms)
        self.update_subtitle_for_position(position_ms)

    def _on_duration_changed(self, duration_ms: int) -> None:
        self._duration_ms = max(0, duration_ms)
        self.seek_slider.setRange(0, self._duration_ms)
        self._update_time_label(self.media_player.position(), self._duration_ms)

    def _on_playback_state_changed(self, state: QMediaPlayer.PlaybackState) -> None:
        if state == QMediaPlayer.PlaybackState.PlayingState:
            self.play_pause_button.setText("Pause")
        else:
            self.play_pause_button.setText("Play")

    def _on_volume_changed(self, value: int) -> None:
        self.audio_output.setVolume(value / 100.0)
        self.volume_value_label.setText(f"{value}%")

    def _on_playback_speed_changed(self, label: str) -> None:
        try:
            rate = float(label.rstrip("x"))
        except ValueError:
            rate = 1.0
        self.media_player.setPlaybackRate(max(0.25, min(4.0, rate)))

    def _on_media_error(self, _error: QMediaPlayer.Error, error_string: str) -> None:
        if error_string:
            self.log_message.emit("ERROR", f"Media player error: {error_string}")

    def _update_time_label(self, position_ms: int, duration_ms: int) -> None:
        pos_str = format_timestamp(position_ms / 1000.0, include_millis=False)
        dur_str = format_timestamp(duration_ms / 1000.0, include_millis=False)
        self.time_label.setText(f"{pos_str} / {dur_str}")
