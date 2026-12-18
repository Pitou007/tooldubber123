"""Data models for Video Translator Studio (Phase 1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class SegmentStatus(str, Enum):
    """Display status for a transcript/dubbing segment row."""

    PENDING = "Pending"
    TRANSCRIBED = "Transcribed"
    TRANSLATED = "Translated"
    SYNTHESIZED = "Synthesized"
    OK = "OK"
    OVERFLOW = "overflow"
    DONE = "Done"
    ERROR = "Error"


@dataclass(slots=True)
class VideoInfo:
    """Metadata extracted from an imported video file."""

    file_path: str
    file_name: str
    duration_seconds: float = 0.0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    video_codec: str = "unknown"
    audio_codec: str = "none"
    audio_channels: int = 0
    audio_sample_rate: int = 0
    audio_bitrate: int = 0
    file_size_bytes: int = 0
    thumbnail_path: str = ""

    @property
    def has_audio(self) -> bool:
        """Return True when the media contains a valid audio stream."""
        return self.audio_codec != "none" and bool(self.audio_codec)

    @property
    def resolution_label(self) -> str:
        """Return a human-readable resolution string."""
        if self.width > 0 and self.height > 0:
            return f"{self.width} x {self.height}"
        return "Unknown"

    @property
    def fps_label(self) -> str:
        """Return a formatted frame-rate label."""
        return f"{self.fps:g} fps" if self.fps > 0 else "Unknown"

    @property
    def audio_summary(self) -> str:
        """Return a concise description of the detected audio stream."""
        if not self.has_audio:
            return "No audio stream"
        parts = [self.audio_codec]
        if self.audio_sample_rate > 0:
            parts.append(f"{self.audio_sample_rate} Hz")
        if self.audio_channels > 0:
            ch_label = "mono" if self.audio_channels == 1 else ("stereo" if self.audio_channels == 2 else f"{self.audio_channels} ch")
            parts.append(ch_label)
        return " · ".join(parts)


@dataclass(slots=True)
class Segment:
    """Represents a single timed speech segment in the segments table."""

    index: int
    start_seconds: float
    end_seconds: float
    original_text: str = ""
    khmer_text: str = ""
    status: SegmentStatus = SegmentStatus.PENDING
    audio_path: str = ""
    raw_audio_duration: float = 0.0
    fitted_audio_duration: float = 0.0
    speed_factor: float = 1.0
    confidence: float | None = None
    words: list[dict[str, Any]] = field(default_factory=list)
    source_segment_id: int | None = None


@dataclass(slots=True)
class StudioSettings:
    """UI settings configuration state."""

    source_language: str = "Chinese"
    target_language: str = "Khmer (km)"
    whisper_model: str = "large-v3-turbo"
    whisper_batch_size: int = 4
    whisper_device_mode: str = "auto"  # auto / cuda / cpu
    allow_cpu_fallback: bool = False
    beam_size: int = 1
    cpu_threads: int = 4
    model_workers: int = 1
    vad_filter: bool = True
    word_timestamps: bool = True
    condition_on_previous_text: bool = True
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    translation_provider: str = "gemini"
    translation_base_url: str = ""
    translation_chunk_chars: int = 500
    translation_max_chunk_chars: int = 800
    translation_concurrent_requests: int = 3
    translation_context_sentences: int = 2
    translation_timeout_seconds: float = 90.0
    translation_rate_limit_rpm: int = 60
    translation_cache_enabled: bool = True
    tts_provider: str = "Edge TTS (Free)"
    khmer_voice: str = "km-KH-PisethNeural (Male)"
    tts_speed_rate: float = 1.0
    tts_volume_percent: int = 100
    tts_pitch_hz: int = 0
    tts_max_workers: int = 2
    tts_concurrent_requests: int = 2
    tts_batch_size: int = 10
    tts_cache_enabled: bool = True
    original_audio_volume: int = 15
    dub_audio_volume: int = 100
    mute_original_audio: bool = False
    burn_subtitles: bool = False
    playback_speed: float = 1.0
    trim_start_seconds: float | None = None
    trim_end_seconds: float | None = None
    normalize_audio: bool = False
