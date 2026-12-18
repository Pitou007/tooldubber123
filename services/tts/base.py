"""Provider-independent Khmer Text-to-Speech interfaces and capabilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

DEFAULT_TTS_SAMPLE_RATE = 44100
DEFAULT_TTS_INTERMEDIATE_CHANNELS = 1  # mono WAV intermediate per spec
DEFAULT_TTS_MAX_WORKERS = 2
DEFAULT_TTS_CONCURRENT_REQUESTS = 2
DEFAULT_TTS_BATCH_SIZE = 10
DEFAULT_TTS_MAX_FIT_SPEED = 1.3
DEFAULT_TTS_MIN_SPEED = 0.75


class UnsupportedKhmerVoiceError(RuntimeError):
    """Raised when a TTS provider or selected voice does not support Khmer (km-KH)."""


@dataclass(frozen=True, slots=True)
class KhmerVoiceSpec:
    """Verified voice descriptor declaring locale & acoustic control capabilities."""

    voice_id: str
    display_name: str
    locale: str = "km-KH"
    gender: str = "Neutral"
    supports_speed: bool = True
    supports_pitch: bool = False
    supports_volume: bool = True
    verified_khmer: bool = True


@dataclass(frozen=True, slots=True)
class TTSProviderCapabilities:
    """Hard capability & concurrency limits for a TTS provider."""

    provider_id: str
    display_name: str
    supports_khmer: bool
    supports_speed: bool
    supports_pitch: bool
    supports_volume: bool
    max_workers: int = DEFAULT_TTS_MAX_WORKERS
    max_concurrent_requests: int = DEFAULT_TTS_CONCURRENT_REQUESTS


@dataclass(slots=True)
class TTSProviderConfig:
    """User and project configuration for Khmer speech synthesis."""

    provider_id: str = "edge_tts"
    voice_id: str = "km-KH-PisethNeural"
    api_key: str = ""
    base_url: str = ""
    speed_rate: float = 1.0
    volume_percent: int = 100
    pitch_hz: int = 0
    max_fit_speed: float = DEFAULT_TTS_MAX_FIT_SPEED
    min_fit_speed: float = DEFAULT_TTS_MIN_SPEED
    max_workers: int = DEFAULT_TTS_MAX_WORKERS
    concurrent_requests: int = DEFAULT_TTS_CONCURRENT_REQUESTS
    batch_size: int = DEFAULT_TTS_BATCH_SIZE
    sample_rate: int = DEFAULT_TTS_SAMPLE_RATE
    channels: int = DEFAULT_TTS_INTERMEDIATE_CHANNELS
    cache_enabled: bool = True

    def __post_init__(self) -> None:
        self.provider_id = (self.provider_id or "edge_tts").strip()
        self.voice_id = (self.voice_id or "").strip()
        if "(" in self.voice_id:
            self.voice_id = self.voice_id.split("(", 1)[0].strip()
        self.api_key = (self.api_key or "").strip()
        self.base_url = (self.base_url or "").strip().rstrip("/")
        self.speed_rate = max(0.5, min(1.5, float(self.speed_rate)))
        self.volume_percent = max(0, min(200, int(self.volume_percent)))
        self.pitch_hz = max(-20, min(20, int(self.pitch_hz)))
        self.max_fit_speed = max(1.0, min(1.35, float(self.max_fit_speed)))
        self.min_fit_speed = max(0.5, min(1.0, float(self.min_fit_speed)))
        self.max_workers = max(1, min(DEFAULT_TTS_MAX_WORKERS, int(self.max_workers)))
        self.concurrent_requests = max(
            1, min(DEFAULT_TTS_CONCURRENT_REQUESTS, int(self.concurrent_requests))
        )
        self.batch_size = max(1, int(self.batch_size))
        self.sample_rate = max(16000, int(self.sample_rate))
        self.channels = 1 if int(self.channels) <= 1 else 2


@dataclass(slots=True)
class TTSRequest:
    """Single synthesis request sent to a TTSProvider backend."""

    text: str
    voice_id: str
    speed_rate: float = 1.0
    volume_percent: int = 100
    pitch_hz: int = 0


@dataclass(slots=True)
class TTSRawAudio:
    """Raw audio produced by a provider prior to FFmpeg duration measurement & fitting."""

    file_path: str
    provider_id: str
    voice_id: str
    applied_pitch_natively: bool = False
    applied_speed_natively: bool = False
    applied_volume_natively: bool = False


class TTSProvider(ABC):
    """Provider-independent interface for Khmer TTS synthesis."""

    def __init__(self, config: TTSProviderConfig) -> None:
        self._config = config

    @property
    def config(self) -> TTSProviderConfig:
        return self._config

    @property
    @abstractmethod
    def capabilities(self) -> TTSProviderCapabilities:
        """Declare provider Khmer support, pitch/speed controls, and concurrency caps."""

    @abstractmethod
    def list_khmer_voices(self) -> list[KhmerVoiceSpec]:
        """Return strictly verified Khmer voices supported by this provider."""

    def verify_khmer_support(self, voice_id: str | None = None) -> KhmerVoiceSpec:
        """Verify provider & requested voice truly support Khmer; raise otherwise."""
        caps = self.capabilities
        if not caps.supports_khmer:
            raise UnsupportedKhmerVoiceError(
                f"TTS provider '{caps.display_name}' does not support Khmer (km-KH) speech."
            )

        voices = self.list_khmer_voices()
        if not voices:
            raise UnsupportedKhmerVoiceError(
                f"TTS provider '{caps.display_name}' has no verified Khmer voices available."
            )

        target_id = (voice_id or self._config.voice_id or "").strip()
        if "(" in target_id:
            target_id = target_id.split("(", 1)[0].strip()

        for spec in voices:
            if spec.voice_id == target_id and spec.verified_khmer:
                return spec

        supported_list = ", ".join(v.voice_id for v in voices)
        raise UnsupportedKhmerVoiceError(
            f"Voice '{target_id}' is not a verified Khmer voice for '{caps.display_name}'. "
            f"Supported Khmer voices: {supported_list}"
        )

    @abstractmethod
    def synthesize(
        self,
        request: TTSRequest,
        output_dir: Path,
        file_stem: str,
    ) -> TTSRawAudio:
        """Synthesize `request.text` into a raw audio file under `output_dir`."""

    def close(self) -> None:
        return None
