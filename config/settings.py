"""Application configuration loading and pre-job validation."""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from core.exceptions import ConfigurationError
from core.models import StudioSettings
from database.db import get_default_db_path
from infrastructure.credentials import get_gemini_api_key
from utils.config_helper import get_default_config_path, load_local_settings


def get_project_root() -> Path:
    """Return the read-only bundle root (supports both source checkout and PyInstaller builds)."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_writable_data_root() -> Path:
    """Return a writable root for storage and logs (uses %APPDATA% when installed/frozen)."""
    env_dir = os.environ.get("HAKZ_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    if getattr(sys, "frozen", False):
        if os.name == "nt":
            base = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
        else:
            base = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
        return base / "HakzTool"
    return get_project_root()


def get_resource_path(relative_path: str) -> Path:
    """Resolve a read-only bundled resource path across source and packaged EXE runs."""
    if getattr(sys, "frozen", False):
        exe_candidate = Path(sys.executable).resolve().parent / relative_path
        if exe_candidate.exists():
            return exe_candidate
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            mei_candidate = Path(meipass) / relative_path
            if mei_candidate.exists():
                return mei_candidate
    return Path(__file__).resolve().parent.parent / relative_path


@dataclass(slots=True)
class PerformanceConfig:
    """Pipeline performance tuning loaded from config/performance.yaml."""

    chunk_seconds: int = 600
    overlap_seconds: float = 10.0
    default_whisper_model: str = "large-v3-turbo"
    whisper_compute_type: str = "float16"
    whisper_batch_size: int = 4
    beam_size: int = 1
    cpu_threads: int = 4
    model_workers: int = 1
    vad_filter: bool = True
    word_timestamps: bool = True
    condition_on_previous_text: bool = True
    supported_whisper_models: tuple[str, ...] = (
        "large-v3-turbo",
        "large-v3",
        "medium",
        "small",
        "base",
        "tiny",
    )
    translation_default_provider: str = "gemini"
    translation_chunk_chars: int = 500
    translation_max_chunk_chars: int = 800
    translation_concurrent_requests: int = 3
    translation_context_sentences: int = 2
    translation_batch_size: int = 15
    translation_max_retries: int = 3
    translation_retry_base_delay: float = 1.5
    translation_timeout_seconds: float = 90.0
    translation_rate_limit_rpm: int = 60
    translation_cache_enabled: bool = True
    tts_default_provider: str = "edge_tts"
    tts_max_workers: int = 2
    tts_concurrent_requests: int = 2
    tts_batch_size: int = 10
    tts_intermediate_channels: int = 1
    tts_cache_enabled: bool = True
    tts_max_speed_factor: float = 1.3
    tts_sample_rate: int = 44100
    tts_channels: int = 2
    render_video_codec: str = "h264_nvenc"
    render_fallback_codec: str = "libx264"
    render_nvenc_preset: str = "p4"
    render_nvenc_tune: str = "hq"
    render_nvenc_rc: str = "vbr"
    render_nvenc_cq: int = 23
    render_audio_codec: str = "aac"
    render_audio_bitrate: str = "192k"
    render_audio_sample_rate: int = 44100
    render_crf: int = 20
    render_preset: str = "medium"
    render_workers: int = 1
    transcription_gpu_jobs: int = 1
    background_cpu_workers: int = 2
    max_queued_jobs: int = 24
    gpu_vram_reserve_mb: int = 512
    ram_headroom_gb: float = 1.5


@dataclass(slots=True)
class AppConfig:
    """Resolved runtime configuration for Hakz Tool."""

    root_dir: Path
    logs_dir: Path
    storage_dir: Path
    db_path: Path
    settings_path: Path
    log_level: str = "INFO"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)


def load_performance_config(yaml_path: Path | str | None = None) -> PerformanceConfig:
    """Load performance tuning settings from config/performance.yaml."""
    path = Path(yaml_path) if yaml_path is not None else get_project_root() / "config" / "performance.yaml"
    if not path.is_file():
        return PerformanceConfig()

    try:
        raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return PerformanceConfig()

    tr = raw.get("transcription") or {}
    tl = raw.get("translation") or {}
    tts = raw.get("tts") or {}
    rnd = raw.get("rendering") or {}
    rsc = raw.get("resources") or {}

    models = tr.get("supported_models") or [
        "large-v3-turbo",
        "large-v3",
        "medium",
        "small",
        "base",
        "tiny",
    ]
    raw_batch = int(tr.get("batch_size", 4))
    batch_size = raw_batch if raw_batch in (2, 4, 6, 8) else 4
    return PerformanceConfig(
        chunk_seconds=max(30, int(tr.get("chunk_seconds", 600))),
        overlap_seconds=max(0.0, float(tr.get("overlap_seconds", 10.0))),
        default_whisper_model=str(tr.get("default_model", "large-v3-turbo")),
        whisper_compute_type=str(tr.get("compute_type", "float16")),
        whisper_batch_size=batch_size,
        beam_size=max(1, int(tr.get("beam_size", 1))),
        cpu_threads=max(1, int(tr.get("cpu_threads", 4))),
        model_workers=1,  # Strict single Whisper model worker on GPU
        vad_filter=bool(tr.get("vad_filter", True)),
        word_timestamps=bool(tr.get("word_timestamps", True)),
        condition_on_previous_text=bool(tr.get("condition_on_previous_text", True)),
        supported_whisper_models=tuple(str(m) for m in models),
        translation_default_provider=str(tl.get("default_provider", "gemini")),
        translation_chunk_chars=max(100, int(tl.get("chunk_chars", 500))),
        translation_max_chunk_chars=max(200, int(tl.get("max_chunk_chars", 800))),
        translation_concurrent_requests=max(1, int(tl.get("concurrent_requests", 3))),
        translation_context_sentences=max(0, min(2, int(tl.get("context_sentences", 2)))),
        translation_batch_size=max(1, int(tl.get("batch_size", 15))),
        translation_max_retries=max(0, int(tl.get("max_retries", 3))),
        translation_retry_base_delay=max(0.2, float(tl.get("retry_base_delay_seconds", 1.5))),
        translation_timeout_seconds=max(5.0, float(tl.get("request_timeout_seconds", 90.0))),
        translation_rate_limit_rpm=max(1, int(tl.get("rate_limit_rpm", 60))),
        translation_cache_enabled=bool(tl.get("cache_enabled", True)),
        tts_default_provider=str(tts.get("default_provider", "edge_tts")),
        tts_max_workers=max(1, min(2, int(tts.get("max_workers", 2)))),
        tts_concurrent_requests=max(1, min(2, int(tts.get("concurrent_requests", 2)))),
        tts_batch_size=max(1, int(tts.get("batch_size", 10))),
        tts_intermediate_channels=int(tts.get("intermediate_channels", 1)),
        tts_cache_enabled=bool(tts.get("cache_enabled", True)),
        tts_max_speed_factor=max(1.0, float(tts.get("max_speed_factor", 1.3))),
        tts_sample_rate=int(tts.get("target_sample_rate", 44100)),
        tts_channels=int(tts.get("target_channels", 2)),
        render_video_codec=str(rnd.get("video_codec", "h264_nvenc")),
        render_fallback_codec=str(rnd.get("fallback_video_codec", "libx264")),
        render_nvenc_preset=str(rnd.get("nvenc_preset", "p4")),
        render_nvenc_tune=str(rnd.get("nvenc_tune", "hq")),
        render_nvenc_rc=str(rnd.get("nvenc_rc", "vbr")),
        render_nvenc_cq=int(rnd.get("nvenc_cq", 23)),
        render_audio_codec=str(rnd.get("audio_codec", "aac")),
        render_audio_bitrate=str(rnd.get("audio_bitrate", "192k")),
        render_audio_sample_rate=int(rnd.get("audio_sample_rate", 44100)),
        render_crf=int(rnd.get("crf", 20)),
        render_preset=str(rnd.get("preset", "medium")),
        render_workers=max(1, min(1, int(rnd.get("rendering_workers", 1)))),
        transcription_gpu_jobs=max(1, min(1, int(rsc.get("transcription_gpu_jobs", 1)))),
        background_cpu_workers=max(1, min(4, int(rsc.get("background_cpu_workers", 2)))),
        max_queued_jobs=max(1, int(rsc.get("max_queued_jobs", 24))),
        gpu_vram_reserve_mb=max(128, int(rsc.get("gpu_vram_reserve_mb", 512))),
        ram_headroom_gb=max(0.5, float(rsc.get("ram_headroom_gb", 1.5))),
    )


def load_app_config(
    base_dir: Path | str | None = None,
    env_file: Path | str | None = None,
    config_path: Path | str | None = None,
    db_path: Path | str | None = None,
) -> AppConfig:
    """Load environment variables, YAML performance config, and local user settings."""
    root = Path(base_dir) if base_dir is not None else get_project_root()
    data_root = Path(base_dir) if base_dir is not None else get_writable_data_root()

    dotenv_path = Path(env_file) if env_file is not None else data_root / ".env"
    if not dotenv_path.is_file() and env_file is None:
        dotenv_path = root / ".env"
    if dotenv_path.is_file():
        try:
            from dotenv import load_dotenv

            load_dotenv(dotenv_path=dotenv_path, override=False)
        except Exception:
            pass

    resolved_settings = (
        Path(config_path) if config_path is not None else get_default_config_path()
    )
    saved = load_local_settings(resolved_settings)

    env_storage = os.environ.get("HAKZ_STORAGE_DIR", "").strip()
    storage_dir = Path(env_storage) if env_storage else data_root / "storage"

    env_db = os.environ.get("HAKZ_DB_PATH", "").strip()
    resolved_db = (
        Path(db_path)
        if db_path is not None
        else (Path(env_db) if env_db else get_default_db_path())
    )

    logs_dir = data_root / "logs"
    log_level = os.environ.get("HAKZ_LOG_LEVEL", "INFO").strip().upper() or "INFO"
    api_key = get_gemini_api_key(resolved_settings)
    gemini_model = str(saved.get("gemini_model", "") or "gemini-3.8-flash").strip()
    perf = load_performance_config(get_resource_path("config/performance.yaml") if base_dir is None else root / "config" / "performance.yaml")

    return AppConfig(
        root_dir=root,
        logs_dir=logs_dir,
        storage_dir=storage_dir,
        db_path=resolved_db,
        settings_path=resolved_settings,
        log_level=log_level,
        gemini_api_key=api_key,
        gemini_model=gemini_model or "gemini-3.8-flash",
        performance=perf,
    )


def validate_job_configuration(
    stage: str,
    settings: StudioSettings,
    *,
    video_path: str = "",
    has_audio_track: bool = True,
    segments_count: int = 0,
    has_tts_audio: bool = False,
    check_ffmpeg: bool = True,
) -> None:
    """Validate configuration and environment requirements before starting any job.

    Raises:
        ConfigurationError: If required inputs, credentials, or tools are missing/invalid.
    """
    normalized = stage.strip().lower()

    if normalized in ("transcribe", "tts", "export"):
        if check_ffmpeg and not shutil.which("ffmpeg"):
            raise ConfigurationError(
                "FFmpeg is missing or not found on PATH. Install FFmpeg before running this job."
            )

    if normalized == "transcribe":
        if not video_path or not Path(video_path).is_file():
            raise ConfigurationError("Import a valid local video file before transcribing.")
        if not has_audio_track:
            raise ConfigurationError("The imported video has no audio track to transcribe.")
        allowed = ("tiny", "base", "small", "medium", "large-v3", "large-v3-turbo")
        if settings.whisper_model not in allowed:
            raise ConfigurationError(
                f"Unsupported Whisper model '{settings.whisper_model}'. Choose one of {allowed}."
            )

    elif normalized == "translate":
        if segments_count <= 0:
            raise ConfigurationError(
                "No segments available to translate. Transcribe audio, import a document, or load an SRT first."
            )
        if not settings.gemini_api_key.strip():
            raise ConfigurationError(
                "Gemini API key is missing. Enter your key in Settings or set GEMINI_API_KEY."
            )
        prompt_file = get_project_root() / "prompts" / "translate.txt"
        if not prompt_file.is_file() or not prompt_file.read_text(encoding="utf-8").strip():
            raise ConfigurationError(
                f"Translation system prompt is missing or empty: {prompt_file}"
            )

    elif normalized == "tts":
        if segments_count <= 0:
            raise ConfigurationError("No segments available for Khmer voice generation.")
        if settings.tts_provider == "Gemini TTS" and not settings.gemini_api_key.strip():
            raise ConfigurationError("Gemini TTS requires a valid Gemini API key in Settings.")

    elif normalized == "export":
        if not video_path or not Path(video_path).is_file():
            raise ConfigurationError("Import a valid video before exporting.")
        if not has_tts_audio:
            raise ConfigurationError(
                "No generated Khmer voice clips found. Run 'Generate Khmer Voice' before exporting."
            )
        if not (0.25 <= settings.playback_speed <= 4.0):
            raise ConfigurationError(
                f"Playback speed {settings.playback_speed}x is out of valid range (0.25x–4.0x)."
            )
        if (
            settings.trim_start_seconds is not None
            and settings.trim_end_seconds is not None
            and settings.trim_end_seconds <= settings.trim_start_seconds
        ):
            raise ConfigurationError(
                "Trim End time must be greater than Trim Start time."
            )
