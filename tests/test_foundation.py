"""Phase 1 project foundation tests: config, logging, bootstrap, validation, and DB."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from app.bootstrap import bootstrap_application, ensure_storage_directories
from config.logging_config import setup_logging, shutdown_logging
from config.settings import load_app_config, load_performance_config, validate_job_configuration
from core.exceptions import ConfigurationError
from core.models import StudioSettings
from infrastructure.hardware import HardwareProfile


def test_performance_yaml_and_app_config_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    perf = load_performance_config()
    assert perf.chunk_seconds == 600
    assert "large-v3" in perf.supported_whisper_models
    assert perf.tts_max_speed_factor == 1.3

    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=env_test_key\nHAKZ_LOG_LEVEL=DEBUG\n", encoding="utf-8")
    monkeypatch.setenv("GEMINI_API_KEY", "env_test_key")
    monkeypatch.setenv("HAKZ_LOG_LEVEL", "DEBUG")

    cfg = load_app_config(
        base_dir=tmp_path,
        env_file=env_file,
        config_path=tmp_path / "settings.json",
        db_path=tmp_path / "hakz.db",
    )
    assert cfg.gemini_api_key == "env_test_key"
    assert cfg.log_level == "DEBUG"
    assert cfg.logs_dir == tmp_path / "logs"
    assert cfg.storage_dir == tmp_path / "storage"


def test_logging_writes_to_logs_directory_and_shuts_down(tmp_path: Path) -> None:
    logs_dir = tmp_path / "logs"
    log_file = setup_logging(logs_dir=logs_dir, level="INFO")
    logger = logging.getLogger("hakz_tool.test")
    logger.info("Foundation logging verification message")
    shutdown_logging()

    assert log_file.is_file()
    assert "Foundation logging verification message" in log_file.read_text(encoding="utf-8")


def test_pre_job_configuration_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"mp4")

    settings = StudioSettings(gemini_api_key="test-key", whisper_model="small")

    # Missing FFmpeg triggers ConfigurationError
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(ConfigurationError, match="FFmpeg is missing"):
        validate_job_configuration("transcribe", settings, video_path=str(video))

    monkeypatch.setattr(shutil, "which", lambda name: f"C:/ffmpeg/{name}.exe")

    # Invalid trim range triggers ConfigurationError
    bad_trim = StudioSettings(
        gemini_api_key="test-key",
        trim_start_seconds=10.0,
        trim_end_seconds=5.0,
    )
    with pytest.raises(ConfigurationError, match="Trim End"):
        validate_job_configuration(
            "export", bad_trim, video_path=str(video), has_tts_audio=True
        )

    # Missing API key triggers ConfigurationError on translate
    no_key = StudioSettings(gemini_api_key="")
    with pytest.raises(ConfigurationError, match="Gemini API key is missing"):
        validate_job_configuration("translate", no_key, segments_count=2)

    # Valid config passes cleanly
    validate_job_configuration(
        "export", settings, video_path=str(video), has_tts_audio=True
    )


def test_bootstrap_creates_storage_db_logs_and_dependency_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dirs = ensure_storage_directories(tmp_path / "storage")
    assert set(dirs.keys()) == {"root", "projects", "cache", "temporary", "exports"}
    assert all(p.is_dir() for p in dirs.values())

    monkeypatch.setattr(
        "app.bootstrap.check_ffmpeg_tools",
        lambda: (False, "FFmpeg not found on PATH", ""),
    )
    monkeypatch.setattr("shutil.which", lambda _name: None)
    monkeypatch.setattr(
        "app.bootstrap.detect_hardware_profile",
        lambda: HardwareProfile(
            os_name="Windows",
            os_version="10",
            python_version="3.11.0",
            cpu_name="13th Gen Intel(R) Core(TM) i7-13650HX",
            cpu_generation="13th Gen (i7)",
            cpu_cores=14,
            cpu_threads=20,
            ram_total_gb=16.0,
            gpu_name="NVIDIA GeForce RTX 4050 Laptop GPU",
            gpu_vram_mb=6141,
            gpu_driver_version="555.97",
            ctranslate2_cuda_devices=1,
            cublas_available=False,
            cudnn_available=False,
            cuda_ready=False,
        ),
    )

    report = bootstrap_application(
        base_dir=tmp_path,
        config_path=tmp_path / "settings.json",
        db_path=tmp_path / "hakz.db",
    )
    try:
        assert report.log_file.is_file()
        assert (tmp_path / "hakz.db").is_file()
        assert (tmp_path / "storage" / "projects").is_dir()
        assert (tmp_path / "storage" / "exports").is_dir()
        assert not report.ffmpeg_available
        assert any("FFmpeg is unavailable" in w for w in report.warnings)
        assert any("cublas64_12.dll" in w for w in report.warnings)
    finally:
        shutdown_logging()
