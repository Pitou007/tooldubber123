"""Application startup bootstrap: directories, logging, SQLite DB, and dependency checks."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from config.logging_config import setup_logging
from config.settings import AppConfig, load_app_config
from database.repository import ProjectRepository
from infrastructure.hardware import (
    HardwareProfile,
    detect_hardware_profile,
    format_hardware_summary,
)
from utils.ffmpeg_helper import check_ffmpeg_tools


@dataclass(slots=True)
class BootstrapReport:
    """Result of Phase 1 startup checks and initialization."""

    config: AppConfig
    storage_dirs: dict[str, Path]
    log_file: Path
    repository: ProjectRepository
    ffmpeg_available: bool
    ffmpeg_message: str
    ffprobe_available: bool
    hardware_profile: HardwareProfile
    warnings: list[str] = field(default_factory=list)


def ensure_storage_directories(storage_root: Path) -> dict[str, Path]:
    """Create standard storage subdirectories for projects, cache, temp, and exports."""
    subdirs = {
        "root": storage_root,
        "projects": storage_root / "projects",
        "cache": storage_root / "cache",
        "temporary": storage_root / "temporary",
        "exports": storage_root / "exports",
    }
    for folder in subdirs.values():
        folder.mkdir(parents=True, exist_ok=True)
    return subdirs


def bootstrap_application(
    base_dir: Path | str | None = None,
    config_path: Path | str | None = None,
    db_path: Path | str | None = None,
) -> BootstrapReport:
    """Initialize directories, logging, configuration, SQLite DB, and environment checks."""
    app_cfg = load_app_config(
        base_dir=base_dir,
        config_path=config_path,
        db_path=db_path,
    )
    storage_dirs = ensure_storage_directories(app_cfg.storage_dir)
    log_file = setup_logging(logs_dir=app_cfg.logs_dir, level=app_cfg.log_level)
    logger = logging.getLogger("hakz_tool.bootstrap")

    logger.info("Starting Hakz Tool bootstrap...")
    repo = ProjectRepository(
        db_path=app_cfg.db_path,
        workspaces_root=storage_dirs["projects"],
    )
    logger.info("SQLite database initialized at '%s'.", app_cfg.db_path)

    warnings: list[str] = []
    ffmpeg_ok, ffmpeg_msg, ffprobe_path = check_ffmpeg_tools()
    ffprobe_ok = bool(ffprobe_path or shutil.which("ffprobe"))

    if not ffmpeg_ok:
        warn = (
            f"FFmpeg is unavailable ({ffmpeg_msg}). Audio extraction, TTS fitting, "
            "and MP4 export require FFmpeg on your system PATH."
        )
        warnings.append(warn)
        logger.warning(warn)
    else:
        logger.info("FFmpeg detected: %s", ffmpeg_msg)

    if not ffprobe_ok:
        warn = (
            "FFprobe was not found on PATH. Video stream inspection and duration "
            "detection will be limited until FFprobe is installed."
        )
        warnings.append(warn)
        logger.warning(warn)

    hw_profile = detect_hardware_profile()
    logger.info(format_hardware_summary(hw_profile))

    if hw_profile.ctranslate2_cuda_devices > 0 and not hw_profile.cuda_ready:
        missing_parts: list[str] = []
        if not hw_profile.cublas_available:
            missing_parts.append("cublas64_12.dll (CUDA Toolkit 12.x)")
        if not hw_profile.cudnn_available:
            missing_parts.append("cudnn_ops64_9.dll / cudnn64_9.dll (cuDNN 9.x)")
        warn = (
            f"NVIDIA GPU '{hw_profile.gpu_name}' detected, but Faster-Whisper CUDA "
            f"dependencies are missing ({', '.join(missing_parts)}). "
            "Transcription will fall back safely to CPU (int8) until those DLLs are on PATH."
        )
        warnings.append(warn)
        logger.warning(warn)
    elif hw_profile.ctranslate2_cuda_devices == 0:
        logger.info("No CUDA device reported by CTranslate2; CPU (int8) will be used for ASR.")

    return BootstrapReport(
        config=app_cfg,
        storage_dirs=storage_dirs,
        log_file=log_file,
        repository=repo,
        ffmpeg_available=ffmpeg_ok,
        ffmpeg_message=ffmpeg_msg,
        ffprobe_available=ffprobe_ok,
        hardware_profile=hw_profile,
        warnings=warnings,
    )
