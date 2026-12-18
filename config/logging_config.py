"""Centralized logging configuration writing rotating logs to `logs/`."""

from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_FILE_NAME = "hakz_tool.log"
DEFAULT_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_default_logs_dir(base_dir: Path | str | None = None) -> Path:
    """Return the application logs directory (per-user %APPDATA%/HakzTool/logs when frozen)."""
    if base_dir is not None:
        return Path(base_dir) / "logs"
    env_dir = os.environ.get("HAKZ_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir) / "logs"
    if getattr(sys, "frozen", False):
        if os.name == "nt":
            base = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
        else:
            base = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
        return base / "HakzTool" / "logs"
    return Path(__file__).resolve().parent.parent / "logs"


def setup_logging(
    logs_dir: Path | str | None = None,
    level: str = "INFO",
) -> Path:
    """Configure root logger with console + UTF-8 rotating file output under `logs/`."""
    target_dir = Path(logs_dir) if logs_dir is not None else get_default_logs_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    log_file = target_dir / LOG_FILE_NAME

    numeric_level = getattr(logging, (level or "INFO").upper(), logging.INFO)
    root_logger = logging.getLogger("hakz_tool")
    root_logger.setLevel(numeric_level)

    # Clear existing handlers on re-init so tests/restarts don't duplicate log lines.
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(DEFAULT_LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")

    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(numeric_level)
    stream_handler.setFormatter(formatter)

    root_logger.addHandler(file_handler)
    root_logger.addHandler(stream_handler)
    root_logger.propagate = False
    return log_file


def shutdown_logging() -> None:
    """Flush and close all file/stream handlers cleanly during app shutdown."""
    logger = logging.getLogger("hakz_tool")
    for handler in list(logger.handlers):
        try:
            handler.flush()
            handler.close()
        except Exception:
            pass
        logger.removeHandler(handler)
