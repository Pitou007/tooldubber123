"""Local persistent configuration helpers for Video Translator Studio."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

APP_CONFIG_DIR_NAME = "VideoTranslatorStudio"
CONFIG_FILE_NAME = "settings.json"


def get_default_config_path() -> Path:
    """Return the local user config file path for saving application settings."""
    if os.name == "nt":
        base_dir = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
    else:
        base_dir = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    return base_dir / APP_CONFIG_DIR_NAME / CONFIG_FILE_NAME


def load_local_settings(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load locally persisted settings from JSON, returning {} if missing or invalid."""
    path = Path(config_path) if config_path is not None else get_default_config_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_local_settings(
    updates: dict[str, Any], config_path: Path | str | None = None
) -> Path:
    """Merge and save local settings to disk as UTF-8 JSON."""
    path = Path(config_path) if config_path is not None else get_default_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    current = load_local_settings(path)
    current.update(updates)
    path.write_text(json.dumps(current, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
