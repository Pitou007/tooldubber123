"""Per-project temporary file management (never modifies original media)."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path


class ProjectTempManager:
    """Manages isolated temporary directories for each project's extracted audio and thumbnails."""

    def __init__(self, temp_root: Path | str | None = None) -> None:
        self._root = (
            Path(temp_root)
            if temp_root is not None
            else Path(tempfile.gettempdir()) / "hakz_tool_temp"
        )
        self._root.mkdir(parents=True, exist_ok=True)

    def project_temp_dir(self, project_id: int | None, workspace_dir: str = "") -> Path:
        """Return and ensure the temporary directory for a project."""
        if workspace_dir:
            path = Path(workspace_dir) / "temporary"
        elif project_id is not None:
            path = self._root / f"project_{project_id}"
        else:
            path = self._root / "session"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def thumbnail_path_for(
        self, video_path: str, project_id: int | None = None, workspace_dir: str = ""
    ) -> Path:
        """Return deterministic JPEG thumbnail path inside the project's temp directory."""
        temp_dir = self.project_temp_dir(project_id, workspace_dir)
        digest = hashlib.sha1(video_path.encode("utf-8", errors="ignore")).hexdigest()[:12]
        return temp_dir / f"thumb_{digest}.jpg"

    def audio_wav_path_for(
        self, video_path: str, project_id: int | None = None, workspace_dir: str = ""
    ) -> Path:
        """Return extracted 16kHz mono WAV path inside the project's temp directory."""
        temp_dir = self.project_temp_dir(project_id, workspace_dir)
        stem = Path(video_path).stem[:40] or "audio"
        return temp_dir / f"{stem}_16k_mono.wav"

    def cleanup_project_temp(self, project_id: int | None, workspace_dir: str = "") -> None:
        """Remove temporary files for a project without touching original source media."""
        target = self.project_temp_dir(project_id, workspace_dir)
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
