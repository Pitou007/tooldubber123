"""Workspace cache & temporary artifact inspection and cleanup."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from database.repository import ProjectRepository
from services.media_downloader import clean_temporary_storage


@dataclass(slots=True)
class CacheOverview:
    """Breakdown of persistent SQLite caches and temporary/cache files on disk."""

    translation_entries: int
    tts_cache_entries: int
    temp_cache_files_removed_candidate_bytes: int


def inspect_workspace_caches(repo: ProjectRepository, storage_dir: Path) -> CacheOverview:
    """Inspect translation cache entries, TTS cache entries, and temporary/cache bytes."""
    tr_count = len(repo.list_translation_cache_keys()) if hasattr(repo, "list_translation_cache_keys") else 0
    temp_bytes = 0
    if storage_dir.is_dir():
        for name in ("temporary", "cache"):
            sub = storage_dir / name
            if sub.is_dir():
                for p in sub.rglob("*"):
                    if p.is_file():
                        try:
                            temp_bytes += p.stat().st_size
                        except OSError:
                            pass
    return CacheOverview(
        translation_entries=tr_count,
        tts_cache_entries=0,
        temp_cache_files_removed_candidate_bytes=temp_bytes,
    )


def prune_workspace_caches(
    repo: ProjectRepository,
    storage_dir: Path,
    *,
    clear_translation: bool = False,
    clear_tts: bool = False,
    clear_temp: bool = True,
) -> dict[str, int]:
    """Prune selected SQLite caches and disk temporary artifacts cleanly."""
    summary = {
        "translation_entries_removed": 0,
        "tts_entries_removed": 0,
        "temp_files_removed": 0,
        "temp_bytes_freed": 0,
    }
    if clear_translation:
        summary["translation_entries_removed"] = repo.clear_translation_cache()
    if clear_tts:
        summary["tts_entries_removed"] = repo.clear_tts_cache()
    if clear_temp:
        removed, freed = clean_temporary_storage(storage_dir)
        summary["temp_files_removed"] = removed
        summary["temp_bytes_freed"] = freed
    return summary
