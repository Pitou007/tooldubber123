"""Repository layer for project management, checkpoints, and processing history."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from core.models import Segment, SegmentStatus
from database.db import get_default_workspaces_root, init_database
from database.models import (
    DownloadHistoryRecord,
    ExportHistoryRecord,
    GlossaryEntryRecord,
    JobQueueRecord,
    ProcessingJob,
    Project,
    SegmentRecord,
    TTSAudioCacheRecord,
    TranslationCacheRecord,
)
from services.translation.glossary import GlossaryEntry, normalize_category


@dataclass(slots=True)
class ProjectSnapshot:
    """Thread-safe detached representation of a saved Project."""

    id: int
    name: str
    source_type: str
    source_path: str
    workspace_dir: str
    source_language: str
    target_language: str
    status: str
    last_completed_stage: str
    checkpoint: dict[str, Any]
    segment_count: int
    created_at: datetime
    updated_at: datetime


@dataclass(slots=True)
class JobSnapshot:
    """Thread-safe detached representation of a ProcessingJob history entry."""

    id: int
    project_id: int
    project_name: str
    stage: str
    status: str
    progress_percent: int
    checkpoint: dict[str, Any]
    message: str
    started_at: datetime
    finished_at: datetime | None


def _parse_json(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _status_from_str(value: str) -> SegmentStatus:
    for member in SegmentStatus:
        if member.value == value:
            return member
    return SegmentStatus.PENDING


class ProjectRepository:
    """SQLite-backed CRUD and checkpoint recovery operations for Hakz Tool."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        workspaces_root: Path | str | None = None,
    ) -> None:
        self._session_factory: sessionmaker[Session] = init_database(db_path)
        self._workspaces_root = (
            Path(workspaces_root)
            if workspaces_root is not None
            else get_default_workspaces_root()
        )
        self._workspaces_root.mkdir(parents=True, exist_ok=True)

    def create_project(
        self,
        name: str,
        source_type: str = "video",
        source_path: str = "",
        source_language: str = "Chinese",
        target_language: str = "Khmer (km)",
        settings: dict[str, Any] | None = None,
    ) -> ProjectSnapshot:
        """Create a new project record and allocate its persistent workspace folder."""
        with self._session_factory() as session:
            project = Project(
                name=name.strip() or "Untitled Project",
                source_type=source_type,
                source_path=source_path,
                source_language=source_language,
                target_language=target_language,
                settings_json=json.dumps(settings or {}, ensure_ascii=False),
                status="created",
            )
            session.add(project)
            session.flush()
            workspace = self._workspaces_root / f"project_{project.id}"
            workspace.mkdir(parents=True, exist_ok=True)
            project.workspace_dir = str(workspace)
            session.commit()
            session.refresh(project)
            return self._to_project_snapshot(project, segment_count=0)

    def get_project(self, project_id: int) -> ProjectSnapshot | None:
        """Fetch a single project snapshot by ID."""
        with self._session_factory() as session:
            project = session.get(Project, project_id)
            if project is None:
                return None
            count = len(project.segments)
            return self._to_project_snapshot(project, segment_count=count)

    def list_projects(self) -> list[ProjectSnapshot]:
        """Return all projects ordered by most recently updated."""
        with self._session_factory() as session:
            rows = session.scalars(
                select(Project).order_by(Project.updated_at.desc(), Project.id.desc())
            ).all()
            return [
                self._to_project_snapshot(proj, segment_count=len(proj.segments))
                for proj in rows
            ]

    def delete_project(self, project_id: int) -> None:
        """Delete a project, its segments, and its job history."""
        with self._session_factory() as session:
            project = session.get(Project, project_id)
            if project is not None:
                session.delete(project)
                session.commit()

    def save_segments(self, project_id: int, segments: list[Segment]) -> None:
        """Replace all persisted segments for a project atomically."""
        with self._session_factory() as session:
            project = session.get(Project, project_id)
            if project is None:
                raise ValueError(f"Project {project_id} not found.")
            session.execute(
                delete(SegmentRecord).where(SegmentRecord.project_id == project_id)
            )
            for seg in segments:
                session.add(self._segment_to_record(project_id, seg))
            project.updated_at = datetime.now(timezone.utc)
            session.commit()

    def upsert_segments(self, project_id: int, segments: list[Segment]) -> None:
        """Insert or update a subset of segments by `segment_index` (checkpoint save)."""
        if not segments:
            return
        with self._session_factory() as session:
            project = session.get(Project, project_id)
            if project is None:
                return
            existing_rows = session.scalars(
                select(SegmentRecord).where(SegmentRecord.project_id == project_id)
            ).all()
            by_index = {rec.segment_index: rec for rec in existing_rows}

            for seg in segments:
                rec = by_index.get(seg.index)
                if rec is None:
                    session.add(self._segment_to_record(project_id, seg))
                else:
                    rec.start_seconds = seg.start_seconds
                    rec.end_seconds = seg.end_seconds
                    rec.original_text = seg.original_text
                    rec.khmer_text = seg.khmer_text
                    rec.status = seg.status.value
                    rec.audio_path = seg.audio_path
                    rec.raw_audio_duration = seg.raw_audio_duration
                    rec.fitted_audio_duration = seg.fitted_audio_duration
                    rec.speed_factor = seg.speed_factor
                    rec.confidence = seg.confidence
                    rec.words_json = json.dumps(seg.words or [], ensure_ascii=False)
                    rec.source_segment_id = seg.source_segment_id
            project.updated_at = datetime.now(timezone.utc)
            session.commit()

    def load_segments(self, project_id: int) -> list[Segment]:
        """Load ordered Segment dataclasses for a project."""
        with self._session_factory() as session:
            rows = session.scalars(
                select(SegmentRecord)
                .where(SegmentRecord.project_id == project_id)
                .order_by(SegmentRecord.segment_index)
            ).all()
            return [
                Segment(
                    index=row.segment_index,
                    start_seconds=row.start_seconds,
                    end_seconds=row.end_seconds,
                    original_text=row.original_text,
                    khmer_text=row.khmer_text,
                    status=_status_from_str(row.status),
                    audio_path=row.audio_path,
                    raw_audio_duration=row.raw_audio_duration,
                    fitted_audio_duration=row.fitted_audio_duration,
                    speed_factor=row.speed_factor,
                    confidence=row.confidence,
                    words=self._parse_words_json(row.words_json),
                    source_segment_id=row.source_segment_id,
                )
                for row in rows
            ]

    def update_checkpoint(
        self,
        project_id: int,
        *,
        status: str | None = None,
        last_completed_stage: str | None = None,
        checkpoint_updates: dict[str, Any] | None = None,
    ) -> None:
        """Merge recovery checkpoint metadata on a project."""
        with self._session_factory() as session:
            project = session.get(Project, project_id)
            if project is None:
                return
            if status is not None:
                project.status = status
            if last_completed_stage is not None:
                project.last_completed_stage = last_completed_stage
            if checkpoint_updates:
                merged = _parse_json(project.checkpoint_json)
                merged.update(checkpoint_updates)
                project.checkpoint_json = json.dumps(merged, ensure_ascii=False)
            project.updated_at = datetime.now(timezone.utc)
            session.commit()

    def start_job(
        self,
        project_id: int,
        stage: str,
        message: str = "",
        checkpoint: dict[str, Any] | None = None,
    ) -> int:
        """Record a new processing job start and return its ID."""
        with self._session_factory() as session:
            job = ProcessingJob(
                project_id=project_id,
                stage=stage,
                status="running",
                progress_percent=0,
                checkpoint_json=json.dumps(checkpoint or {}, ensure_ascii=False),
                message=message,
            )
            session.add(job)
            session.commit()
            session.refresh(job)
            return job.id

    def update_job(
        self,
        job_id: int,
        progress_percent: int,
        message: str = "",
        checkpoint: dict[str, Any] | None = None,
    ) -> None:
        """Update progress and checkpoint state for an active job."""
        with self._session_factory() as session:
            job = session.get(ProcessingJob, job_id)
            if job is None:
                return
            job.progress_percent = max(0, min(100, int(progress_percent)))
            if message:
                job.message = message
            if checkpoint is not None:
                merged = _parse_json(job.checkpoint_json)
                merged.update(checkpoint)
                job.checkpoint_json = json.dumps(merged, ensure_ascii=False)
            session.commit()

    def finish_job(
        self,
        job_id: int,
        status: str,
        progress_percent: int,
        message: str = "",
        checkpoint: dict[str, Any] | None = None,
    ) -> None:
        """Mark a processing job completed, failed, or cancelled."""
        with self._session_factory() as session:
            job = session.get(ProcessingJob, job_id)
            if job is None:
                return
            job.status = status
            job.progress_percent = max(0, min(100, int(progress_percent)))
            if message:
                job.message = message
            if checkpoint is not None:
                merged = _parse_json(job.checkpoint_json)
                merged.update(checkpoint)
                job.checkpoint_json = json.dumps(merged, ensure_ascii=False)
            job.finished_at = datetime.now(timezone.utc)
            session.commit()

    def list_history(
        self, project_id: int | None = None, limit: int = 100
    ) -> list[JobSnapshot]:
        """Return processing history entries (optionally filtered by project_id)."""
        with self._session_factory() as session:
            stmt = select(ProcessingJob).order_by(ProcessingJob.id.desc()).limit(limit)
            if project_id is not None:
                stmt = stmt.where(ProcessingJob.project_id == project_id)
            jobs = session.scalars(stmt).all()
            results: list[JobSnapshot] = []
            for job in jobs:
                proj_name = job.project.name if job.project is not None else f"Project #{job.project_id}"
                results.append(
                    JobSnapshot(
                        id=job.id,
                        project_id=job.project_id,
                        project_name=proj_name,
                        stage=job.stage,
                        status=job.status,
                        progress_percent=job.progress_percent,
                        checkpoint=_parse_json(job.checkpoint_json),
                        message=job.message,
                        started_at=job.started_at,
                        finished_at=job.finished_at,
                    )
                )
            return results

    @staticmethod
    def _parse_words_json(raw: str | None) -> list[dict[str, Any]]:
        if not raw:
            return []
        try:
            data = json.loads(raw)
        except Exception:
            return []
        return data if isinstance(data, list) else []

    @staticmethod
    def _segment_to_record(project_id: int, seg: Segment) -> SegmentRecord:
        return SegmentRecord(
            project_id=project_id,
            segment_index=seg.index,
            start_seconds=seg.start_seconds,
            end_seconds=seg.end_seconds,
            original_text=seg.original_text,
            khmer_text=seg.khmer_text,
            status=seg.status.value,
            audio_path=seg.audio_path,
            raw_audio_duration=seg.raw_audio_duration,
            fitted_audio_duration=seg.fitted_audio_duration,
            speed_factor=seg.speed_factor,
            confidence=seg.confidence,
            words_json=json.dumps(seg.words or [], ensure_ascii=False),
            source_segment_id=seg.source_segment_id,
        )

    @staticmethod
    def _to_project_snapshot(project: Project, segment_count: int) -> ProjectSnapshot:
        return ProjectSnapshot(
            id=project.id,
            name=project.name,
            source_type=project.source_type,
            source_path=project.source_path,
            workspace_dir=project.workspace_dir,
            source_language=project.source_language,
            target_language=project.target_language,
            status=project.status,
            last_completed_stage=project.last_completed_stage,
            checkpoint=_parse_json(project.checkpoint_json),
            segment_count=segment_count,
            created_at=project.created_at,
            updated_at=project.updated_at,
        )

    # ── Glossary CRUD ────────────────────────────────────────────────────────

    def list_glossary_entries(
        self,
        project_id: int | None = None,
        *,
        include_global: bool = True,
    ) -> list[GlossaryEntry]:
        """Return glossary entries ordered cleanly (project-specific + optional global entries)."""
        with self._session_factory() as session:
            stmt = select(GlossaryEntryRecord).order_by(
                GlossaryEntryRecord.category,
                GlossaryEntryRecord.id,
            )
            if project_id is not None and include_global:
                stmt = stmt.where(
                    (GlossaryEntryRecord.project_id == project_id)
                    | (GlossaryEntryRecord.project_id.is_(None))
                )
            elif project_id is not None:
                stmt = stmt.where(GlossaryEntryRecord.project_id == project_id)
            else:
                stmt = stmt.where(GlossaryEntryRecord.project_id.is_(None))

            rows = session.scalars(stmt).all()
            return [
                GlossaryEntry(
                    id=row.id,
                    project_id=row.project_id,
                    category=row.category,
                    source_term=row.source_term,
                    target_term=row.target_term,
                    notes=row.notes,
                    case_sensitive=row.case_sensitive,
                )
                for row in rows
            ]

    def upsert_glossary_entry(self, entry: GlossaryEntry) -> GlossaryEntry:
        """Create or update a glossary entry and return its persisted dataclass copy."""
        cat = normalize_category(entry.category)
        src = entry.source_term.strip()
        tgt = entry.target_term.strip()
        if not src or not tgt:
            raise ValueError("Both source term and Khmer target term are required.")

        with self._session_factory() as session:
            rec = session.get(GlossaryEntryRecord, entry.id) if entry.id is not None else None
            if rec is None:
                rec = GlossaryEntryRecord(
                    project_id=entry.project_id,
                    category=cat,
                    source_term=src,
                    target_term=tgt,
                    notes=entry.notes.strip(),
                    case_sensitive=bool(entry.case_sensitive),
                )
                session.add(rec)
            else:
                rec.project_id = entry.project_id
                rec.category = cat
                rec.source_term = src
                rec.target_term = tgt
                rec.notes = entry.notes.strip()
                rec.case_sensitive = bool(entry.case_sensitive)
            session.commit()
            session.refresh(rec)
            return GlossaryEntry(
                id=rec.id,
                project_id=rec.project_id,
                category=rec.category,
                source_term=rec.source_term,
                target_term=rec.target_term,
                notes=rec.notes,
                case_sensitive=rec.case_sensitive,
            )

    def save_glossary_entries(
        self,
        entries: list[GlossaryEntry],
        project_id: int | None = None,
    ) -> list[GlossaryEntry]:
        """Replace all glossary entries for `project_id` (or global scope if None)."""
        with self._session_factory() as session:
            del_stmt = delete(GlossaryEntryRecord)
            if project_id is None:
                del_stmt = del_stmt.where(GlossaryEntryRecord.project_id.is_(None))
            else:
                del_stmt = del_stmt.where(GlossaryEntryRecord.project_id == project_id)
            session.execute(del_stmt)

            for entry in entries:
                if not entry.source_term.strip() or not entry.target_term.strip():
                    continue
                session.add(
                    GlossaryEntryRecord(
                        project_id=project_id,
                        category=normalize_category(entry.category),
                        source_term=entry.source_term.strip(),
                        target_term=entry.target_term.strip(),
                        notes=entry.notes.strip(),
                        case_sensitive=bool(entry.case_sensitive),
                    )
                )
            session.commit()
        return self.list_glossary_entries(project_id=project_id, include_global=False)

    def delete_glossary_entry(self, entry_id: int) -> None:
        """Delete a single glossary entry by primary key ID."""
        with self._session_factory() as session:
            rec = session.get(GlossaryEntryRecord, entry_id)
            if rec is not None:
                session.delete(rec)
                session.commit()

    # ── Translation Cache CRUD ───────────────────────────────────────────────

    def get_cached_translation(self, cache_key: str) -> str | None:
        """Look up a previously translated Khmer line in SQLite."""
        with self._session_factory() as session:
            rec = session.get(TranslationCacheRecord, cache_key)
            if rec is None:
                return None
            rec.last_used_at = datetime.now(timezone.utc)
            session.commit()
            return rec.translated_text

    def put_cached_translations(
        self,
        items: list[tuple[str, str, str, str, str, str, str, str]],
    ) -> None:
        """Batch-insert or update translation cache records."""
        if not items:
            return
        with self._session_factory() as session:
            now = datetime.now(timezone.utc)
            for (
                cache_key,
                provider_id,
                model,
                source_language,
                target_language,
                source_text,
                translated_text,
                glossary_hash,
            ) in items:
                rec = session.get(TranslationCacheRecord, cache_key)
                if rec is None:
                    session.add(
                        TranslationCacheRecord(
                            cache_key=cache_key,
                            provider_id=provider_id,
                            model=model,
                            source_language=source_language,
                            target_language=target_language,
                            source_text=source_text,
                            translated_text=translated_text,
                            glossary_hash=glossary_hash,
                            created_at=now,
                            last_used_at=now,
                        )
                    )
                else:
                    rec.translated_text = translated_text
                    rec.last_used_at = now
            session.commit()

    def count_cached_translations(self) -> int:
        """Return total number of cached segment translations."""
        with self._session_factory() as session:
            return len(session.scalars(select(TranslationCacheRecord.cache_key)).all())

    def clear_translation_cache(self) -> int:
        """Delete all cached translations and return number removed."""
        with self._session_factory() as session:
            rows = session.scalars(select(TranslationCacheRecord.cache_key)).all()
            count = len(rows)
            session.execute(delete(TranslationCacheRecord))
            session.commit()
            return count

    # ── Per-Project Settings & TTS Cache CRUD ────────────────────────────────

    def get_project_settings(self, project_id: int) -> dict[str, Any]:
        """Return parsed per-project settings dictionary."""
        with self._session_factory() as session:
            project = session.get(Project, project_id)
            if project is None:
                return {}
            return _parse_json(project.settings_json)

    def update_project_settings(
        self, project_id: int, updates: dict[str, Any]
    ) -> None:
        """Merge voice/pipeline settings into a project's persisted `settings_json`."""
        if not updates:
            return
        with self._session_factory() as session:
            project = session.get(Project, project_id)
            if project is None:
                return
            merged = _parse_json(project.settings_json)
            merged.update(updates)
            project.settings_json = json.dumps(merged, ensure_ascii=False)
            project.updated_at = datetime.now(timezone.utc)
            session.commit()

    def get_cached_tts_audio(self, cache_key: str) -> dict[str, Any] | None:
        """Fetch cached TTS clip metadata if the backing WAV file still exists."""
        with self._session_factory() as session:
            rec = session.get(TTSAudioCacheRecord, cache_key)
            if rec is None:
                return None
            clip = Path(rec.audio_path)
            if not clip.is_file() or clip.stat().st_size == 0:
                session.delete(rec)
                session.commit()
                return None
            rec.last_used_at = datetime.now(timezone.utc)
            session.commit()
            return {
                "cache_key": rec.cache_key,
                "provider_id": rec.provider_id,
                "voice_id": rec.voice_id,
                "khmer_text": rec.khmer_text,
                "audio_path": rec.audio_path,
                "raw_duration": rec.raw_duration,
                "fitted_duration": rec.fitted_duration,
                "speed_factor": rec.speed_factor,
                "status": rec.status,
            }

    def put_cached_tts_audio(
        self,
        *,
        cache_key: str,
        provider_id: str,
        voice_id: str,
        khmer_text: str,
        audio_path: str,
        raw_duration: float,
        fitted_duration: float,
        speed_factor: float,
        status: str,
    ) -> None:
        """Insert or update a cached TTS WAV record in SQLite."""
        with self._session_factory() as session:
            now = datetime.now(timezone.utc)
            rec = session.get(TTSAudioCacheRecord, cache_key)
            if rec is None:
                session.add(
                    TTSAudioCacheRecord(
                        cache_key=cache_key,
                        provider_id=provider_id,
                        voice_id=voice_id,
                        khmer_text=khmer_text,
                        audio_path=audio_path,
                        raw_duration=raw_duration,
                        fitted_duration=fitted_duration,
                        speed_factor=speed_factor,
                        status=status,
                        created_at=now,
                        last_used_at=now,
                    )
                )
            else:
                rec.audio_path = audio_path
                rec.raw_duration = raw_duration
                rec.fitted_duration = fitted_duration
                rec.speed_factor = speed_factor
                rec.status = status
                rec.last_used_at = now
            session.commit()

    def count_cached_tts_audio(self) -> int:
        """Return number of cached TTS audio records."""
        with self._session_factory() as session:
            return len(session.scalars(select(TTSAudioCacheRecord.cache_key)).all())

    def clear_tts_cache(self) -> int:
        """Clear all TTS cache metadata rows from SQLite."""
        with self._session_factory() as session:
            rows = session.scalars(select(TTSAudioCacheRecord.cache_key)).all()
            count = len(rows)
            session.execute(delete(TTSAudioCacheRecord))
            session.commit()
            return count

    # ── Export History CRUD ──────────────────────────────────────────────────

    def record_export_history(
        self,
        *,
        project_id: int | None,
        source_video_path: str,
        output_path: str,
        encoder_used: str,
        resolution: str,
        fps: float,
        duration_seconds: float,
        file_size_bytes: int,
        subtitle_mode: str,
        status: str = "completed",
        validation_summary: str = "",
        error_message: str = "",
    ) -> int:
        """Persist a rendered MP4 export record in SQLite."""
        with self._session_factory() as session:
            rec = ExportHistoryRecord(
                project_id=project_id,
                source_video_path=source_video_path,
                output_path=output_path,
                encoder_used=encoder_used,
                resolution=resolution,
                fps=float(fps),
                duration_seconds=float(duration_seconds),
                file_size_bytes=int(file_size_bytes),
                subtitle_mode=subtitle_mode,
                status=status,
                validation_summary=validation_summary,
                error_message=error_message,
            )
            session.add(rec)
            session.commit()
            session.refresh(rec)
            return rec.id

    def list_export_history(
        self,
        project_id: int | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Return recent MP4 export history entries newest-first."""
        with self._session_factory() as session:
            stmt = select(ExportHistoryRecord).order_by(ExportHistoryRecord.id.desc()).limit(limit)
            if project_id is not None:
                stmt = stmt.where(ExportHistoryRecord.project_id == project_id)
            rows = session.scalars(stmt).all()
            return [
                {
                    "id": row.id,
                    "project_id": row.project_id,
                    "source_video_path": row.source_video_path,
                    "output_path": row.output_path,
                    "encoder_used": row.encoder_used,
                    "resolution": row.resolution,
                    "fps": row.fps,
                    "duration_seconds": row.duration_seconds,
                    "file_size_bytes": row.file_size_bytes,
                    "subtitle_mode": row.subtitle_mode,
                    "status": row.status,
                    "validation_summary": row.validation_summary,
                    "error_message": row.error_message,
                    "created_at": row.created_at,
                }
                for row in rows
            ]

    # ── Authorized Media Download History CRUD ───────────────────────────────

    def record_download_history(
        self,
        *,
        project_id: int | None,
        url: str,
        normalized_url: str = "",
        title: str = "",
        filename: str = "",
        local_path: str = "",
        source_kind: str = "direct_http",
        mime_type: str = "",
        file_size_bytes: int = 0,
        sha256_hash: str = "",
        status: str = "completed",
        error_message: str = "",
    ) -> int:
        """Persist an authorized media download or restriction event in SQLite."""
        with self._session_factory() as session:
            rec = DownloadHistoryRecord(
                project_id=project_id,
                url=url,
                normalized_url=normalized_url or url.strip(),
                title=title[:255],
                filename=filename[:255],
                local_path=local_path,
                source_kind=source_kind,
                mime_type=mime_type[:128],
                file_size_bytes=int(file_size_bytes),
                sha256_hash=sha256_hash[:64],
                status=status,
                error_message=error_message,
            )
            session.add(rec)
            session.commit()
            session.refresh(rec)
            return rec.id

    def list_download_history(
        self,
        project_id: int | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Return authorized media download history entries newest-first."""
        with self._session_factory() as session:
            stmt = select(DownloadHistoryRecord).order_by(DownloadHistoryRecord.id.desc()).limit(limit)
            if project_id is not None:
                stmt = stmt.where(DownloadHistoryRecord.project_id == project_id)
            rows = session.scalars(stmt).all()
            return [
                {
                    "id": row.id,
                    "project_id": row.project_id,
                    "url": row.url,
                    "normalized_url": row.normalized_url,
                    "title": row.title,
                    "filename": row.filename,
                    "local_path": row.local_path,
                    "source_kind": row.source_kind,
                    "mime_type": row.mime_type,
                    "file_size_bytes": row.file_size_bytes,
                    "sha256_hash": row.sha256_hash,
                    "status": row.status,
                    "error_message": row.error_message,
                    "created_at": row.created_at,
                }
                for row in rows
            ]

    def find_duplicate_download(
        self,
        *,
        normalized_url: str = "",
        sha256_hash: str = "",
    ) -> dict[str, Any] | None:
        """Find a completed download matching URL or SHA-256 hash whose file still exists on disk."""
        with self._session_factory() as session:
            for column, value in (
                (DownloadHistoryRecord.normalized_url, normalized_url.strip()),
                (DownloadHistoryRecord.sha256_hash, sha256_hash.strip()),
            ):
                if not value:
                    continue
                stmt = (
                    select(DownloadHistoryRecord)
                    .where(
                        column == value,
                        DownloadHistoryRecord.status == "completed",
                    )
                    .order_by(DownloadHistoryRecord.id.desc())
                )
                for row in session.scalars(stmt).all():
                    if row.local_path and Path(row.local_path).is_file():
                        return {
                            "id": row.id,
                            "url": row.url,
                            "title": row.title,
                            "filename": row.filename,
                            "local_path": row.local_path,
                            "file_size_bytes": row.file_size_bytes,
                            "sha256_hash": row.sha256_hash,
                            "source_kind": row.source_kind,
                            "mime_type": row.mime_type,
                        }
            return None

    def update_download_local_path(
        self,
        *,
        old_path: str,
        new_path: str,
        new_filename: str,
    ) -> int:
        """Update local_path & filename in download history when user renames a library file."""
        with self._session_factory() as session:
            rows = session.scalars(
                select(DownloadHistoryRecord).where(DownloadHistoryRecord.local_path == old_path)
            ).all()
            for row in rows:
                row.local_path = new_filename if not new_path else new_path
                row.filename = new_filename[:255]
            session.commit()
            return len(rows)

    def delete_download_history_entry(self, record_id: int) -> bool:
        """Delete a single entry from download history."""
        with self._session_factory() as session:
            res = session.execute(
                delete(DownloadHistoryRecord).where(DownloadHistoryRecord.id == record_id)
            )
            session.commit()
            return bool(res.rowcount)

    # ── Persistent Bounded Job Queue CRUD ────────────────────────────────────

    def count_pending_queued_jobs(self) -> int:
        """Return count of jobs currently queued or running."""
        with self._session_factory() as session:
            rows = session.scalars(
                select(JobQueueRecord.id).where(
                    JobQueueRecord.status.in_(("queued", "running"))
                )
            ).all()
            return len(rows)

    def enqueue_persistent_job(
        self,
        *,
        project_id: int | None,
        job_type: str,
        stage: str = "",
        payload: dict[str, Any] | None = None,
        priority: int = 100,
        max_retries: int = 2,
        total_units: int = 0,
        max_queue_size: int = 24,
    ) -> int:
        """Insert a job into SQLite persistent queue, enforcing a hard queue cap."""
        with self._session_factory() as session:
            pending = session.scalars(
                select(JobQueueRecord.id).where(
                    JobQueueRecord.status.in_(("queued", "running"))
                )
            ).all()
            if len(pending) >= max_queue_size:
                raise RuntimeError(
                    f"Job queue is full ({len(pending)}/{max_queue_size} pending). "
                    "Complete or cancel existing jobs before enqueueing more."
                )
            rec = JobQueueRecord(
                project_id=project_id,
                job_type=job_type,
                stage=stage or job_type,
                payload_json=json.dumps(payload or {}, ensure_ascii=False),
                status="queued",
                priority=int(priority),
                attempts=0,
                max_retries=max(0, int(max_retries)),
                completed_units=0,
                total_units=max(0, int(total_units)),
            )
            session.add(rec)
            session.commit()
            session.refresh(rec)
            return rec.id

    def list_persistent_jobs(
        self,
        *,
        status_filter: tuple[str, ...] | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List persistent queued/running/completed jobs ordered by priority & creation."""
        with self._session_factory() as session:
            stmt = select(JobQueueRecord).order_by(
                JobQueueRecord.priority.asc(), JobQueueRecord.id.asc()
            )
            if status_filter:
                stmt = stmt.where(JobQueueRecord.status.in_(status_filter))
            rows = session.scalars(stmt.limit(limit)).all()
            return [
                {
                    "id": row.id,
                    "project_id": row.project_id,
                    "job_type": row.job_type,
                    "stage": row.stage,
                    "payload": json.loads(row.payload_json or "{}"),
                    "status": row.status,
                    "priority": row.priority,
                    "attempts": row.attempts,
                    "max_retries": row.max_retries,
                    "completed_units": row.completed_units,
                    "total_units": row.total_units,
                    "error_message": row.error_message,
                    "created_at": row.created_at,
                    "started_at": row.started_at,
                    "finished_at": row.finished_at,
                }
                for row in rows
            ]

    def mark_persistent_job_running(self, job_id: int) -> None:
        with self._session_factory() as session:
            rec = session.get(JobQueueRecord, job_id)
            if rec is None:
                return
            rec.status = "running"
            rec.attempts += 1
            rec.started_at = datetime.now(timezone.utc)
            rec.error_message = ""
            session.commit()

    def update_persistent_job_units(
        self,
        job_id: int,
        *,
        completed_units: int,
        total_units: int | None = None,
    ) -> None:
        with self._session_factory() as session:
            rec = session.get(JobQueueRecord, job_id)
            if rec is None:
                return
            rec.completed_units = max(0, int(completed_units))
            if total_units is not None:
                rec.total_units = max(0, int(total_units))
            session.commit()

    def finish_persistent_job(
        self,
        job_id: int,
        *,
        status: str,
        error_message: str = "",
        retry_if_allowed: bool = False,
    ) -> str:
        """Complete, cancel, fail, or automatically re-queue a persistent job under retry policy."""
        with self._session_factory() as session:
            rec = session.get(JobQueueRecord, job_id)
            if rec is None:
                return status
            if retry_if_allowed and status == "failed" and rec.attempts <= rec.max_retries:
                rec.status = "queued"
                rec.error_message = error_message
                rec.finished_at = None
                session.commit()
                return "queued"
            rec.status = status
            rec.error_message = error_message
            rec.finished_at = datetime.now(timezone.utc)
            session.commit()
            return status

    def recover_interrupted_persistent_jobs(self) -> int:
        """Reset any stale 'running' jobs from a previous crash/restart back to 'queued'."""
        with self._session_factory() as session:
            rows = session.scalars(
                select(JobQueueRecord).where(JobQueueRecord.status == "running")
            ).all()
            for row in rows:
                row.status = "queued"
                row.error_message = "Recovered for resume after previous session interruption."
            session.commit()
            return len(rows)

    def clear_finished_persistent_jobs(self) -> int:
        """Remove completed, failed, and cancelled entries from job_queue."""
        with self._session_factory() as session:
            res = session.execute(
                delete(JobQueueRecord).where(
                    JobQueueRecord.status.in_(("completed", "failed", "cancelled"))
                )
            )
            session.commit()
            return int(res.rowcount or 0)
