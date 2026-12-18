"""SQLAlchemy ORM models for Hakz Tool projects, segments, and job history."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for Hakz Tool ORM models."""


class Project(Base):
    """Saved translation/dubbing project with workspace and recovery checkpoint."""

    __tablename__ = "projects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    source_type: Mapped[str] = mapped_column(String(40), default="video", nullable=False)
    source_path: Mapped[str] = mapped_column(Text, default="", nullable=False)
    workspace_dir: Mapped[str] = mapped_column(Text, default="", nullable=False)
    source_language: Mapped[str] = mapped_column(String(64), default="Chinese", nullable=False)
    target_language: Mapped[str] = mapped_column(String(64), default="Khmer (km)", nullable=False)
    settings_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    status: Mapped[str] = mapped_column(String(40), default="created", nullable=False)
    last_completed_stage: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    checkpoint_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    segments: Mapped[list[SegmentRecord]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
        order_by="SegmentRecord.segment_index",
    )
    jobs: Mapped[list[ProcessingJob]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
        order_by="ProcessingJob.id.desc()",
    )


class SegmentRecord(Base):
    """Persisted timed segment with transcription, Khmer text, and TTS metadata."""

    __tablename__ = "segments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False
    )
    segment_index: Mapped[int] = mapped_column(Integer, nullable=False)
    start_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    end_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    original_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    khmer_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    status: Mapped[str] = mapped_column(String(40), default="Pending", nullable=False)
    audio_path: Mapped[str] = mapped_column(Text, default="", nullable=False)
    raw_audio_duration: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    fitted_audio_duration: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    speed_factor: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    words_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    source_segment_id: Mapped[int | None] = mapped_column(Integer, nullable=True)

    project: Mapped[Project] = relationship(back_populates="segments")


class ProcessingJob(Base):
    """Execution history and recovery checkpoints for long-running pipeline stages."""

    __tablename__ = "processing_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=False
    )
    stage: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(40), default="running", nullable=False)
    progress_percent: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    checkpoint_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    message: Mapped[str] = mapped_column(Text, default="", nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    project: Mapped[Project] = relationship(back_populates="jobs")


class GlossaryEntryRecord(Base):
    """Persisted glossary term for consistent character/location/title/term translation."""

    __tablename__ = "glossary_entries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=True
    )
    category: Mapped[str] = mapped_column(String(40), default="character", nullable=False)
    source_term: Mapped[str] = mapped_column(String(255), nullable=False)
    target_term: Mapped[str] = mapped_column(String(255), nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    case_sensitive: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class TranslationCacheRecord(Base):
    """Persistent SQLite cache mapping source text + provider/model/glossary hash to Khmer."""

    __tablename__ = "translation_cache"

    cache_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    provider_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    source_language: Mapped[str] = mapped_column(String(64), nullable=False)
    target_language: Mapped[str] = mapped_column(String(64), nullable=False)
    source_text: Mapped[str] = mapped_column(Text, nullable=False)
    translated_text: Mapped[str] = mapped_column(Text, nullable=False)
    glossary_hash: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    last_used_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )


class TTSAudioCacheRecord(Base):
    """Persistent SQLite cache metadata for synthesized Khmer TTS WAV clips."""

    __tablename__ = "tts_audio_cache"

    cache_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    provider_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    voice_id: Mapped[str] = mapped_column(String(128), nullable=False)
    khmer_text: Mapped[str] = mapped_column(Text, nullable=False)
    audio_path: Mapped[str] = mapped_column(Text, nullable=False)
    raw_duration: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    fitted_duration: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    speed_factor: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    status: Mapped[str] = mapped_column(String(40), default="OK", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    last_used_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )


class ExportHistoryRecord(Base):
    """Validated MP4 export history with encoder, geometry, duration, and status."""

    __tablename__ = "export_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=True
    )
    source_video_path: Mapped[str] = mapped_column(Text, default="", nullable=False)
    output_path: Mapped[str] = mapped_column(Text, nullable=False)
    encoder_used: Mapped[str] = mapped_column(String(64), default="libx264", nullable=False)
    resolution: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    fps: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    duration_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    subtitle_mode: Mapped[str] = mapped_column(String(32), default="none", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="completed", nullable=False)
    validation_summary: Mapped[str] = mapped_column(Text, default="", nullable=False)
    error_message: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class DownloadHistoryRecord(Base):
    """Authorized media download & local import audit history with SHA-256 deduplication."""

    __tablename__ = "download_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=True
    )
    url: Mapped[str] = mapped_column(Text, default="", nullable=False)
    normalized_url: Mapped[str] = mapped_column(String(1024), index=True, default="", nullable=False)
    title: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    filename: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    local_path: Mapped[str] = mapped_column(Text, default="", nullable=False)
    source_kind: Mapped[str] = mapped_column(String(32), default="direct_http", nullable=False)
    mime_type: Mapped[str] = mapped_column(String(128), default="", nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(64), index=True, default="", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="completed", nullable=False)
    error_message: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class JobQueueRecord(Base):
    """Persistent bounded job queue supporting checkpoints, retry policies, and resume."""

    __tablename__ = "job_queue"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True, nullable=True
    )
    job_type: Mapped[str] = mapped_column(String(48), index=True, nullable=False)
    stage: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    status: Mapped[str] = mapped_column(String(32), index=True, default="queued", nullable=False)
    priority: Mapped[int] = mapped_column(Integer, default=100, nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    max_retries: Mapped[int] = mapped_column(Integer, default=2, nullable=False)
    completed_units: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_units: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error_message: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
