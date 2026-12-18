"""Resource-aware persistent job scheduler & live throughput/ETA tracker for RTX 4050 + 16 GB RAM."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

from config.settings import PerformanceConfig
from database.repository import ProjectRepository
from infrastructure.system_monitor import SystemTelemetry


class QueueFullError(RuntimeError):
    """Raised when persistent queue reaches its bounded capacity."""


@dataclass(slots=True)
class ResourceLimits:
    """Concurrency and memory headroom caps optimized for RTX 4050 + 16 GB RAM."""

    transcription_gpu_jobs: int = 1
    whisper_model: str = "large-v3-turbo"
    whisper_compute_type: str = "float16"
    whisper_batch_size: int = 4
    whisper_model_workers: int = 1
    translation_concurrent_requests: int = 3
    tts_concurrent_requests: int = 2
    rendering_jobs: int = 1
    background_cpu_workers: int = 2
    max_queued_jobs: int = 24
    gpu_vram_reserve_mb: int = 512
    ram_headroom_gb: float = 1.5
    allow_ffmpeg_with_transcription: bool = False

    @classmethod
    def from_performance_config(cls, perf: PerformanceConfig) -> "ResourceLimits":
        return cls(
            transcription_gpu_jobs=1,
            whisper_model=perf.default_whisper_model,
            whisper_compute_type=perf.whisper_compute_type,
            whisper_batch_size=perf.whisper_batch_size,
            whisper_model_workers=1,
            translation_concurrent_requests=perf.translation_concurrent_requests,
            tts_concurrent_requests=perf.tts_concurrent_requests,
            rendering_jobs=1,
            background_cpu_workers=perf.background_cpu_workers,
            max_queued_jobs=perf.max_queued_jobs,
            gpu_vram_reserve_mb=perf.gpu_vram_reserve_mb,
            ram_headroom_gb=perf.ram_headroom_gb,
        )


@dataclass(slots=True)
class PipelineMetricsSnapshot:
    """Live pipeline progress, speed, and conservative ETA (never fabricated)."""

    active_job: str = "Idle"
    current_stage: str = "Idle"
    completed_segments: int = 0
    total_segments: int = 0
    remaining_segments: int = 0
    segments_per_sec: float | None = None
    audio_realtime_x: float | None = None
    eta_seconds: float | None = None


class PipelineMetricsTracker:
    """Tracks real wall-clock throughput & conservative ETA across pipeline stages."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_job = "Idle"
        self._stage = "Idle"
        self._started_at: float | None = None
        self._completed = 0
        self._total = 0
        self._processed_audio_sec = 0.0
        self._samples = 0

    def start_stage(
        self,
        job_name: str,
        stage: str,
        total_units: int,
        *,
        initial_completed: int = 0,
    ) -> None:
        with self._lock:
            self._active_job = job_name
            self._stage = stage
            self._started_at = time.monotonic()
            self._total = max(0, int(total_units))
            self._completed = max(0, min(int(initial_completed), self._total)) if self._total else max(0, int(initial_completed))
            self._processed_audio_sec = 0.0
            self._samples = 0

    def update_progress(
        self,
        completed_units: int,
        *,
        total_units: int | None = None,
        processed_audio_seconds: float | None = None,
    ) -> PipelineMetricsSnapshot:
        with self._lock:
            if total_units is not None:
                self._total = max(0, int(total_units))
            new_completed = max(0, int(completed_units))
            if new_completed > self._completed:
                self._samples += 1
            self._completed = new_completed
            if processed_audio_seconds is not None and processed_audio_seconds >= 0:
                self._processed_audio_sec = float(processed_audio_seconds)
        return self.snapshot()

    def finish_stage(self, status_stage: str = "Completed") -> PipelineMetricsSnapshot:
        with self._lock:
            self._active_job = "Idle"
            self._stage = status_stage
            self._started_at = None
        return self.snapshot()

    def snapshot(self) -> PipelineMetricsSnapshot:
        with self._lock:
            remaining = max(0, self._total - self._completed) if self._total > 0 else 0
            seg_rate: float | None = None
            audio_x: float | None = None
            eta: float | None = None

            if (
                self._started_at is not None
                and self._samples >= 2
                and self._completed > 0
            ):
                elapsed = time.monotonic() - self._started_at
                if elapsed >= 0.25:
                    seg_rate = self._completed / elapsed
                    if self._processed_audio_sec > 0:
                        audio_x = self._processed_audio_sec / elapsed
                    if remaining > 0 and seg_rate > 0:
                        eta = remaining / seg_rate

            return PipelineMetricsSnapshot(
                active_job=self._active_job,
                current_stage=self._stage,
                completed_segments=self._completed,
                total_segments=self._total,
                remaining_segments=remaining,
                segments_per_sec=seg_rate,
                audio_realtime_x=audio_x,
                eta_seconds=eta,
            )


class ResourceAwareScheduler:
    """Bounded persistent job queue & RTX 4050/16 GB RAM admission controller."""

    def __init__(
        self,
        repo: ProjectRepository,
        limits: ResourceLimits | None = None,
    ) -> None:
        self._repo = repo
        self.limits = limits or ResourceLimits()
        self._lock = threading.Lock()
        self._active_slots: dict[str, set[str]] = {
            "transcribe_gpu": set(),
            "render": set(),
            "translate": set(),
            "tts": set(),
            "background_cpu": set(),
        }

    def recover_on_startup(self) -> int:
        """Reset interrupted 'running' queue entries back to 'queued' for clean resume."""
        return self._repo.recover_interrupted_persistent_jobs()

    def enqueue_job(
        self,
        *,
        project_id: int | None,
        job_type: str,
        stage: str = "",
        payload: dict[str, Any] | None = None,
        priority: int = 100,
        max_retries: int = 2,
        total_units: int = 0,
    ) -> int:
        """Enqueue a job in SQLite while enforcing the bounded queue limit."""
        pending = self._repo.count_pending_queued_jobs()
        if pending >= self.limits.max_queued_jobs:
            raise QueueFullError(
                f"Persistent job queue is full ({pending}/{self.limits.max_queued_jobs}). "
                "Wait for queued work to complete or cancel pending jobs."
            )
        return self._repo.enqueue_persistent_job(
            project_id=project_id,
            job_type=job_type,
            stage=stage or job_type,
            payload=payload,
            priority=priority,
            max_retries=max_retries,
            total_units=total_units,
            max_queue_size=self.limits.max_queued_jobs,
        )

    def can_admit(
        self,
        job_type: str,
        telemetry: SystemTelemetry | None = None,
    ) -> tuple[bool, str]:
        """Check slot caps, GPU mutual exclusion, and RAM/VRAM headroom."""
        with self._lock:
            gpu_busy = len(self._active_slots["transcribe_gpu"])
            render_busy = len(self._active_slots["render"])
            cpu_busy = len(self._active_slots["background_cpu"])

            if job_type in ("transcribe", "transcribe_gpu"):
                if gpu_busy >= self.limits.transcription_gpu_jobs:
                    return False, "Only 1 Whisper GPU model job may run simultaneously."
                if render_busy > 0 and not self.limits.allow_ffmpeg_with_transcription:
                    return False, "Deferring transcription while FFmpeg rendering is active."
            elif job_type in ("render", "video_edit", "story_visual_render"):
                if render_busy >= self.limits.rendering_jobs:
                    return False, "Only 1 rendering/FFmpeg export job may run at once."
                if gpu_busy > 0 and not self.limits.allow_ffmpeg_with_transcription:
                    return False, "Deferring FFmpeg rendering while GPU transcription is active."
            elif job_type in ("extract_audio", "media_download", "background_cpu"):
                if cpu_busy >= self.limits.background_cpu_workers:
                    return False, f"Background CPU workers busy ({cpu_busy}/{self.limits.background_cpu_workers})."

        if telemetry is not None:
            if telemetry.ram_total_gb > 0:
                ram_free_gb = max(0.0, telemetry.ram_total_gb - telemetry.ram_used_gb)
                if ram_free_gb < self.limits.ram_headroom_gb and job_type in (
                    "transcribe",
                    "transcribe_gpu",
                    "render",
                    "video_edit",
                ):
                    return (
                        False,
                        f"Low system RAM headroom ({ram_free_gb:.2f} GB free < {self.limits.ram_headroom_gb:.1f} GB required).",
                    )
            if telemetry.vram_total_mb > 0 and job_type in ("transcribe", "transcribe_gpu"):
                vram_free_mb = max(0, telemetry.vram_total_mb - telemetry.vram_used_mb)
                if vram_free_mb < self.limits.gpu_vram_reserve_mb:
                    return (
                        False,
                        f"Insufficient free GPU VRAM ({vram_free_mb} MiB free < {self.limits.gpu_vram_reserve_mb} MiB reserve).",
                    )
        return True, "Ready"

    def acquire_slot(
        self,
        job_type: str,
        token: str,
        telemetry: SystemTelemetry | None = None,
    ) -> tuple[bool, str]:
        """Atomically verify resource constraints and reserve a worker slot."""
        ok, reason = self.can_admit(job_type, telemetry=telemetry)
        if not ok:
            return False, reason
        bucket = self._slot_bucket(job_type)
        with self._lock:
            self._active_slots[bucket].add(token)
        return True, "Acquired"

    def release_slot(self, job_type: str, token: str) -> None:
        bucket = self._slot_bucket(job_type)
        with self._lock:
            self._active_slots[bucket].discard(token)

    def active_slot_counts(self) -> dict[str, int]:
        with self._lock:
            return {k: len(v) for k, v in self._active_slots.items()}

    def claim_next_queued_job(
        self,
        telemetry: SystemTelemetry | None = None,
    ) -> dict[str, Any] | None:
        """Pick the highest-priority queued job that satisfies current resource constraints."""
        for job in self._repo.list_persistent_jobs(status_filter=("queued",), limit=25):
            ok, _reason = self.can_admit(job["job_type"], telemetry=telemetry)
            if ok:
                self._repo.mark_persistent_job_running(job["id"])
                job["status"] = "running"
                job["attempts"] += 1
                return job
        return None

    def update_job_units(self, job_id: int, completed_units: int, total_units: int | None = None) -> None:
        self._repo.update_persistent_job_units(
            job_id, completed_units=completed_units, total_units=total_units
        )

    def complete_job(self, job_id: int) -> str:
        return self._repo.finish_persistent_job(job_id, status="completed")

    def fail_job(self, job_id: int, error_message: str, *, allow_retry: bool = True) -> str:
        return self._repo.finish_persistent_job(
            job_id,
            status="failed",
            error_message=error_message,
            retry_if_allowed=allow_retry,
        )

    def cancel_job(self, job_id: int) -> str:
        return self._repo.finish_persistent_job(
            job_id,
            status="cancelled",
            error_message="Cancelled by user.",
            retry_if_allowed=False,
        )

    @staticmethod
    def _slot_bucket(job_type: str) -> str:
        if job_type in ("transcribe", "transcribe_gpu"):
            return "transcribe_gpu"
        if job_type in ("render", "video_edit", "story_visual_render"):
            return "render"
        if job_type == "translate":
            return "translate"
        if job_type == "tts":
            return "tts"
        return "background_cpu"
