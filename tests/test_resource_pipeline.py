"""Tests for RTX 4050/16 GB RAM resource limits, persistent job queue, memory guard & metrics."""

from __future__ import annotations

import struct
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from config.settings import load_performance_config
from core.job_queue import (
    PipelineMetricsTracker,
    QueueFullError,
    ResourceAwareScheduler,
    ResourceLimits,
)
from database.repository import ProjectRepository
from infrastructure.memory_cleanup import (
    acquire_gpu_model,
    has_active_gpu_model,
    release_gpu_model,
    safe_release_gpu_and_ram,
)
from infrastructure.system_monitor import SystemTelemetry
from services.cache_manager import prune_workspace_caches
from services.long_video_pipeline import transcribe_video_resumable


def _write_wav(path: Path, duration_sec: float = 4.0) -> None:
    rate = 16000
    frames = int(duration_sec * rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(struct.pack("<h", 500) * frames)


def test_rtx4050_resource_limits_defaults() -> None:
    perf = load_performance_config()
    limits = ResourceLimits.from_performance_config(perf)
    assert limits.transcription_gpu_jobs == 1
    assert limits.whisper_model == "large-v3-turbo"
    assert limits.whisper_compute_type == "float16"
    assert limits.whisper_batch_size == 4
    assert limits.whisper_model_workers == 1
    assert limits.translation_concurrent_requests == 3
    assert limits.tts_concurrent_requests == 2
    assert limits.rendering_jobs == 1
    assert limits.background_cpu_workers == 2
    assert limits.max_queued_jobs == 24


def test_persistent_bounded_queue_retry_cancel_and_recovery(tmp_path: Path) -> None:
    repo = ProjectRepository(db_path=tmp_path / "q.db", workspaces_root=tmp_path / "ws")
    proj = repo.create_project("Long Drama", source_type="video", source_path="ep1.mp4")
    limits = ResourceLimits(max_queued_jobs=3)
    scheduler = ResourceAwareScheduler(repo, limits=limits)

    j1 = scheduler.enqueue_job(project_id=proj.id, job_type="transcribe", max_retries=1, total_units=10)
    j2 = scheduler.enqueue_job(project_id=proj.id, job_type="translate", priority=50, total_units=10)
    j3 = scheduler.enqueue_job(project_id=proj.id, job_type="tts", total_units=10)

    # Unbounded queue prevention
    with pytest.raises(QueueFullError, match="full"):
        scheduler.enqueue_job(project_id=proj.id, job_type="render")

    # Priority ordering claims j2 first
    claimed = scheduler.claim_next_queued_job()
    assert claimed is not None and claimed["id"] == j2

    # Crash/restart recovery puts running j2 back to 'queued'
    recovered = scheduler.recover_on_startup()
    assert recovered == 1
    assert repo.list_persistent_jobs()[0]["status"] == "queued"

    # Retry policy: first failure re-queues; second failure exceeds max_retries=1 -> 'failed'
    c1 = scheduler.claim_next_queued_job()
    assert c1 is not None
    # Claim j1 cleanly by cancelling j2 first
    scheduler.cancel_job(j2)
    c_tr = scheduler.claim_next_queued_job()
    assert c_tr is not None and c_tr["id"] == j1
    assert scheduler.fail_job(j1, "Transient OOM", allow_retry=True) == "queued"
    c_tr_retry = scheduler.claim_next_queued_job()
    assert c_tr_retry is not None and c_tr_retry["id"] == j1
    assert scheduler.fail_job(j1, "Permanent failure", allow_retry=True) == "failed"

    # Cancellation does not re-queue j3
    assert scheduler.cancel_job(j3) == "cancelled"


def test_resource_scheduler_mutual_exclusion_and_headroom(tmp_path: Path) -> None:
    repo = ProjectRepository(db_path=tmp_path / "sched.db", workspaces_root=tmp_path / "ws")
    scheduler = ResourceAwareScheduler(repo, ResourceLimits())

    healthy = SystemTelemetry(ram_used_gb=8.0, ram_total_gb=16.0, vram_used_mb=900, vram_total_mb=6144)

    ok1, _ = scheduler.acquire_slot("transcribe", "w1", telemetry=healthy)
    assert ok1 is True

    # Never allow second simultaneous GPU Whisper model
    ok2, reason2 = scheduler.acquire_slot("transcribe", "w2", telemetry=healthy)
    assert ok2 is False and "1 Whisper GPU" in reason2

    # Avoid running heavy FFmpeg rendering simultaneously with active GPU transcription
    ok_rnd, reason_rnd = scheduler.acquire_slot("render", "r1", telemetry=healthy)
    assert ok_rnd is False and "FFmpeg" in reason_rnd

    scheduler.release_slot("transcribe", "w1")

    # Reject GPU transcription when free VRAM < reserve (512 MiB) or free RAM < 1.5 GB
    low_vram = SystemTelemetry(ram_used_gb=8.0, ram_total_gb=16.0, vram_used_mb=5900, vram_total_mb=6144)
    ok_v, reason_v = scheduler.can_admit("transcribe", telemetry=low_vram)
    assert ok_v is False and "VRAM" in reason_v

    low_ram = SystemTelemetry(ram_used_gb=15.2, ram_total_gb=16.0, vram_used_mb=800, vram_total_mb=6144)
    ok_r, reason_r = scheduler.can_admit("render", telemetry=low_ram)
    assert ok_r is False and "RAM" in reason_r

    # Bounded background CPU workers = 2
    assert scheduler.acquire_slot("background_cpu", "c1")[0] is True
    assert scheduler.acquire_slot("background_cpu", "c2")[0] is True
    assert scheduler.acquire_slot("background_cpu", "c3")[0] is False


def test_gpu_memory_guard_never_clears_active_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    acquire_gpu_model("unit_test_whisper")
    try:
        mid_report = safe_release_gpu_and_ram(force_gc=True, allow_gpu_purge=True)
        assert mid_report.gpu_cache_cleared is False
        assert mid_report.active_gpu_models >= 1
        assert "Active GPU model" in mid_report.skipped_reason
    finally:
        release_gpu_model("unit_test_whisper")

    after_report = safe_release_gpu_and_ram(force_gc=True, allow_gpu_purge=True)
    assert after_report.active_gpu_models == 0

    # Verify chunked transcription holds GPU lease during chunk inference & releases cleanly afterwards
    wav_path = tmp_path / "audio.wav"
    _write_wav(wav_path, duration_sec=2.0)
    monkeypatch.setattr(
        "services.long_video_pipeline.extract_audio_to_wav",
        lambda _s, dst: Path(dst).write_bytes(wav_path.read_bytes()) or dst,
    )

    lease_states_during_transcribe: list[bool] = []

    class FakeModel:
        def transcribe(self, _audio, **_kw):
            lease_states_during_transcribe.append(has_active_gpu_model())
            return (
                iter([SimpleNamespace(start=0.0, end=1.0, text="你好", avg_logprob=-0.1, words=[])]),
                SimpleNamespace(language="zh", language_probability=0.99, duration=2.0),
            )

    monkeypatch.setattr("services.long_video_pipeline._load_whisper_model", lambda *_a, **_kw: FakeModel())
    transcribe_video_resumable("v.mp4", workspace_dir=tmp_path / "ws", chunk_seconds=10)
    assert lease_states_during_transcribe == [True]
    assert has_active_gpu_model() is False


def test_metrics_tracker_conservative_eta_and_cache_prune(tmp_path: Path) -> None:
    tracker = PipelineMetricsTracker()
    tracker.start_stage("Translate Ep1", "Translating", total_units=10)
    snap0 = tracker.snapshot()
    assert snap0.eta_seconds is None
    assert snap0.segments_per_sec is None
    assert snap0.remaining_segments == 10

    time.sleep(0.30)
    tracker.update_progress(2)
    tracker.update_progress(4, processed_audio_seconds=12.0)
    snap = tracker.snapshot()
    assert snap.completed_segments == 4
    assert snap.remaining_segments == 6
    assert snap.segments_per_sec is not None and snap.segments_per_sec > 0
    assert snap.eta_seconds is not None and snap.eta_seconds > 0

    repo = ProjectRepository(db_path=tmp_path / "c.db", workspaces_root=tmp_path / "ws")
    storage = tmp_path / "storage"
    (storage / "temporary").mkdir(parents=True)
    (storage / "temporary" / "scratch.wav").write_bytes(b"a" * 400)
    res = prune_workspace_caches(repo, storage, clear_temp=True)
    assert res["temp_files_removed"] == 1
    assert res["temp_bytes_freed"] == 400
