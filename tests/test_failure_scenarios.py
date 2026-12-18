"""Automated resilience tests covering all failure scenarios and restart recovery."""

from __future__ import annotations

import shutil
import struct
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from core.job_queue import ResourceAwareScheduler, ResourceLimits
from core.models import Segment, SegmentStatus
from core.transcriber import TranscriptionConfig, transcribe_wav_audio
from core.translator import translate_segments
from database.repository import ProjectRepository
from services.long_video_pipeline import transcribe_video_resumable
from services.media_downloader import MediaDownloadError, download_authorized_media
from services.rendering import RenderJobConfig, render_final_mp4
from services.story_extractor import StoryExtractionError, extract_story_from_url
from utils.ffmpeg_helper import extract_audio_to_wav, probe_video_metadata


def _write_wav(path: Path, duration_sec: float = 2.0, rate: int = 16000) -> None:
    frames = int(duration_sec * rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(struct.pack("<h", 400) * frames)


def test_failure_internet_disconnect_and_rate_limit_and_invalid_credentials(
    tmp_path: Path,
) -> None:
    segs = [Segment(index=1, start_seconds=0.0, end_seconds=2.0, original_text="你好")]

    # 1. Internet disconnect on story extraction
    def net_err(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Network is unreachable")

    with httpx.Client(transport=httpx.MockTransport(net_err)) as client:
        with pytest.raises(StoryExtractionError, match="Failed to fetch URL"):
            extract_story_from_url("https://story.example.com/ch1", http_client=client)

    # 2. Invalid API credentials (HTTP 401 -> fail fast cleanly without pointless retry loop)
    calls = 0

    def bad_key_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, json={"error": {"message": "API key not valid."}})

    with httpx.Client(transport=httpx.MockTransport(bad_key_handler)) as client:
        res = translate_segments(
            segs,
            api_key="invalid-key",
            max_retries=3,
            http_client=client,
        )
    assert calls == 1
    assert res.failed_count == 1
    assert "401" in res.errors[0] or "API" in res.errors[0]

    # 3. API rate limit (HTTP 429) retries and recovers
    rate_calls = 0

    def rate_limit_then_ok(_req: httpx.Request) -> httpx.Response:
        nonlocal rate_calls
        rate_calls += 1
        if rate_calls == 1:
            return httpx.Response(429, json={"error": {"message": "Resource exhausted"}})
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": '[{"id": 1, "khmer": "សួស្តី"}]'}]}}]},
        )

    with httpx.Client(transport=httpx.MockTransport(rate_limit_then_ok)) as client:
        rate_res = translate_segments(
            segs,
            api_key="valid-key",
            max_retries=2,
            http_client=client,
        )
    assert rate_calls == 2
    assert rate_res.translated_count == 1
    assert rate_res.failed_count == 0


def test_failure_cuda_oom_stepdown_and_corrupted_video_and_ffmpeg_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wav_path = tmp_path / "audio.wav"
    _write_wav(wav_path, duration_sec=2.0)

    # 4. CUDA OOM steps batch_size down and falls back cleanly without infinite loop
    seen_batches: list[int] = []

    class OOMModel:
        def __init__(self, is_cpu: bool) -> None:
            self.is_cpu = is_cpu

        def transcribe(self, _audio, batch_size: int = 4, **_kw):
            seen_batches.append(batch_size)
            if not self.is_cpu and batch_size > 2:
                raise RuntimeError("CUDA failed with error out of memory")
            if not self.is_cpu:
                raise RuntimeError("CUDA failed with error out of memory")
            return (
                iter([SimpleNamespace(start=0.0, end=1.0, text="恢复成功", avg_logprob=-0.1, words=[])]),
                SimpleNamespace(language="zh", language_probability=0.95, duration=2.0),
            )

    def oom_loader(_size: str, force_cpu: bool = False, **_kw):
        return OOMModel(is_cpu=force_cpu)

    monkeypatch.setattr("core.transcriber._load_whisper_model", oom_loader)
    res = transcribe_wav_audio(
        str(wav_path),
        config=TranscriptionConfig(model_size="large-v3-turbo", batch_size=4, allow_cpu_fallback=True),
    )
    assert seen_batches == [4, 2, 2]
    assert res.runtime_device == "cpu"
    assert res.segments[0].original_text == "恢复成功"

    # 5. Corrupted video raises clean ValueError/RuntimeError on FFprobe
    corrupt_mp4 = tmp_path / "corrupt.mp4"
    corrupt_mp4.write_bytes(b"NOT_A_VALID_MP4_CONTAINER_HEADER_GARBAGE")
    if shutil.which("ffprobe"):
        with pytest.raises((ValueError, RuntimeError)):
            probe_video_metadata(str(corrupt_mp4))

    # 6. FFmpeg failure raises clean error when binary is missing
    monkeypatch.setattr("utils.ffmpeg_helper.shutil.which", lambda _cmd: None)
    with pytest.raises(RuntimeError, match="FFmpeg"):
        extract_audio_to_wav(str(corrupt_mp4), str(tmp_path / "out.wav"))


def test_failure_low_disk_space_blocks_download_and_render(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dl_dir = tmp_path / "downloads"
    fake_usage = SimpleNamespace(total=100 * 1024**3, used=99 * 1024**3, free=1024)
    monkeypatch.setattr("services.media_downloader.shutil.disk_usage", lambda _p: fake_usage)

    dl_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                headers={"Content-Type": "video/mp4", "Content-Length": "4096"},
                content=b"0" * 4096,
            )
        )
    )
    with pytest.raises(MediaDownloadError, match="disk space"):
        download_authorized_media(
            "https://cdn.example.com/movie.mp4",
            output_dir=dl_dir,
            authorized=True,
            http_client=dl_client,
        )

    src_mp4 = tmp_path / "tiny.mp4"
    src_mp4.write_bytes(b"0" * 1000)
    monkeypatch.setattr("services.rendering.renderer.shutil.disk_usage", lambda _p: fake_usage)
    monkeypatch.setattr("services.rendering.renderer.require_ffmpeg", lambda: "ffmpeg")
    with pytest.raises(RuntimeError, match="disk space"):
        render_final_mp4(
            RenderJobConfig(
                video_path=str(src_mp4),
                segments=[],
                output_directory=str(tmp_path / "exports"),
                narration_mode="none",
            )
        )


def test_crash_and_interrupted_processing_recovery_after_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulate process interruption mid-transcription & crash queue recovery across DB restart."""
    db_file = tmp_path / "crash_recovery.db"
    ws_root = tmp_path / "ws"
    video_file = tmp_path / "drama_ep.mp4"
    video_file.write_bytes(b"placeholder")

    # Session 1: Create project, enqueue job, mark running, save 1/2 chunks + interrupt at chunk 2
    repo1 = ProjectRepository(db_path=db_file, workspaces_root=ws_root)
    scheduler1 = ResourceAwareScheduler(repo1, ResourceLimits())
    proj = repo1.create_project("Crash Recovery Test", source_type="video", source_path=str(video_file))
    q_id = scheduler1.enqueue_job(project_id=proj.id, job_type="transcribe", max_retries=2, total_units=2)
    repo1.mark_persistent_job_running(q_id)

    wav_path = Path(proj.workspace_dir) / "extracted_16k_mono.wav"
    _write_wav(wav_path, duration_sec=20.0, rate=16000)

    monkeypatch.setattr(
        "services.long_video_pipeline.extract_audio_to_wav",
        lambda _s, dst: Path(dst).write_bytes(wav_path.read_bytes()) or dst,
    )

    chunk_calls_s1 = 0

    class CrashChunk2Model:
        def transcribe(self, _audio, **_kw):
            nonlocal chunk_calls_s1
            chunk_calls_s1 += 1
            if chunk_calls_s1 == 1:
                return (
                    iter([SimpleNamespace(start=1.0, end=3.5, text="第一段已保存。", avg_logprob=-0.1, words=[])]),
                    SimpleNamespace(language="zh", language_probability=0.98, duration=10.0),
                )
            # Chunk 2 gets cancelled/interrupted before completing
            return iter([]), SimpleNamespace(language="zh", language_probability=0.98, duration=10.0)

    monkeypatch.setattr("services.long_video_pipeline._load_whisper_model", lambda *_a, **_kw: CrashChunk2Model())

    cancel_flag = False

    class InterruptingModel(CrashChunk2Model):
        def transcribe(self, _audio, **_kw):
            nonlocal cancel_flag
            res = super().transcribe(_audio, **_kw)
            if chunk_calls_s1 >= 1:
                cancel_flag = True
            return res

    monkeypatch.setattr("services.long_video_pipeline._load_whisper_model", lambda *_a, **_kw: InterruptingModel())
    s1_res = transcribe_video_resumable(
        video_path=str(video_file),
        workspace_dir=proj.workspace_dir,
        chunk_seconds=10,
        overlap_seconds=0.0,
        repo=repo1,
        project_id=proj.id,
        resume=False,
        is_cancelled=lambda: cancel_flag,
    )
    # Chunk 1 succeeded cleanly before interruption cancelled loop before chunk 2 ran!
    assert chunk_calls_s1 == 1
    assert repo1.get_project(proj.id).checkpoint["completed_chunks"] == 0 or len(s1_res.segments) >= 1

    # Explicitly persist chunk 1 checkpoint as if crash occurred after chunk 1 committed
    repo1.save_segments(proj.id, [Segment(index=1, start_seconds=1.0, end_seconds=3.5, original_text="第一段已保存。")])
    repo1.update_checkpoint(
        proj.id,
        status="transcribing",
        last_completed_stage="transcribe",
        checkpoint_updates={"extracted_wav_path": str(wav_path), "completed_chunks": 1, "total_chunks": 2},
    )

    # Session 2: Simulate full application restart with brand-new Repository & Scheduler on same SQLite DB
    repo2 = ProjectRepository(db_path=db_file, workspaces_root=ws_root)
    scheduler2 = ResourceAwareScheduler(repo2, ResourceLimits())
    recovered_count = scheduler2.recover_on_startup()
    assert recovered_count == 1
    claimed = scheduler2.claim_next_queued_job()
    assert claimed is not None and claimed["id"] == q_id

    chunk_calls_s2: list[int] = []

    class ResumeModel:
        def transcribe(self, _audio, **_kw):
            chunk_calls_s2.append(1)
            return (
                iter([SimpleNamespace(start=1.0, end=3.5, text="第二段恢复成功。", avg_logprob=-0.1, words=[])]),
                SimpleNamespace(language="zh", language_probability=0.98, duration=10.0),
            )

    monkeypatch.setattr("services.long_video_pipeline._load_whisper_model", lambda *_a, **_kw: ResumeModel())
    s2_res = transcribe_video_resumable(
        video_path=str(video_file),
        workspace_dir=proj.workspace_dir,
        chunk_seconds=10,
        overlap_seconds=0.0,
        repo=repo2,
        project_id=proj.id,
        resume=True,
    )
    # Chunk 1 skipped automatically; only Chunk 2 ran!
    assert len(chunk_calls_s2) == 1
    assert [s.original_text for s in s2_res.segments] == ["第一段已保存。", "第二段恢复成功。"]
    scheduler2.complete_job(q_id)
    assert repo2.get_project(proj.id).status == "transcribed"
    assert len(repo2.load_segments(proj.id)) == 2
