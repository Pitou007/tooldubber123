"""Tests for Final MP4 Renderer: NVENC detection/fallback, validation, FPS, subs & history."""

from __future__ import annotations

import math
import shutil
import subprocess
import wave
from array import array
from pathlib import Path

import pytest

from core.models import Segment, SegmentStatus
from database.repository import ProjectRepository
from services.rendering import (
    NVENCConfig,
    RenderJobConfig,
    build_video_encoder_args,
    detect_nvenc_support,
    is_nvenc_runtime_error,
    render_final_mp4,
    validate_rendered_mp4,
)
from services.video_editor import VideoEditOptions


def _write_tone_wav(
    path: Path, duration_sec: float, sample_rate: int = 44100, channels: int = 1, freq: float = 440.0
) -> None:
    frames = max(1, int(round(duration_sec * sample_rate)))
    pcm = array("h")
    for i in range(frames):
        val = int(10000 * math.sin(2.0 * math.pi * freq * i / sample_rate))
        for _ in range(channels):
            pcm.append(val)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def test_nvenc_detection_config_and_libx264_fallback() -> None:
    cfg = NVENCConfig()
    assert cfg.encoder == "h264_nvenc"
    assert cfg.preset == "p4"
    assert cfg.tune == "hq"
    assert cfg.rc == "vbr"
    assert cfg.cq == 23
    assert cfg.audio_codec == "aac"
    assert cfg.audio_bitrate == "192k"
    assert cfg.audio_sample_rate == 44100
    assert cfg.rendering_workers == 1

    args_nvenc, enc1 = build_video_encoder_args("auto", nvenc_available=True)
    assert enc1 == "h264_nvenc"
    assert "-preset" in args_nvenc and "p4" in args_nvenc
    assert "-tune" in args_nvenc and "hq" in args_nvenc
    assert "-cq" in args_nvenc and "23" in args_nvenc

    args_fb, enc2 = build_video_encoder_args("auto", nvenc_available=False)
    assert enc2 == "libx264"
    assert "libx264" in args_fb

    assert is_nvenc_runtime_error("Cannot load nvcuda.dll")
    assert is_nvenc_runtime_error("OpenEncodeSessionEx failed: unsupported device")


def test_render_final_mp4_validation_soft_subs_fps_and_history(tmp_path: Path) -> None:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        pytest.skip("FFmpeg not available on PATH.")

    src_mp4 = tmp_path / "src_video.mp4"
    subprocess.run(
        [
            ffmpeg_path,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=navy:s=640x360:d=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:sample_rate=44100:duration=2",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )
    orig_bytes = src_mp4.read_bytes()

    dub_wav = tmp_path / "dub.wav"
    _write_tone_wav(dub_wav, 0.9, sample_rate=44100, channels=1)

    segs = [
        Segment(
            index=1,
            start_seconds=0.2,
            end_seconds=1.6,
            original_text="你好",
            khmer_text="សួស្តី!",
            status=SegmentStatus.OK,
            audio_path=str(dub_wav),
        )
    ]

    repo = ProjectRepository(db_path=tmp_path / "render.db", workspaces_root=tmp_path / "ws")
    proj = repo.create_project("Render Test", source_type="video", source_path=str(src_mp4))
    out_dir = tmp_path / "exports"

    # Real render with BOTH burned-in + soft mov_text Khmer subtitles, 854x480, 24fps
    job = RenderJobConfig(
        video_path=str(src_mp4),
        segments=segs,
        output_directory=str(out_dir),
        output_filename="ep01_final.mp4",
        narration_mode="project_tts",
        subtitle_mode="both",
        encoder="libx264",
        output_fps=24.0,
        edit_options=VideoEditOptions(
            resolution_preset="854x480 (480p SD)",
            quality_mode="final",
            burn_subtitles=True,
        ),
    )
    res = render_final_mp4(job, repo=repo, project_id=proj.id)
    assert res.validation.valid is True
    assert res.soft_subtitles_muxed is True
    assert res.burned_subtitles is True
    assert res.resolution == "854x480"
    assert res.fps == pytest.approx(24.0, abs=0.5)
    assert res.validation.audio_codec == "aac"
    assert res.validation.audio_sample_rate == 44100
    assert res.validation.subtitle_streams_count == 1
    assert Path(res.output_path).is_file()
    assert src_mp4.read_bytes() == orig_bytes  # Original video untouched

    # History recorded in SQLite
    hist = repo.list_export_history(project_id=proj.id)
    assert len(hist) == 1
    assert hist[0]["status"] == "completed"
    assert hist[0]["subtitle_mode"] == "both"

    # Validation fails cleanly if a caller asks for soft_mux on a stream without subtitles
    no_sub_mp4 = tmp_path / "nosub.mp4"
    res2 = render_final_mp4(
        RenderJobConfig(
            video_path=str(src_mp4),
            segments=segs,
            output_directory=str(out_dir),
            output_filename=no_sub_mp4.name,
            subtitle_mode="none",
            encoder="libx264",
        )
    )
    bad_check = validate_rendered_mp4(
        res2.output_path,
        expected_duration_seconds=2.0,
        expected_subtitle_mode="soft_mux",
    )
    assert bad_check.valid is False
    assert any("subtitle stream" in err for err in bad_check.errors)

    # Probe helper executes cleanly without crashing on this host
    nvenc_ok, nvenc_msg = detect_nvenc_support(ffmpeg_path)
    assert isinstance(nvenc_ok, bool)
    assert len(nvenc_msg) > 0


def test_render_final_mp4_nvenc_runtime_error_falls_back_to_libx264(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        pytest.skip("FFmpeg not available on PATH.")

    src_mp4 = tmp_path / "src.mp4"
    subprocess.run(
        [
            ffmpeg_path,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x240:d=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:sample_rate=44100:duration=1",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )

    monkeypatch.setattr(
        "services.rendering.renderer.detect_nvenc_support",
        lambda *_a, **_kw: (True, "Simulated NVENC available"),
    )
    from infrastructure.ffmpeg_runner import run_ffmpeg_with_progress as real_runner

    calls: list[list[str]] = []

    def flaky_nvenc_runner(**kwargs):
        calls.append(kwargs["args"])
        if "h264_nvenc" in kwargs["args"]:
            raise RuntimeError("FFmpeg failed: OpenEncodeSessionEx failed: unsupported device (nvenc)")
        return real_runner(**kwargs)

    monkeypatch.setattr("services.rendering.renderer.run_ffmpeg_with_progress", flaky_nvenc_runner)

    logs: list[tuple[str, str]] = []
    res = render_final_mp4(
        RenderJobConfig(
            video_path=str(src_mp4),
            segments=[],
            output_directory=str(tmp_path / "out"),
            narration_mode="none",
            subtitle_mode="none",
            encoder="auto",
        ),
        on_log=lambda l, m: logs.append((l, m)),
    )
    assert len(calls) == 2
    assert "h264_nvenc" in calls[0]
    assert "libx264" in calls[1]
    assert res.encoder_used == "libx264"
    assert any("falling back once to libx264" in m for _, m in logs)
