"""Tests for non-destructive video/audio editor options, FFmpeg filtergraph & exports."""

from __future__ import annotations

import math
import shutil
import subprocess
import wave
from array import array
from pathlib import Path

import pytest

from core.models import Segment, SegmentStatus
from services.video_editor import (
    VideoEditOptions,
    _requires_video_reencode,
    build_ass_force_style,
    hex_to_ass_color,
    render_edited_mp4,
    resolve_target_resolution,
)
from utils.ffmpeg_helper import probe_video_metadata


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


def test_edit_options_serialization_ass_style_and_no_unnecessary_reencode() -> None:
    opts = VideoEditOptions(
        playback_speed=1.25,
        trim_start_seconds=2.0,
        trim_end_seconds=12.0,
        crop_x=10,
        crop_y=20,
        crop_width=640,
        crop_height=360,
        resolution_preset="1920x1080 (1080p HD)",
        quality_mode="final",
        burn_subtitles=True,
        subtitle_placement="Top",
        subtitle_font_size=30,
        subtitle_color="#FFEE00",
        subtitle_bg_color="#112233",
        subtitle_bg_opacity=80,
        subtitle_margin_v=40,
        original_volume=10,
        dub_volume=110,
        mute_original=False,
        mute_dub=False,
        dub_sync_offset_seconds=-0.5,
        audio_fade_in_seconds=1.0,
        audio_fade_out_seconds=1.5,
        bgm_path="bgm.wav",
        bgm_volume=25,
        bgm_loop=True,
        normalize_audio=True,
    )
    restored = VideoEditOptions.from_dict(opts.to_dict())
    assert restored == opts

    # Clearly distinguishes final resolution vs preview cap (<=720p)
    assert resolve_target_resolution(opts) == (1920, 1080)
    opts.quality_mode = "preview"
    assert resolve_target_resolution(opts) == (1280, 720)

    # ASS subtitle style converts colors (#AABBGGRR), placement alignment, font & opacity
    assert hex_to_ass_color("#FF0000", alpha_percent=0) == "&H000000FF"
    style = build_ass_force_style(opts)
    assert "Alignment=8" in style
    assert "FontSize=30" in style
    assert "PrimaryColour=&H0000EEFF" in style
    assert "BorderStyle=4" in style
    assert "MarginV=40" in style

    # Audio-only edits must NOT force unnecessary video re-encoding!
    audio_only = VideoEditOptions(
        original_volume=10,
        dub_volume=120,
        audio_fade_in_seconds=1.0,
        audio_fade_out_seconds=1.0,
        bgm_path="bgm.wav",
        dub_sync_offset_seconds=0.3,
        quality_mode="final",
    )
    assert not _requires_video_reencode(
        audio_only,
        use_subtitles=False,
        target_res=resolve_target_resolution(audio_only),
    )


def test_ffmpeg_render_crop_resize_fade_bgm_sync_and_preview_vs_final(
    tmp_path: Path,
) -> None:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        pytest.skip("FFmpeg not available on PATH.")

    src_mp4 = tmp_path / "source_1080.mp4"
    subprocess.run(
        [
            ffmpeg_path,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=darkblue:s=640x360:d=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:sample_rate=44100:duration=3",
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

    dub_wav = tmp_path / "khmer_dub.wav"
    bgm_wav = tmp_path / "bgm.wav"
    _write_tone_wav(dub_wav, duration_sec=0.8, sample_rate=44100, channels=1, freq=520.0)
    _write_tone_wav(bgm_wav, duration_sec=1.0, sample_rate=44100, channels=1, freq=330.0)

    segs = [
        Segment(
            index=1,
            start_seconds=0.4,
            end_seconds=2.0,
            original_text="你好",
            khmer_text="សួស្តី",
            status=SegmentStatus.OK,
            audio_path=str(dub_wav),
        )
    ]

    # 1) Audio-only mix (stream-copy video) with sync offset + BGM + fades
    logs_copy: list[tuple[str, str]] = []
    out_copy = tmp_path / "audio_only_copy.mp4"
    res_copy = render_edited_mp4(
        str(src_mp4),
        segs,
        str(out_copy),
        VideoEditOptions(
            dub_sync_offset_seconds=0.2,
            audio_fade_in_seconds=0.3,
            audio_fade_out_seconds=0.4,
            bgm_path=str(bgm_wav),
            bgm_volume=25,
            bgm_loop=True,
        ),
        on_log=lambda l, m: logs_copy.append((l, m)),
    )
    assert Path(res_copy.output_path).is_file()
    assert any("v_encode=stream-copy" in msg for _, msg in logs_copy)

    # 2) Full final render with crop, resize (854x480), speed, & styled burned Khmer subtitles
    out_final = tmp_path / "final_edited.mp4"
    res_final = render_edited_mp4(
        str(src_mp4),
        segs,
        str(out_final),
        VideoEditOptions(
            crop_x=40,
            crop_y=20,
            crop_width=480,
            crop_height=320,
            resolution_preset="854x480 (480p SD)",
            quality_mode="final",
            playback_speed=1.1,
            burn_subtitles=True,
            subtitle_placement="Top",
            subtitle_font_size=28,
            subtitle_color="#FFEE00",
            subtitle_bg_color="#000000",
            subtitle_bg_opacity=70,
            bgm_path=str(bgm_wav),
            bgm_volume=20,
        ),
    )
    meta_final = probe_video_metadata(res_final.output_path)
    assert meta_final.width == 854
    assert meta_final.height == 480
    assert res_final.burned_subtitles is True

    # Source video must remain untouched (non-destructive)
    assert src_mp4.read_bytes() == orig_bytes
