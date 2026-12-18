"""FFmpeg and FFprobe validation, metadata inspection, thumbnails, and audio extraction."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from core.models import VideoInfo
from infrastructure.ffmpeg_runner import (
    discover_ffmpeg_binaries,
    require_ffmpeg,
    require_ffprobe,
    run_ffmpeg_with_progress,
)
from utils.time_utils import parse_frame_rate

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}


def validate_video_file(file_path: str) -> Path:
    """Validate that a local video path exists, is non-empty, and has a supported extension."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {file_path}")
    if path.stat().st_size <= 0:
        raise ValueError(f"Video file is empty (0 bytes): {path.name}")
    if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        supported = ", ".join(sorted(e.lstrip(".").upper() for e in SUPPORTED_VIDEO_EXTENSIONS))
        raise ValueError(
            f"Unsupported video format '{path.suffix or 'unknown'}'. Supported formats: {supported}."
        )
    return path


def _subprocess_creation_flags() -> int:
    """Prevent console window popups when invoking CLI tools on Windows."""
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


def check_ffmpeg_tools() -> tuple[bool, str, str]:
    """Check whether `ffmpeg` and `ffprobe` are reachable across env, app folder, PATH, and standard dirs.

    Returns:
        A tuple of `(is_available, ffmpeg_version_line, ffprobe_path)`.
    """
    ffmpeg_path, ffprobe_path, _source = discover_ffmpeg_binaries()
    if not ffmpeg_path:
        return (
            False,
            "FFmpeg not found (checked HAKZ_FFMPEG_PATH, app ffmpeg/bin, PATH, and standard Windows dirs)",
            ffprobe_path or "",
        )

    try:
        result = subprocess.run(
            [ffmpeg_path, "-version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            creationflags=_subprocess_creation_flags(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"Failed to execute ffmpeg: {exc}", ffprobe_path or ""

    first_line = ""
    if result.stdout:
        first_line = result.stdout.splitlines()[0].strip()
    if result.returncode != 0:
        return False, first_line or "ffmpeg returned a non-zero exit code", ffprobe_path or ""
    return True, first_line or ffmpeg_path, ffprobe_path or ""


def probe_video_metadata(file_path: str) -> VideoInfo:
    """Validate and extract metadata for a video file using ffprobe."""
    path = validate_video_file(file_path)

    file_size = os.path.getsize(path)
    info = VideoInfo(
        file_path=str(path),
        file_name=path.name,
        file_size_bytes=file_size,
    )

    ffprobe_path = require_ffprobe()
    if not ffprobe_path:
        return info

    cmd = [
        ffprobe_path,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        check=False,
        creationflags=_subprocess_creation_flags(),
    )
    if result.returncode != 0 or not result.stdout:
        raise RuntimeError(f"ffprobe failed for '{path.name}' (exit {result.returncode}).")

    payload = json.loads(result.stdout)
    fmt = payload.get("format", {})
    raw_duration = fmt.get("duration")
    if raw_duration is not None:
        try:
            info.duration_seconds = max(0.0, float(raw_duration))
        except (TypeError, ValueError):
            info.duration_seconds = 0.0

    has_video_stream = False
    for stream in payload.get("streams", []):
        codec_type = stream.get("codec_type")
        if codec_type == "video" and not has_video_stream:
            has_video_stream = True
            info.width = int(stream.get("width") or 0)
            info.height = int(stream.get("height") or 0)
            info.video_codec = str(stream.get("codec_name") or "unknown")
            info.fps = parse_frame_rate(
                stream.get("avg_frame_rate") or stream.get("r_frame_rate")
            )
            if info.duration_seconds <= 0.0 and stream.get("duration"):
                try:
                    info.duration_seconds = max(0.0, float(stream["duration"]))
                except (TypeError, ValueError):
                    pass
        elif codec_type == "audio" and info.audio_codec == "none":
            info.audio_codec = str(stream.get("codec_name") or "unknown")
            try:
                info.audio_channels = int(stream.get("channels") or 0)
            except (TypeError, ValueError):
                info.audio_channels = 0
            try:
                info.audio_sample_rate = int(stream.get("sample_rate") or 0)
            except (TypeError, ValueError):
                info.audio_sample_rate = 0
            try:
                info.audio_bitrate = int(stream.get("bit_rate") or 0)
            except (TypeError, ValueError):
                info.audio_bitrate = 0

    if not has_video_stream:
        raise ValueError(f"'{path.name}' contains no valid video stream.")

    return info


def generate_video_thumbnail(
    video_path: str,
    output_image_path: str,
    timestamp_seconds: float | None = None,
    width: int = 320,
) -> str:
    """Generate a JPEG thumbnail from a video without loading the full video into RAM."""
    src_path = validate_video_file(video_path)
    ffmpeg_path = require_ffmpeg()

    out_path = Path(output_image_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seek_sec = max(0.0, float(timestamp_seconds if timestamp_seconds is not None else 1.0))

    for attempt_seek in (seek_sec, 0.0):
        cmd = [
            ffmpeg_path,
            "-y",
            "-ss",
            f"{attempt_seek:.3f}",
            "-i",
            str(src_path),
            "-frames:v",
            "1",
            "-vf",
            f"scale={width}:-1",
            "-q:v",
            "3",
            str(out_path),
        ]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
            creationflags=_subprocess_creation_flags(),
        )
        if result.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0:
            return str(out_path)
        if attempt_seek == 0.0:
            tail = (result.stderr or "").strip().splitlines()
            detail = tail[-1] if tail else f"exit code {result.returncode}"
            raise RuntimeError(f"Thumbnail generation failed: {detail}")

    raise RuntimeError(f"Thumbnail generation failed for '{src_path.name}'.")


def extract_audio_to_wav(
    video_path: str,
    output_wav_path: str,
    total_duration_seconds: float = 0.0,
    on_progress: Callable[[int], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> str:
    """Extract a 16kHz mono PCM WAV audio track via streaming FFmpeg (supports 60+ min & cancel).

    Never modifies the source file and cleans up partial WAV output if cancelled or failed.
    """
    src_path = validate_video_file(video_path)
    require_ffmpeg()

    duration = float(total_duration_seconds or 0.0)
    if shutil.which("ffprobe"):
        info = probe_video_metadata(str(src_path))
        if info.audio_codec == "none":
            raise RuntimeError(
                f"No audio track found in '{src_path.name}'. "
                "Audio extraction requires a video with an audio stream."
            )
        if duration <= 0.0:
            duration = info.duration_seconds

    out_path = Path(output_wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    args = [
        "-y",
        "-i",
        str(src_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(out_path),
    ]
    try:
        run_ffmpeg_with_progress(
            args=args,
            total_duration_seconds=max(1.0, duration),
            on_progress=on_progress,
            is_cancelled=is_cancelled,
        )
    except Exception as exc:
        if out_path.exists():
            try:
                out_path.unlink()
            except OSError:
                pass
        lowered = str(exc).lower()
        if "does not contain any stream" in lowered or "matches no streams" in lowered:
            raise RuntimeError(
                f"No audio track found in '{src_path.name}'. "
                "Audio extraction requires a video with an audio stream."
            ) from exc
        raise

    if not out_path.is_file() or out_path.stat().st_size == 0:
        raise RuntimeError(
            f"FFmpeg did not produce a valid audio file for '{src_path.name}'."
        )
    return str(out_path)
