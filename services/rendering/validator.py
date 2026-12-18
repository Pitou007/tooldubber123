"""Post-export MP4 validation verifying container streams, duration, audio & subtitles."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from infrastructure.ffmpeg_runner import subprocess_creation_flags


@dataclass(slots=True)
class RenderValidationReport:
    """Verified FFprobe inspection report of a rendered MP4 output."""

    valid: bool
    file_path: str
    file_size_bytes: int
    video_duration_seconds: float
    audio_duration_seconds: float
    width: int
    height: int
    fps: float
    video_codec: str
    audio_codec: str
    audio_sample_rate: int
    has_subtitle_stream: bool
    subtitle_streams_count: int
    errors: list[str] = field(default_factory=list)

    @property
    def summary(self) -> str:
        if not self.valid:
            return "INVALID: " + "; ".join(self.errors)
        sub_note = f", {self.subtitle_streams_count} sub stream(s)" if self.has_subtitle_stream else ""
        return (
            f"Valid MP4 ({self.width}x{self.height} {self.fps:g}fps {self.video_codec}, "
            f"V={self.video_duration_seconds:.2f}s / A={self.audio_duration_seconds:.2f}s "
            f"{self.audio_codec} {self.audio_sample_rate}Hz{sub_note})"
        )


def _parse_fps_str(raw: str) -> float:
    text = (raw or "").strip()
    if "/" in text:
        num, den = text.split("/", 1)
        try:
            d = float(den)
            return round(float(num) / d, 2) if d > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return round(float(text), 2)
    except ValueError:
        return 0.0


def validate_rendered_mp4(
    output_mp4_path: str | Path,
    *,
    expected_duration_seconds: float,
    expect_audio: bool = True,
    expected_subtitle_mode: str = "none",
    expected_burned_subtitles: bool = False,
    expected_resolution: tuple[int, int] | None = None,
) -> RenderValidationReport:
    """Strictly validate rendered MP4 via ffprobe before ever reporting success."""
    path = Path(output_mp4_path)
    errors: list[str] = []

    if not path.is_file() or path.stat().st_size == 0:
        return RenderValidationReport(
            valid=False,
            file_path=str(path),
            file_size_bytes=0,
            video_duration_seconds=0.0,
            audio_duration_seconds=0.0,
            width=0,
            height=0,
            fps=0.0,
            video_codec="none",
            audio_codec="none",
            audio_sample_rate=0,
            has_subtitle_stream=False,
            subtitle_streams_count=0,
            errors=[f"Rendered MP4 is missing or empty: {path}"],
        )

    size_bytes = path.stat().st_size
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return RenderValidationReport(
            valid=False,
            file_path=str(path),
            file_size_bytes=size_bytes,
            video_duration_seconds=0.0,
            audio_duration_seconds=0.0,
            width=0,
            height=0,
            fps=0.0,
            video_codec="unknown",
            audio_codec="unknown",
            audio_sample_rate=0,
            has_subtitle_stream=False,
            subtitle_streams_count=0,
            errors=["ffprobe is missing; cannot validate rendered MP4."],
        )

    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
        creationflags=subprocess_creation_flags(),
    )
    if proc.returncode != 0 or not proc.stdout:
        return RenderValidationReport(
            valid=False,
            file_path=str(path),
            file_size_bytes=size_bytes,
            video_duration_seconds=0.0,
            audio_duration_seconds=0.0,
            width=0,
            height=0,
            fps=0.0,
            video_codec="none",
            audio_codec="none",
            audio_sample_rate=0,
            has_subtitle_stream=False,
            subtitle_streams_count=0,
            errors=[f"ffprobe could not parse exported MP4: {path.name}"],
        )

    payload = json.loads(proc.stdout)
    fmt = payload.get("format") or {}
    fmt_dur = float(fmt.get("duration") or 0.0)
    streams = payload.get("streams") or []

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    sub_streams = [s for s in streams if s.get("codec_type") == "subtitle"]

    v_codec = str((v_stream or {}).get("codec_name") or "none")
    width = int((v_stream or {}).get("width") or 0)
    height = int((v_stream or {}).get("height") or 0)
    fps = _parse_fps_str(str((v_stream or {}).get("avg_frame_rate") or (v_stream or {}).get("r_frame_rate") or "0"))
    v_dur = float((v_stream or {}).get("duration") or fmt_dur or 0.0)

    a_codec = str((a_stream or {}).get("codec_name") or "none")
    a_rate = int((a_stream or {}).get("sample_rate") or 0)
    a_dur = float((a_stream or {}).get("duration") or (fmt_dur if a_stream else 0.0) or 0.0)

    if v_stream is None or width <= 0 or height <= 0:
        errors.append("Output MP4 contains no valid video stream.")
    if v_dur <= 0.1:
        errors.append(f"Video duration invalid ({v_dur:.2f}s).")

    tol = max(2.0, float(expected_duration_seconds) * 0.12)
    if expected_duration_seconds > 0.2 and abs(v_dur - expected_duration_seconds) > tol:
        errors.append(
            f"Video duration ({v_dur:.2f}s) deviates from expected ({expected_duration_seconds:.2f}s)."
        )

    if expect_audio:
        if a_stream is None or a_codec == "none":
            errors.append("Expected audio track is missing from exported MP4.")
        elif a_dur <= 0.1:
            errors.append(f"Audio stream duration invalid ({a_dur:.2f}s).")
        elif abs(v_dur - a_dur) > tol:
            errors.append(
                f"Audio duration ({a_dur:.2f}s) does not match video duration ({v_dur:.2f}s)."
            )

    if expected_resolution is not None and (width != expected_resolution[0] or height != expected_resolution[1]):
        errors.append(
            f"Output resolution {width}x{height} does not match expected {expected_resolution[0]}x{expected_resolution[1]}."
        )

    if expected_subtitle_mode in ("soft_mux", "both") and len(sub_streams) == 0:
        errors.append("Expected embedded MP4 subtitle stream (mov_text) is missing.")
    if expected_subtitle_mode in ("burn_in", "both") and not expected_burned_subtitles:
        errors.append("Burned-in subtitles were requested, but no subtitle cues were rendered.")

    return RenderValidationReport(
        valid=(len(errors) == 0),
        file_path=str(path),
        file_size_bytes=size_bytes,
        video_duration_seconds=round(v_dur, 3),
        audio_duration_seconds=round(a_dur, 3),
        width=width,
        height=height,
        fps=fps,
        video_codec=v_codec,
        audio_codec=a_codec,
        audio_sample_rate=a_rate,
        has_subtitle_stream=len(sub_streams) > 0,
        subtitle_streams_count=len(sub_streams),
        errors=errors,
    )
