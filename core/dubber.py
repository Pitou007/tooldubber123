"""Audio track assembly and FFmpeg MP4 dubbing/export (Phase 4)."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import wave
from array import array
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from core.models import Segment
from core.tts import TARGET_CHANNELS, TARGET_SAMPLE_RATE
from utils.ffmpeg_helper import probe_video_metadata
from utils.srt_helper import segments_to_srt


@dataclass(slots=True)
class ExportResult:
    """Result returned after exporting a dubbed MP4 video."""

    output_path: str
    mixed_segments: int
    burned_subtitles: bool
    muted_original: bool


def _subprocess_creation_flags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


def _read_wav_as_stereo_pcm(
    wav_path: str, target_channels: int = TARGET_CHANNELS
) -> tuple[array, int]:
    """Read a 16-bit PCM WAV file into a signed 16-bit stereo sample array."""
    with wave.open(wav_path, "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise RuntimeError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit: {wav_path}")

    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()

    if channels == target_channels:
        return samples, framerate
    if channels == 1 and target_channels == 2:
        stereo = array("h")
        for sample in samples:
            stereo.append(sample)
            stereo.append(sample)
        return stereo, framerate
    raise RuntimeError(f"Unsupported WAV channel count ({channels}) in {wav_path}")


def assemble_dub_audio_track(
    segments: list[Segment],
    total_duration_seconds: float,
    output_wav_path: str,
    sample_rate: int = TARGET_SAMPLE_RATE,
    channels: int = TARGET_CHANNELS,
) -> tuple[str, int]:
    """Mix all fitted segment WAV clips onto a silent timeline at exact start timestamps."""
    max_clip_end = total_duration_seconds
    valid_clips: list[tuple[int, array]] = []

    for seg in segments:
        if not seg.audio_path:
            continue
        clip_path = Path(seg.audio_path)
        if not clip_path.is_file() or clip_path.stat().st_size == 0:
            continue
        samples, clip_rate = _read_wav_as_stereo_pcm(str(clip_path), target_channels=channels)
        if clip_rate != sample_rate:
            raise RuntimeError(
                f"Sample rate mismatch for '{clip_path.name}': "
                f"expected {sample_rate}Hz, got {clip_rate}Hz."
            )
        start_frame = max(0, int(round(seg.start_seconds * sample_rate)))
        clip_frames = len(samples) // channels
        clip_end_sec = (start_frame + clip_frames) / float(sample_rate)
        if clip_end_sec > max_clip_end:
            max_clip_end = clip_end_sec
        valid_clips.append((start_frame, samples))

    if not valid_clips:
        raise RuntimeError(
            "No generated Khmer audio clips found. Run 'Generate Khmer Voice' before exporting."
        )

    total_frames = max(1, int(round(max(0.5, max_clip_end) * sample_rate)))
    timeline = array("h", [0]) * (total_frames * channels)

    for start_frame, clip_samples in valid_clips:
        base = start_frame * channels
        for idx, sample in enumerate(clip_samples):
            pos = base + idx
            if pos >= len(timeline):
                break
            mixed = timeline[pos] + sample
            if mixed > 32767:
                mixed = 32767
            elif mixed < -32768:
                mixed = -32768
            timeline[pos] = mixed

    out_path = Path(output_wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_bytes = array("h", timeline)
    if sys.byteorder != "little":
        out_bytes.byteswap()

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(out_bytes.tobytes())

    return str(out_path), len(valid_clips)


def export_dubbed_mp4(
    video_path: str,
    segments: list[Segment],
    output_mp4_path: str,
    original_volume: int = 15,
    dub_volume: int = 100,
    mute_original: bool = False,
    burn_subtitles: bool = False,
    on_progress: Callable[[int, str], None] | None = None,
    on_log: Callable[[str, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> ExportResult:
    """Mix original & dubbed Khmer audio, optionally burn subtitles, and export MP4 via FFmpeg."""
    src_video = Path(video_path)
    if not src_video.is_file():
        raise FileNotFoundError(f"Source video not found: {video_path}")

    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise RuntimeError(
            "FFmpeg is missing or not found on PATH. Install FFmpeg to export dubbed MP4."
        )

    if on_progress is not None:
        on_progress(10, "Inspecting video streams...")

    video_info = probe_video_metadata(str(src_video))
    has_orig_audio = video_info.audio_codec != "none"

    with tempfile.TemporaryDirectory(prefix="vts_export_") as temp_dir:
        temp_path = Path(temp_dir)
        dub_wav_path = temp_path / "dub_track.wav"

        if is_cancelled is not None and is_cancelled():
            raise RuntimeError("Export cancelled.")

        if on_progress is not None:
            on_progress(25, "Assembling dubbed Khmer audio timeline...")
        if on_log is not None:
            on_log("INFO", "Mixing segment voice clips at exact timestamps...")

        _, mixed_count = assemble_dub_audio_track(
            segments=segments,
            total_duration_seconds=max(0.5, video_info.duration_seconds),
            output_wav_path=str(dub_wav_path),
        )

        if is_cancelled is not None and is_cancelled():
            raise RuntimeError("Export cancelled.")

        srt_filename = ""
        use_subtitles = False
        if burn_subtitles:
            srt_content = segments_to_srt(segments, prefer_khmer=True)
            if srt_content.strip():
                srt_filename = "khmer_subs.srt"
                (temp_path / srt_filename).write_text(srt_content, encoding="utf-8")
                use_subtitles = True
            elif on_log is not None:
                on_log("WARN", "Burn subtitles was checked, but no subtitle text was available.")

        orig_gain = 0.0 if (mute_original or not has_orig_audio) else max(0.0, original_volume / 100.0)
        dub_gain = max(0.0, dub_volume / 100.0)

        if orig_gain <= 0.0:
            audio_filter = f"[1:a]volume={dub_gain:.3f}[aout]"
        else:
            audio_filter = (
                f"[0:a]volume={orig_gain:.3f}[orig];"
                f"[1:a]volume={dub_gain:.3f}[dub];"
                "[orig][dub]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]"
            )

        out_mp4 = Path(output_mp4_path)
        out_mp4.parent.mkdir(parents=True, exist_ok=True)

        if use_subtitles:
            filter_complex = f"[0:v:0]subtitles='{srt_filename}'[vout];{audio_filter}"
            video_map = "[vout]"
        else:
            filter_complex = audio_filter
            video_map = "0:v:0"

        cmd = [
            ffmpeg_path,
            "-y",
            "-i",
            str(src_video.resolve()),
            "-i",
            str(dub_wav_path.resolve()),
            "-filter_complex",
            filter_complex,
            "-map",
            video_map,
            "-map",
            "[aout]",
        ]

        if use_subtitles:
            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
                ]
            )
        else:
            cmd.extend(["-c:v", "copy"])

        cmd.extend(
            [
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                str(TARGET_SAMPLE_RATE),
                "-ac",
                str(TARGET_CHANNELS),
                "-shortest",
                "-movflags",
                "+faststart",
                str(out_mp4.resolve()),
            ]
        )

        if on_progress is not None:
            on_progress(
                55,
                "Rendering MP4 with burned subtitles..." if use_subtitles else "Muxing dubbed MP4...",
            )
        if on_log is not None:
            mix_desc = (
                "original muted"
                if orig_gain <= 0.0
                else f"original {original_volume}% + Khmer {dub_volume}%"
            )
            sub_desc = " + burned Khmer subtitles" if use_subtitles else ""
            on_log(
                "INFO",
                f"Exporting MP4 ({mixed_count} voice clip(s), {mix_desc}{sub_desc})...",
            )

        result = subprocess.run(
            cmd,
            cwd=str(temp_path),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1800,
            check=False,
            creationflags=_subprocess_creation_flags(),
        )

        if result.returncode != 0:
            lines = (result.stderr or "").strip().splitlines()
            detail = "\n".join(lines[-4:]) if lines else f"exit code {result.returncode}"
            raise RuntimeError(f"FFmpeg MP4 export failed: {detail}")

        if not out_mp4.is_file() or out_mp4.stat().st_size == 0:
            raise RuntimeError("FFmpeg did not produce a valid output MP4 file.")

    if on_progress is not None:
        on_progress(100, "Export complete")

    return ExportResult(
        output_path=str(out_mp4),
        mixed_segments=mixed_count,
        burned_subtitles=use_subtitles,
        muted_original=(orig_gain <= 0.0),
    )
