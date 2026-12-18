"""Combine Khmer story narration & subtitles with an authorized video or image source."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

from core.dubber import assemble_dub_audio_track
from core.models import Segment
from infrastructure.ffmpeg_runner import require_ffmpeg, run_ffmpeg_with_progress
from services.rendering import (
    FinalRenderResult,
    RenderJobConfig,
    render_final_mp4,
    validate_rendered_mp4,
)
from services.rendering.encoder import build_video_encoder_args, detect_nvenc_support
from services.video_editor import VideoEditOptions, build_ass_force_style
from utils.srt_helper import segments_to_srt

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def combine_story_with_visual(
    visual_path: str,
    segments: list[Segment],
    output_mp4_path: str,
    *,
    subtitle_mode: str = "burn_in",
    resolution: tuple[int, int] = (1280, 720),
    fps: float = 24.0,
    on_progress: Callable[[int, str], None] | None = None,
    on_log: Callable[[str, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> FinalRenderResult:
    """Render Khmer story narration & subtitles onto an authorized image or video file."""
    src = Path(visual_path)
    if not src.is_file():
        raise FileNotFoundError(f"Visual source file not found: {visual_path}")

    if src.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        out = Path(output_mp4_path)
        return render_final_mp4(
            RenderJobConfig(
                video_path=str(src),
                segments=segments,
                output_directory=str(out.parent),
                output_filename=out.name,
                narration_mode="project_tts",
                subtitle_mode=subtitle_mode,
                edit_options=VideoEditOptions(burn_subtitles=(subtitle_mode in ("burn_in", "both"))),
            ),
            on_progress=on_progress,
            on_log=on_log,
            is_cancelled=is_cancelled,
        )

    require_ffmpeg()
    has_clips = any(s.audio_path and Path(s.audio_path).is_file() for s in segments)
    if not has_clips:
        raise RuntimeError("Generate Khmer Voice clips before combining story with an image.")

    w = max(2, int(resolution[0]) & ~1)
    h = max(2, int(resolution[1]) & ~1)
    max_end = max((s.end_seconds for s in segments), default=5.0)
    out_mp4 = Path(output_mp4_path)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="hakz_story_img_") as temp_dir:
        temp_path = Path(temp_dir)
        dub_wav = temp_path / "story_narration.wav"
        _, mixed_count = assemble_dub_audio_track(
            segments=segments,
            total_duration_seconds=max(1.0, max_end),
            output_wav_path=str(dub_wav),
        )

        # Probe actual assembled WAV duration so image duration matches speech exactly
        import wave

        with wave.open(str(dub_wav), "rb") as wf:
            total_dur = max(0.5, wf.getnframes() / float(wf.getframerate() or 44100))

        srt_name = ""
        use_burn = False
        use_soft = False
        if subtitle_mode != "none":
            srt_content = segments_to_srt(segments, prefer_khmer=True)
            if srt_content.strip():
                srt_name = "story_khmer.srt"
                (temp_path / srt_name).write_text(srt_content, encoding="utf-8")
                use_burn = subtitle_mode in ("burn_in", "both")
                use_soft = subtitle_mode in ("soft_mux", "both")

        vf = [
            f"scale={w}:{h}:force_original_aspect_ratio=decrease",
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p",
        ]
        if use_burn and srt_name:
            vf.append(f"subtitles='{srt_name}':force_style='{build_ass_force_style(VideoEditOptions())}'")

        nvenc_ok, _ = detect_nvenc_support()
        v_args, enc_used = build_video_encoder_args("auto", nvenc_available=nvenc_ok)

        args = [
            "-y",
            "-loop",
            "1",
            "-framerate",
            f"{fps:g}",
            "-i",
            str(src.resolve()),
            "-i",
            str(dub_wav.resolve()),
        ]
        if use_soft and srt_name:
            args.extend(["-i", srt_name])

        args.extend(["-vf", ",".join(vf), "-map", "0:v:0", "-map", "1:a:0"])
        if use_soft and srt_name:
            args.extend(["-map", "2:0", "-c:s", "mov_text", "-metadata:s:s:0", "language=khm"])

        args.extend(v_args)
        args.extend(
            [
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-t",
                f"{total_dur:.3f}",
                "-movflags",
                "+faststart",
                str(out_mp4.resolve()),
            ]
        )

        if on_log is not None:
            on_log("INFO", f"Rendering narrated story image MP4 ({w}x{h}, {total_dur:.2f}s)...")

        run_ffmpeg_with_progress(
            args=args,
            total_duration_seconds=total_dur,
            cwd=temp_path,
            on_progress=(
                lambda pct: on_progress(pct, f"Rendering story MP4 ({pct}%)...")
                if on_progress is not None
                else None
            ),
            is_cancelled=is_cancelled,
        )

        val = validate_rendered_mp4(
            out_mp4,
            expected_duration_seconds=total_dur,
            expect_audio=True,
            expected_subtitle_mode=subtitle_mode if (use_burn or use_soft) else "none",
            expected_burned_subtitles=use_burn,
            expected_resolution=(w, h),
        )
        if not val.valid:
            raise RuntimeError(f"Story MP4 validation failed: {val.summary}")

    return FinalRenderResult(
        output_path=str(out_mp4),
        encoder_used=enc_used,
        resolution=f"{val.width}x{val.height}",
        fps=val.fps,
        duration_seconds=val.video_duration_seconds,
        file_size_bytes=val.file_size_bytes,
        subtitle_mode=subtitle_mode,
        soft_subtitles_muxed=val.has_subtitle_stream,
        burned_subtitles=use_burn,
        mixed_segments=mixed_count,
        muted_original=True,
        validation=val,
    )
