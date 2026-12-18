"""Final MP4 renderer combining video, Khmer narration, subtitles, NVENC fallback & validation."""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from core.dubber import assemble_dub_audio_track
from core.models import Segment
from database.repository import ProjectRepository
from infrastructure.ffmpeg_runner import require_ffmpeg, run_ffmpeg_with_progress
from services.rendering.encoder import (
    NVENCConfig,
    build_video_encoder_args,
    detect_nvenc_support,
    is_nvenc_runtime_error,
)
from services.rendering.validator import RenderValidationReport, validate_rendered_mp4
from services.subtitles import import_subtitles_file
from services.video_editor import (
    VideoEditOptions,
    _requires_video_reencode,
    _scale_segments_for_edit,
    build_ass_force_style,
    build_atempo_chain,
    resolve_target_resolution,
)
from utils.ffmpeg_helper import probe_video_metadata
from utils.srt_helper import segments_to_srt

# Limit concurrent GPU/FFmpeg render jobs strictly to 1 worker cleanly.
_RENDER_WORKER_SEMAPHORE = threading.BoundedSemaphore(1)

SUBTITLE_EXPORT_MODES: tuple[str, ...] = ("none", "burn_in", "soft_mux", "both")
NARRATION_MODES: tuple[str, ...] = ("project_tts", "custom_wav", "none")


@dataclass(slots=True)
class RenderJobConfig:
    """Complete specification for rendering a final MP4 output."""

    video_path: str
    segments: list[Segment]
    output_directory: str
    output_filename: str = ""
    narration_mode: str = "project_tts"  # project_tts / custom_wav / none
    custom_narration_path: str = ""
    subtitle_mode: str = "none"  # none / burn_in / soft_mux / both
    custom_subtitle_path: str = ""
    encoder: str = "auto"  # auto / h264_nvenc / libx264 / copy
    output_fps: float = 0.0  # 0.0 = preserve source frame rate
    audio_codec: str = "aac"
    audio_bitrate: str = "192k"
    audio_sample_rate: int = 44100
    edit_options: VideoEditOptions = field(default_factory=VideoEditOptions)


@dataclass(slots=True)
class FinalRenderResult:
    """Validated final MP4 export summary (compatible with ExportResult UI fields)."""

    output_path: str
    encoder_used: str
    resolution: str
    fps: float
    duration_seconds: float
    file_size_bytes: int
    subtitle_mode: str
    soft_subtitles_muxed: bool
    burned_subtitles: bool
    mixed_segments: int
    muted_original: bool
    validation: RenderValidationReport


def _acquire_render_slot(is_cancelled: Callable[[], bool] | None = None) -> bool:
    while True:
        if is_cancelled is not None and is_cancelled():
            return False
        if _RENDER_WORKER_SEMAPHORE.acquire(timeout=0.1):
            return True


def render_final_mp4(
    config: RenderJobConfig,
    *,
    repo: ProjectRepository | None = None,
    project_id: int | None = None,
    nvenc_cfg: NVENCConfig | None = None,
    on_progress: Callable[[int, str], None] | None = None,
    on_log: Callable[[str, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> FinalRenderResult:
    """Render final MP4 using NVENC (with libx264 fallback) and strict ffprobe post-validation."""
    src_video = Path(config.video_path)
    if not src_video.is_file():
        raise FileNotFoundError(f"Original source video not found: {config.video_path}")

    require_ffmpeg()
    if not _acquire_render_slot(is_cancelled=is_cancelled):
        raise RuntimeError("Rendering cancelled while waiting for render worker slot.")

    encoder_used = "libx264"
    expected_dur = 0.0
    out_mp4: Path | None = None
    sub_mode = (config.subtitle_mode or "none").strip().lower()
    try:
        out_dir = Path(config.output_directory) if config.output_directory else src_video.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        min_required_bytes = max(50 * 1024 * 1024, int(src_video.stat().st_size * 0.5))
        free_bytes = shutil.disk_usage(out_dir).free
        if free_bytes < min_required_bytes:
            raise RuntimeError(
                f"Insufficient free disk space in '{out_dir}' "
                f"({free_bytes / (1024 * 1024):.1f} MB free, need at least {min_required_bytes / (1024 * 1024):.1f} MB)."
            )
        raw_name = (config.output_filename or f"{src_video.stem}_khmer_final.mp4").strip()
        if not raw_name.lower().endswith(".mp4"):
            raw_name += ".mp4"
        out_mp4 = out_dir / raw_name

        # Never overwrite original source video
        if out_mp4.resolve() == src_video.resolve():
            out_mp4 = out_dir / f"{src_video.stem}_rendered.mp4"

        opts = config.edit_options
        enc_cfg = nvenc_cfg or NVENCConfig(
            audio_codec=config.audio_codec,
            audio_bitrate=config.audio_bitrate,
            audio_sample_rate=config.audio_sample_rate,
        )
        sub_mode = (config.subtitle_mode or "none").strip().lower()
        if sub_mode not in SUBTITLE_EXPORT_MODES:
            sub_mode = "burn_in" if opts.burn_subtitles else "none"

        speed = max(0.25, min(4.0, float(opts.playback_speed)))
        trim_start = opts.trim_start_seconds
        trim_end = opts.trim_end_seconds
        if trim_start is not None and trim_end is not None and trim_end <= trim_start:
            raise ValueError("Trim end time must be greater than trim start time.")
        if on_progress is not None:
            on_progress(4, "Inspecting source video & NVENC capability...")

        video_info = probe_video_metadata(str(src_video))
        has_orig_audio = video_info.audio_codec != "none"
        base_dur = video_info.duration_seconds or 10.0
        if trim_end is not None:
            raw_window = min(base_dur, trim_end) - max(0.0, trim_start or 0.0)
        else:
            raw_window = base_dur - max(0.0, trim_start or 0.0)
        expected_dur = max(0.5, raw_window / speed)

        with tempfile.TemporaryDirectory(prefix="hakz_render_") as temp_dir:
            temp_path = Path(temp_dir)
            dub_wav_path = temp_path / "dub_track.wav"

            # Resolve Khmer narration source
            mixed_count = 0
            narration_input_path: Path | None = None
            if config.narration_mode == "custom_wav" and config.custom_narration_path:
                custom_wav = Path(config.custom_narration_path)
                if not custom_wav.is_file():
                    raise FileNotFoundError(f"Custom narration audio not found: {custom_wav}")
                narration_input_path = custom_wav
                mixed_count = 1
            elif config.narration_mode == "project_tts" and not opts.mute_dub:
                has_clips = any(
                    s.audio_path and Path(s.audio_path).is_file() for s in config.segments
                )
                if has_clips:
                    if on_progress is not None:
                        on_progress(12, "Assembling Khmer narration track...")
                    shifted = _scale_segments_for_edit(
                        config.segments,
                        playback_speed=1.0,
                        trim_start=trim_start,
                        trim_end=trim_end,
                        sync_offset_seconds=opts.dub_sync_offset_seconds,
                    )
                    if shifted:
                        _, mixed_count = assemble_dub_audio_track(
                            segments=shifted,
                            total_duration_seconds=max(0.5, expected_dur * speed),
                            output_wav_path=str(dub_wav_path),
                        )
                        narration_input_path = dub_wav_path

            # Resolve subtitles
            srt_filename = ""
            use_burn = False
            use_soft_mux = False
            if sub_mode != "none":
                if config.custom_subtitle_path and Path(config.custom_subtitle_path).is_file():
                    sub_source_segs = import_subtitles_file(
                        config.custom_subtitle_path, as_khmer=True
                    )
                else:
                    sub_source_segs = config.segments

                scaled_subs = _scale_segments_for_edit(
                    sub_source_segs,
                    playback_speed=speed,
                    trim_start=trim_start,
                    trim_end=trim_end,
                    sync_offset_seconds=opts.dub_sync_offset_seconds,
                )
                srt_content = segments_to_srt(scaled_subs, prefer_khmer=True)
                if srt_content.strip():
                    srt_filename = "khmer_subs.srt"
                    (temp_path / srt_filename).write_text(srt_content, encoding="utf-8")
                    use_burn = sub_mode in ("burn_in", "both")
                    use_soft_mux = sub_mode in ("soft_mux", "both")
                else:
                    raise RuntimeError(
                        f"Subtitle mode '{sub_mode}' selected, but no subtitle cues were available."
                    )

            bgm_file = Path(opts.bgm_path) if opts.bgm_path else None
            has_bgm = bgm_file is not None and bgm_file.is_file() and opts.bgm_volume > 0
            if narration_input_path is None and not has_orig_audio and not has_bgm:
                raise RuntimeError("No audio track, Khmer narration, or BGM available to render.")

            # Video filtergraph
            v_filters: list[str] = []
            if opts.crop_width > 0 and opts.crop_height > 0:
                cw = max(2, int(opts.crop_width) & ~1)
                ch = max(2, int(opts.crop_height) & ~1)
                cx = max(0, int(opts.crop_x))
                cy = max(0, int(opts.crop_y))
                v_filters.append(f"crop={cw}:{ch}:{cx}:{cy}")

            target_res = resolve_target_resolution(opts)
            if target_res is not None:
                rw, rh = target_res
                v_filters.append(
                    f"scale={rw}:{rh}:force_original_aspect_ratio=decrease,"
                    f"pad={rw}:{rh}:(ow-iw)/2:(oh-ih)/2,setsar=1"
                )

            out_fps = max(0.0, float(config.output_fps))
            if out_fps > 0.0:
                v_filters.append(f"fps={out_fps:g}")

            speed_changed = abs(speed - 1.0) > 0.001
            if speed_changed:
                v_filters.append(f"setpts=PTS/{speed:.4f}")

            if use_burn and srt_filename:
                style_str = build_ass_force_style(opts)
                v_filters.append(f"subtitles='{srt_filename}':force_style='{style_str}'")

            filter_parts: list[str] = []
            if v_filters:
                filter_parts.append(f"[0:v:0]{','.join(v_filters)}[vout]")
                video_map = "[vout]"
            else:
                video_map = "0:v:0"

            def _build_ffmpeg_args(video_codec_args: list[str]) -> list[str]:
                args: list[str] = ["-y"]
                if trim_start is not None and trim_start > 0:
                    args.extend(["-ss", f"{trim_start:.3f}"])
                if trim_end is not None and trim_end > 0:
                    args.extend(["-to", f"{trim_end:.3f}"])
                args.extend(["-i", str(src_video.resolve())])

                next_idx = 1
                dub_idx: int | None = None
                if narration_input_path is not None:
                    dub_idx = next_idx
                    args.extend(["-i", str(narration_input_path.resolve())])
                    next_idx += 1

                bgm_idx: int | None = None
                if has_bgm and bgm_file is not None:
                    bgm_idx = next_idx
                    if opts.bgm_loop:
                        args.extend(["-stream_loop", "-1"])
                    args.extend(["-i", str(bgm_file.resolve())])
                    next_idx += 1

                sub_idx: int | None = None
                if use_soft_mux and srt_filename:
                    sub_idx = next_idx
                    args.extend(["-i", srt_filename])
                    next_idx += 1

                local_filters = list(filter_parts)
                orig_gain = (
                    0.0
                    if (opts.mute_original or not has_orig_audio)
                    else max(0.0, opts.original_volume / 100.0)
                )
                dub_gain = 0.0 if opts.mute_dub else max(0.0, opts.dub_volume / 100.0)
                bgm_gain = max(0.0, opts.bgm_volume / 100.0) if bgm_idx is not None else 0.0

                speed_suffix = f",{build_atempo_chain(speed)}" if speed_changed else ""
                fade_parts: list[str] = []
                if opts.audio_fade_in_seconds > 0.05:
                    fin = min(expected_dur * 0.45, float(opts.audio_fade_in_seconds))
                    fade_parts.append(f"afade=t=in:st=0:d={fin:.3f}")
                if opts.audio_fade_out_seconds > 0.05:
                    fout = min(expected_dur * 0.45, float(opts.audio_fade_out_seconds))
                    fade_parts.append(
                        f"afade=t=out:st={max(0.0, expected_dur - fout):.3f}:d={fout:.3f}"
                    )
                if opts.normalize_audio:
                    fade_parts.append("loudnorm=I=-16:TP=-1.5:LRA=11")
                post_audio = ("," + ",".join(fade_parts)) if fade_parts else ""

                mix_labels: list[str] = []
                if has_orig_audio and (orig_gain > 0.0 or (dub_idx is None and bgm_idx is None)):
                    local_filters.append(f"[0:a]volume={orig_gain:.3f}{speed_suffix}[origa]")
                    mix_labels.append("[origa]")
                if dub_idx is not None:
                    local_filters.append(f"[{dub_idx}:a]volume={dub_gain:.3f}{speed_suffix}[duba]")
                    mix_labels.append("[duba]")
                if bgm_idx is not None:
                    local_filters.append(
                        f"[{bgm_idx}:a]volume={bgm_gain:.3f},atrim=0:{expected_dur:.3f}[bgma]"
                    )
                    mix_labels.append("[bgma]")

                if len(mix_labels) == 1:
                    lbl = mix_labels[0].strip("[]")
                    local_filters.append(f"[{lbl}]anull{post_audio}[aout]")
                else:
                    local_filters.append(
                        f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:"
                        f"dropout_transition=0:normalize=0{post_audio}[aout]"
                    )

                args.extend(["-filter_complex", ";".join(local_filters)])
                args.extend(["-map", video_map, "-map", "[aout]"])
                if sub_idx is not None:
                    args.extend(
                        [
                            "-map",
                            f"{sub_idx}:0",
                            "-c:s",
                            "mov_text",
                            "-metadata:s:s:0",
                            "language=khm",
                            "-metadata:s:s:0",
                            "title=Khmer",
                        ]
                    )

                args.extend(video_codec_args)
                args.extend(
                    [
                        "-c:a",
                        config.audio_codec,
                        "-b:a",
                        "128k" if opts.quality_mode == "preview" else config.audio_bitrate,
                        "-ar",
                        str(config.audio_sample_rate),
                        "-ac",
                        "2",
                        "-shortest",
                        "-movflags",
                        "+faststart",
                        str(out_mp4.resolve()),
                    ]
                )
                return args

            needs_reencode = (
                _requires_video_reencode(opts, use_subtitles=use_burn, target_res=target_res)
                or out_fps > 0.0
            )
            if config.encoder == "copy" and not needs_reencode:
                v_args, encoder_used = ["-c:v", "copy"], "copy"
            else:
                nvenc_ok, nvenc_msg = detect_nvenc_support()
                if on_log is not None and config.encoder in ("auto", "h264_nvenc"):
                    on_log("INFO" if nvenc_ok else "WARN", nvenc_msg)
                req_enc = "libx264" if config.encoder == "copy" else config.encoder
                v_args, encoder_used = build_video_encoder_args(
                    req_enc,
                    quality_mode=opts.quality_mode,
                    nvenc_cfg=enc_cfg,
                    nvenc_available=nvenc_ok,
                )

            if on_log is not None:
                on_log(
                    "INFO",
                    (
                        f"Final render -> encoder={encoder_used}, sub_mode={sub_mode}, "
                        f"audio={config.audio_codec} {config.audio_bitrate} {config.audio_sample_rate}Hz, "
                        f"out='{out_mp4.name}'"
                    ),
                )

            try:
                run_ffmpeg_with_progress(
                    args=_build_ffmpeg_args(v_args),
                    total_duration_seconds=expected_dur,
                    cwd=temp_path,
                    on_progress=(
                        lambda pct: on_progress(
                            20 + int(pct * 0.70), f"Encoding MP4 ({encoder_used}: {pct}%)..."
                        )
                        if on_progress is not None
                        else None
                    ),
                    is_cancelled=is_cancelled,
                )
            except Exception as exc:
                if encoder_used == "h264_nvenc" and is_nvenc_runtime_error(str(exc)):
                    if on_log is not None:
                        on_log(
                            "WARN",
                            f"NVENC runtime failure ({exc}); falling back once to libx264.",
                        )
                    v_args, encoder_used = build_video_encoder_args(
                        "libx264", quality_mode=opts.quality_mode, nvenc_cfg=enc_cfg
                    )
                    run_ffmpeg_with_progress(
                        args=_build_ffmpeg_args(v_args),
                        total_duration_seconds=expected_dur,
                        cwd=temp_path,
                        on_progress=(
                            lambda pct: on_progress(
                                20 + int(pct * 0.70), f"Encoding MP4 (libx264 fallback: {pct}%)..."
                            )
                            if on_progress is not None
                            else None
                        ),
                        is_cancelled=is_cancelled,
                    )
                else:
                    raise

            # Strictly validate output MP4 BEFORE reporting success
            if on_progress is not None:
                on_progress(93, "Validating rendered MP4 streams & duration...")

            validation = validate_rendered_mp4(
                out_mp4,
                expected_duration_seconds=expected_dur,
                expect_audio=True,
                expected_subtitle_mode=sub_mode,
                expected_burned_subtitles=use_burn,
                expected_resolution=target_res,
            )
            if not validation.valid:
                # Never leave broken invalid export claiming success
                if out_mp4.is_file():
                    try:
                        out_mp4.unlink()
                    except OSError:
                        pass
                raise RuntimeError(f"Output MP4 validation failed: {validation.summary}")

            if on_log is not None:
                on_log("INFO", f"Verified output: {validation.summary}")

            if repo is not None:
                repo.record_export_history(
                    project_id=project_id,
                    source_video_path=str(src_video),
                    output_path=str(out_mp4),
                    encoder_used=encoder_used,
                    resolution=f"{validation.width}x{validation.height}",
                    fps=validation.fps,
                    duration_seconds=validation.video_duration_seconds,
                    file_size_bytes=validation.file_size_bytes,
                    subtitle_mode=sub_mode,
                    status="completed",
                    validation_summary=validation.summary,
                )

            if on_progress is not None:
                on_progress(100, "Export validated & complete")

            return FinalRenderResult(
                output_path=str(out_mp4),
                encoder_used=encoder_used,
                resolution=f"{validation.width}x{validation.height}",
                fps=validation.fps,
                duration_seconds=validation.video_duration_seconds,
                file_size_bytes=validation.file_size_bytes,
                subtitle_mode=sub_mode,
                soft_subtitles_muxed=validation.has_subtitle_stream,
                burned_subtitles=use_burn,
                mixed_segments=mixed_count,
                muted_original=opts.mute_original,
                validation=validation,
            )
    except Exception as exc:
        if out_mp4 is not None and out_mp4.is_file() and (is_cancelled is not None and is_cancelled()):
            try:
                out_mp4.unlink()
            except OSError:
                pass
        if repo is not None:
            status = "cancelled" if "cancel" in str(exc).lower() else "failed"
            repo.record_export_history(
                project_id=project_id,
                source_video_path=str(src_video),
                output_path=str(out_mp4) if out_mp4 is not None else "",
                encoder_used=encoder_used,
                resolution="",
                fps=0.0,
                duration_seconds=expected_dur,
                file_size_bytes=0,
                subtitle_mode=sub_mode,
                status=status,
                error_message=str(exc),
            )
        raise
    finally:
        _RENDER_WORKER_SEMAPHORE.release()
        time.sleep(0)
