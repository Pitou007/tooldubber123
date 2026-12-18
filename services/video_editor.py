"""Non-destructive video & audio editing service backed by FFmpeg."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from core.dubber import ExportResult, assemble_dub_audio_track
from core.models import Segment
from core.tts import TARGET_CHANNELS, TARGET_SAMPLE_RATE
from infrastructure.ffmpeg_runner import require_ffmpeg, run_ffmpeg_with_progress
from utils.ffmpeg_helper import probe_video_metadata
from utils.srt_helper import segments_to_srt

RESOLUTION_PRESETS: dict[str, tuple[int, int] | None] = {
    "Source (Keep Original)": None,
    "1920x1080 (1080p HD)": (1920, 1080),
    "1280x720 (720p HD)": (1280, 720),
    "854x480 (480p SD)": (854, 480),
    "1080x1920 (9:16 Vertical)": (1080, 1920),
}

SUBTITLE_PLACEMENTS: tuple[str, ...] = ("Bottom", "Middle", "Top")
QUALITY_MODES: tuple[str, ...] = ("final", "preview")


@dataclass(slots=True)
class VideoEditOptions:
    """Non-destructive video, styled subtitle, and multi-track audio editing parameters."""

    # Playback & geometry
    playback_speed: float = 1.0
    trim_start_seconds: float | None = None
    trim_end_seconds: float | None = None
    crop_x: int = 0
    crop_y: int = 0
    crop_width: int = 0
    crop_height: int = 0
    resolution_preset: str = "Source (Keep Original)"
    output_width: int = 0
    output_height: int = 0
    quality_mode: str = "final"  # "preview" (fast ultrafast <=720p) vs "final" (full crf=20)

    # Subtitle styling & position
    burn_subtitles: bool = False
    subtitle_placement: str = "Bottom"  # Bottom / Middle / Top
    subtitle_font_size: int = 24
    subtitle_color: str = "#FFFFFF"
    subtitle_bg_color: str = "#000000"
    subtitle_bg_opacity: int = 65  # 0..100%
    subtitle_margin_v: int = 28

    # Audio mix, fades, BGM & synchronization
    original_volume: int = 15
    dub_volume: int = 100
    mute_original: bool = False
    mute_dub: bool = False
    dub_sync_offset_seconds: float = 0.0
    audio_fade_in_seconds: float = 0.0
    audio_fade_out_seconds: float = 0.0
    bgm_path: str = ""
    bgm_volume: int = 20
    bgm_loop: bool = True
    normalize_audio: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize non-destructive edit settings cleanly for SQLite persistence."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VideoEditOptions:
        """Restore VideoEditOptions cleanly from SQLite JSON dict."""
        if not data:
            return cls()
        defaults = cls()
        kwargs: dict[str, Any] = {}
        for field_name in asdict(defaults):
            if field_name in data:
                kwargs[field_name] = data[field_name]
        return cls(**kwargs)


def resolve_target_resolution(options: VideoEditOptions) -> tuple[int, int] | None:
    """Return `(width, height)` for export, or None to preserve source resolution."""
    if options.output_width > 0 and options.output_height > 0:
        w, h = int(options.output_width), int(options.output_height)
    else:
        preset = RESOLUTION_PRESETS.get(options.resolution_preset)
        if preset is None:
            if options.quality_mode == "preview":
                return (1280, 720)
            return None
        w, h = preset

    if options.quality_mode == "preview" and w > 1280:
        ratio = 1280.0 / float(w)
        w = 1280
        h = max(2, int(round(h * ratio)) & ~1)
    # H.264 / yuv420p requires even dimensions
    w = max(2, w & ~1)
    h = max(2, h & ~1)
    return (w, h)


def hex_to_ass_color(hex_color: str, alpha_percent: int = 0) -> str:
    """Convert `#RRGGBB` + opacity (0=opaque..100=transparent ASS alpha) into `&HAABBGGRR`."""
    cleaned = (hex_color or "#FFFFFF").strip().lstrip("#")
    if len(cleaned) != 6:
        cleaned = "FFFFFF"
    try:
        r = int(cleaned[0:2], 16)
        g = int(cleaned[2:4], 16)
        b = int(cleaned[4:6], 16)
    except ValueError:
        r, g, b = 255, 255, 255
    alpha_clamped = max(0, min(100, int(alpha_percent)))
    ass_alpha = int(round((alpha_clamped / 100.0) * 255))
    return f"&H{ass_alpha:02X}{b:02X}{g:02X}{r:02X}"


def build_ass_force_style(options: VideoEditOptions) -> str:
    """Build FFmpeg libass `force_style` matching placement, font size, colors, & margin."""
    placement_map = {"Bottom": 2, "Middle": 5, "Top": 8}
    alignment = placement_map.get(options.subtitle_placement, 2)
    font_size = max(12, min(72, int(options.subtitle_font_size)))
    primary = hex_to_ass_color(options.subtitle_color, alpha_percent=0)
    # Convert CSS-style opacity (100=solid, 0=transparent) -> ASS transparency (0=solid, 255=clear)
    bg_transparency = max(0, min(100, 100 - int(options.subtitle_bg_opacity)))
    back = hex_to_ass_color(options.subtitle_bg_color, alpha_percent=bg_transparency)
    border_style = 4 if int(options.subtitle_bg_opacity) > 0 else 1
    margin_v = max(0, min(250, int(options.subtitle_margin_v)))
    return (
        f"Alignment={alignment},"
        f"FontSize={font_size},"
        f"PrimaryColour={primary},"
        f"BackColour={back},"
        f"OutlineColour={back},"
        f"BorderStyle={border_style},"
        f"Outline=1,"
        f"MarginV={margin_v}"
    )


def build_atempo_chain(speed: float) -> str:
    """Build a valid FFmpeg atempo filter chain for any speed in [0.25, 4.0]."""
    clamped = max(0.25, min(4.0, float(speed)))
    factors: list[float] = []
    remaining = clamped
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    factors.append(remaining)
    return ",".join(f"atempo={f:.4f}" for f in factors)


def _scale_segments_for_edit(
    segments: list[Segment],
    playback_speed: float,
    trim_start: float | None,
    trim_end: float | None,
    sync_offset_seconds: float = 0.0,
) -> list[Segment]:
    """Adjust segment timestamps non-destructively for trim window, sync offset, & speed."""
    t_start = max(0.0, float(trim_start or 0.0))
    speed = max(0.25, min(4.0, float(playback_speed)))
    offset = float(sync_offset_seconds)
    adjusted: list[Segment] = []

    for seg in segments:
        raw_s = max(0.0, seg.start_seconds + offset)
        raw_e = max(raw_s + 0.1, seg.end_seconds + offset)
        if trim_end is not None and raw_s >= trim_end:
            continue
        if raw_e <= t_start:
            continue
        s = max(0.0, raw_s - t_start) / speed
        e_base = min(trim_end, raw_e) if trim_end is not None else raw_e
        e = max(s + 0.1, (e_base - t_start) / speed)
        adjusted.append(
            replace(
                seg,
                start_seconds=round(s, 3),
                end_seconds=round(e, 3),
            )
        )
    return adjusted


def _requires_video_reencode(
    options: VideoEditOptions,
    *,
    use_subtitles: bool,
    target_res: tuple[int, int] | None,
) -> bool:
    """Return True only when video pixels or GOP trim require re-encoding."""
    speed_changed = abs(max(0.25, min(4.0, float(options.playback_speed))) - 1.0) > 0.001
    has_crop = options.crop_width > 0 and options.crop_height > 0
    has_trim = options.trim_start_seconds is not None or options.trim_end_seconds is not None
    return bool(
        speed_changed
        or has_crop
        or target_res is not None
        or use_subtitles
        or has_trim
        or options.quality_mode == "preview"
    )


def render_edited_mp4(
    video_path: str,
    segments: list[Segment],
    output_mp4_path: str,
    options: VideoEditOptions,
    on_progress: Callable[[int, str], None] | None = None,
    on_log: Callable[[str, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> ExportResult:
    """Export edited MP4 with trim, crop, resize, speed, styled subs, fades & BGM."""
    src_video = Path(video_path)
    if not src_video.is_file():
        raise FileNotFoundError(f"Source video not found: {video_path}")

    require_ffmpeg()

    speed = max(0.25, min(4.0, float(options.playback_speed)))
    trim_start = options.trim_start_seconds
    trim_end = options.trim_end_seconds
    if trim_start is not None and trim_end is not None and trim_end <= trim_start:
        raise ValueError("Trim end time must be greater than trim start time.")

    if on_progress is not None:
        on_progress(5, "Inspecting video streams...")

    video_info = probe_video_metadata(str(src_video))
    has_orig_audio = video_info.audio_codec != "none"
    has_dub_clips = (
        not options.mute_dub
        and any(s.audio_path and Path(s.audio_path).is_file() for s in segments)
    )
    bgm_file = Path(options.bgm_path) if options.bgm_path else None
    has_bgm = bgm_file is not None and bgm_file.is_file() and options.bgm_volume > 0

    if not has_dub_clips and not has_orig_audio and not has_bgm:
        raise RuntimeError("No audio stream, Khmer narration, or BGM available to export.")

    base_dur = video_info.duration_seconds or 10.0
    if trim_end is not None:
        effective_dur = min(base_dur, trim_end) - max(0.0, trim_start or 0.0)
    else:
        effective_dur = base_dur - max(0.0, trim_start or 0.0)
    effective_dur = max(0.5, effective_dur / speed)

    with tempfile.TemporaryDirectory(prefix="hakz_edit_") as temp_dir:
        temp_path = Path(temp_dir)
        dub_wav_path = temp_path / "dub_track.wav"

        mixed_count = 0
        if has_dub_clips:
            if on_progress is not None:
                on_progress(15, "Assembling synchronized Khmer narration...")
            shifted_for_mix = _scale_segments_for_edit(
                segments,
                playback_speed=1.0,
                trim_start=trim_start,
                trim_end=trim_end,
                sync_offset_seconds=options.dub_sync_offset_seconds,
            )
            if shifted_for_mix:
                _, mixed_count = assemble_dub_audio_track(
                    segments=shifted_for_mix,
                    total_duration_seconds=max(0.5, effective_dur * speed),
                    output_wav_path=str(dub_wav_path),
                )

        sub_segments = _scale_segments_for_edit(
            segments,
            playback_speed=speed,
            trim_start=trim_start,
            trim_end=trim_end,
            sync_offset_seconds=options.dub_sync_offset_seconds,
        )
        srt_filename = ""
        use_subtitles = False
        if options.burn_subtitles:
            srt_content = segments_to_srt(sub_segments, prefer_khmer=True)
            if srt_content.strip():
                srt_filename = "khmer_subs.srt"
                (temp_path / srt_filename).write_text(srt_content, encoding="utf-8")
                use_subtitles = True

        # Video filtergraph: Crop -> Resize -> Speed -> Styled Subtitles
        v_filters: list[str] = []
        if options.crop_width > 0 and options.crop_height > 0:
            cw = max(2, int(options.crop_width) & ~1)
            ch = max(2, int(options.crop_height) & ~1)
            cx = max(0, int(options.crop_x))
            cy = max(0, int(options.crop_y))
            v_filters.append(f"crop={cw}:{ch}:{cx}:{cy}")

        target_res = resolve_target_resolution(options)
        if target_res is not None:
            rw, rh = target_res
            v_filters.append(
                f"scale={rw}:{rh}:force_original_aspect_ratio=decrease,"
                f"pad={rw}:{rh}:(ow-iw)/2:(oh-ih)/2,setsar=1"
            )

        speed_changed = abs(speed - 1.0) > 0.001
        if speed_changed:
            v_filters.append(f"setpts=PTS/{speed:.4f}")

        if use_subtitles:
            style_str = build_ass_force_style(options)
            v_filters.append(f"subtitles='{srt_filename}':force_style='{style_str}'")

        filter_parts: list[str] = []
        if v_filters:
            filter_parts.append(f"[0:v:0]{','.join(v_filters)}[vout]")
            video_map = "[vout]"
        else:
            video_map = "0:v:0"

        # Audio inputs: [0] source video, optional dub wav, optional BGM
        args: list[str] = ["-y"]
        if trim_start is not None and trim_start > 0:
            args.extend(["-ss", f"{trim_start:.3f}"])
        if trim_end is not None and trim_end > 0:
            args.extend(["-to", f"{trim_end:.3f}"])
        args.extend(["-i", str(src_video.resolve())])

        next_idx = 1
        dub_input_idx: int | None = None
        if mixed_count > 0:
            dub_input_idx = next_idx
            args.extend(["-i", str(dub_wav_path.resolve())])
            next_idx += 1

        bgm_input_idx: int | None = None
        if has_bgm and bgm_file is not None:
            bgm_input_idx = next_idx
            if options.bgm_loop:
                args.extend(["-stream_loop", "-1"])
            args.extend(["-i", str(bgm_file.resolve())])
            next_idx += 1

        orig_gain = (
            0.0
            if (options.mute_original or not has_orig_audio)
            else max(0.0, options.original_volume / 100.0)
        )
        dub_gain = 0.0 if options.mute_dub else max(0.0, options.dub_volume / 100.0)
        bgm_gain = max(0.0, options.bgm_volume / 100.0) if bgm_input_idx is not None else 0.0

        speed_audio_suffix = f",{build_atempo_chain(speed)}" if speed_changed else ""
        fade_parts: list[str] = []
        if options.audio_fade_in_seconds > 0.05:
            fin = min(effective_dur * 0.45, float(options.audio_fade_in_seconds))
            fade_parts.append(f"afade=t=in:st=0:d={fin:.3f}")
        if options.audio_fade_out_seconds > 0.05:
            fout = min(effective_dur * 0.45, float(options.audio_fade_out_seconds))
            f_start = max(0.0, effective_dur - fout)
            fade_parts.append(f"afade=t=out:st={f_start:.3f}:d={fout:.3f}")
        if options.normalize_audio:
            fade_parts.append("loudnorm=I=-16:TP=-1.5:LRA=11")
        post_audio = ("," + ",".join(fade_parts)) if fade_parts else ""

        mix_labels: list[str] = []
        if has_orig_audio and (orig_gain > 0.0 or (dub_input_idx is None and bgm_input_idx is None)):
            filter_parts.append(f"[0:a]volume={orig_gain:.3f}{speed_audio_suffix}[origa]")
            mix_labels.append("[origa]")
        if dub_input_idx is not None:
            filter_parts.append(
                f"[{dub_input_idx}:a]volume={dub_gain:.3f}{speed_audio_suffix}[duba]"
            )
            mix_labels.append("[duba]")
        if bgm_input_idx is not None:
            filter_parts.append(
                f"[{bgm_input_idx}:a]volume={bgm_gain:.3f},atrim=0:{effective_dur:.3f}[bgma]"
            )
            mix_labels.append("[bgma]")

        if len(mix_labels) == 1:
            lbl = mix_labels[0].strip("[]")
            filter_parts.append(f"[{lbl}]anull{post_audio}[aout]")
        else:
            inputs_str = "".join(mix_labels)
            filter_parts.append(
                f"{inputs_str}amix=inputs={len(mix_labels)}:duration=first:dropout_transition=0:normalize=0{post_audio}[aout]"
            )
        audio_map = "[aout]"

        out_mp4 = Path(output_mp4_path)
        out_mp4.parent.mkdir(parents=True, exist_ok=True)

        args.extend(["-filter_complex", ";".join(filter_parts)])
        args.extend(["-map", video_map, "-map", audio_map])

        must_reencode_video = _requires_video_reencode(
            options, use_subtitles=use_subtitles, target_res=target_res
        )
        if must_reencode_video:
            preset = "ultrafast" if options.quality_mode == "preview" else "medium"
            crf = "28" if options.quality_mode == "preview" else "20"
            args.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    preset,
                    "-crf",
                    crf,
                    "-pix_fmt",
                    "yuv420p",
                ]
            )
        else:
            # Avoid unnecessary video stream re-encoding when only audio mix changes
            args.extend(["-c:v", "copy"])

        args.extend(
            [
                "-c:a",
                "aac",
                "-b:a",
                "128k" if options.quality_mode == "preview" else "192k",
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

        if on_log is not None:
            on_log(
                "INFO",
                (
                    f"Rendering MP4 ({options.quality_mode} quality, "
                    f"v_encode={'libx264' if must_reencode_video else 'stream-copy'}, "
                    f"speed={speed:.2f}x, clips={mixed_count}, bgm={has_bgm}, "
                    f"burn_subs={use_subtitles})..."
                ),
            )

        run_ffmpeg_with_progress(
            args=args,
            total_duration_seconds=effective_dur,
            cwd=temp_path,
            on_progress=(
                lambda pct: on_progress(25 + int(pct * 0.75), f"Encoding MP4 ({pct}%)...")
                if on_progress is not None
                else None
            ),
            is_cancelled=is_cancelled,
        )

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
