"""SRT subtitle import and export helpers."""

from __future__ import annotations

import re
from pathlib import Path

from core.models import Segment, SegmentStatus

_TIMESTAMP_RE = re.compile(
    r"^\s*(\d{1,3}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{1,3}):(\d{2}):(\d{2})[,.](\d{3})"
)


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as an SRT timestamp (`HH:MM:SS,mmm`)."""
    safe_seconds = max(0.0, float(seconds))
    total_millis = round(safe_seconds * 1000)
    hours, rem_millis = divmod(total_millis, 3_600_000)
    minutes, rem_millis = divmod(rem_millis, 60_000)
    secs, millis = divmod(rem_millis, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _hms_to_seconds(hours: str, minutes: str, seconds: str, millis: str) -> float:
    return (
        int(hours) * 3600.0
        + int(minutes) * 60.0
        + int(seconds)
        + int(millis) / 1000.0
    )


def segments_to_srt(segments: list[Segment], prefer_khmer: bool = False) -> str:
    """Serialize segments into standard UTF-8 SRT subtitle text."""
    blocks: list[str] = []
    for pos, seg in enumerate(segments, start=1):
        start_str = format_srt_timestamp(seg.start_seconds)
        end_str = format_srt_timestamp(max(seg.end_seconds, seg.start_seconds))
        if prefer_khmer and seg.khmer_text.strip():
            text = seg.khmer_text.strip()
        else:
            text = seg.original_text.strip() or seg.khmer_text.strip()
        blocks.append(f"{pos}\n{start_str} --> {end_str}\n{text}")
    if not blocks:
        return ""
    return "\n\n".join(blocks) + "\n"


def parse_srt_text(content: str) -> list[Segment]:
    """Parse SRT subtitle text into a list of Segment objects."""
    normalized = content.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        raise ValueError("The selected SRT file is empty.")

    raw_blocks = re.split(r"\n\s*\n", normalized)
    segments: list[Segment] = []

    for block in raw_blocks:
        lines = [line for line in block.split("\n") if line.strip() != ""]
        if not lines:
            continue

        time_line_idx = 0
        if "-->" not in lines[0] and len(lines) > 1 and "-->" in lines[1]:
            time_line_idx = 1

        match = _TIMESTAMP_RE.match(lines[time_line_idx])
        if not match:
            continue

        start_sec = _hms_to_seconds(*match.groups()[0:4])
        end_sec = _hms_to_seconds(*match.groups()[4:8])
        if end_sec < start_sec:
            end_sec = start_sec

        text = "\n".join(lines[time_line_idx + 1 :]).strip()
        segments.append(
            Segment(
                index=len(segments) + 1,
                start_seconds=round(start_sec, 3),
                end_seconds=round(end_sec, 3),
                original_text=text,
                khmer_text="",
                status=SegmentStatus.TRANSCRIBED,
            )
        )

    if not segments:
        raise ValueError("No valid subtitle cues were found in the SRT file.")
    return segments


def export_srt_file(
    segments: list[Segment], file_path: str, prefer_khmer: bool = False
) -> None:
    """Write segments to an SRT file using UTF-8 encoding."""
    if not segments:
        raise ValueError("There are no segments to export.")
    srt_content = segments_to_srt(segments, prefer_khmer=prefer_khmer)
    Path(file_path).write_text(srt_content, encoding="utf-8")


def import_srt_file(file_path: str) -> list[Segment]:
    """Read and parse an SRT file from disk."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"SRT file not found: {file_path}")
    content = path.read_text(encoding="utf-8-sig")
    return parse_srt_text(content)
