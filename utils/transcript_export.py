"""Transcript search and export helpers (TXT, JSON, SRT)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.models import Segment
from utils.srt_helper import format_srt_timestamp, segments_to_srt


def _format_hms_dot(seconds: float) -> str:
    return format_srt_timestamp(seconds).replace(",", ".")


def filter_segments(segments: list[Segment], query: str) -> list[Segment]:
    """Return segments matching a case-insensitive query across index, original, or Khmer text."""
    cleaned = query.strip().lower()
    if not cleaned:
        return list(segments)
    return [
        seg
        for seg in segments
        if cleaned in seg.original_text.lower()
        or cleaned in seg.khmer_text.lower()
        or cleaned == str(seg.index)
    ]


def segments_to_txt(
    segments: list[Segment],
    include_timestamps: bool = True,
    prefer_khmer: bool = False,
) -> str:
    """Serialize transcript segments to plain UTF-8 text."""
    lines: list[str] = []
    for seg in segments:
        if prefer_khmer and seg.khmer_text.strip():
            text = seg.khmer_text.strip()
        else:
            text = seg.original_text.strip() or seg.khmer_text.strip()
        if not text:
            continue
        if include_timestamps:
            lines.append(
                f"[{_format_hms_dot(seg.start_seconds)} --> {_format_hms_dot(seg.end_seconds)}] {text}"
            )
        else:
            lines.append(text)
    if not lines:
        return ""
    return "\n".join(lines) + "\n"


def segments_to_json(
    segments: list[Segment],
    detected_language: str = "zh",
    duration_seconds: float = 0.0,
) -> str:
    """Serialize transcript segments (IDs, timestamps, confidence, word timestamps) to JSON."""
    payload: dict[str, Any] = {
        "language": detected_language,
        "duration_seconds": round(max(0.0, float(duration_seconds)), 3),
        "segment_count": len(segments),
        "segments": [
            {
                "id": seg.index,
                "start_seconds": round(float(seg.start_seconds), 3),
                "end_seconds": round(float(seg.end_seconds), 3),
                "original_text": seg.original_text,
                "khmer_text": seg.khmer_text,
                "status": seg.status.value,
                "confidence": seg.confidence,
                "words": list(seg.words),
            }
            for seg in segments
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def export_transcript_txt(
    segments: list[Segment],
    output_path: str | Path,
    include_timestamps: bool = True,
    prefer_khmer: bool = False,
) -> Path:
    """Write transcript segments to a `.txt` file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        segments_to_txt(
            segments,
            include_timestamps=include_timestamps,
            prefer_khmer=prefer_khmer,
        ),
        encoding="utf-8",
    )
    return path


def export_transcript_json(
    segments: list[Segment],
    output_path: str | Path,
    detected_language: str = "zh",
    duration_seconds: float = 0.0,
) -> Path:
    """Write structured transcript JSON (with confidence & word timestamps) to disk."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        segments_to_json(
            segments,
            detected_language=detected_language,
            duration_seconds=duration_seconds,
        ),
        encoding="utf-8",
    )
    return path


def export_transcript_srt(
    segments: list[Segment],
    output_path: str | Path,
    prefer_khmer: bool = False,
) -> Path:
    """Write transcript segments to a `.srt` file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        segments_to_srt(segments, prefer_khmer=prefer_khmer),
        encoding="utf-8",
    )
    return path
