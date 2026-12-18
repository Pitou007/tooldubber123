"""Formatting and parsing helpers for timestamps, durations, and file sizes."""

from __future__ import annotations


def format_timestamp(seconds: float, include_millis: bool = True) -> str:
    """Format seconds into `HH:MM:SS.mmm` or `MM:SS` for UI display."""
    safe_seconds = max(0.0, float(seconds))
    total_millis = round(safe_seconds * 1000)
    hours, rem_millis = divmod(total_millis, 3_600_000)
    minutes, rem_millis = divmod(rem_millis, 60_000)
    secs, millis = divmod(rem_millis, 1_000)

    if include_millis:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_file_size(num_bytes: int) -> str:
    """Convert a byte count into a human-readable size string."""
    if num_bytes <= 0:
        return "0 B"
    units = ("B", "KB", "MB", "GB", "TB")
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def parse_frame_rate(raw_rate: str | None) -> float:
    """Parse an FFprobe frame-rate string such as '30000/1001' into a float."""
    if not raw_rate:
        return 0.0
    text = raw_rate.strip()
    if "/" in text:
        num_str, den_str = text.split("/", maxsplit=1)
        try:
            numerator = float(num_str)
            denominator = float(den_str)
        except ValueError:
            return 0.0
        if denominator == 0:
            return 0.0
        return round(numerator / denominator, 2)
    try:
        return round(float(text), 2)
    except ValueError:
        return 0.0
