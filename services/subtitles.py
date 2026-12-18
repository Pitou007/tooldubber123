"""Khmer subtitle engine: SRT, VTT, JSON I/O, Khmer Unicode wrapping, split/merge & sync."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import replace
from pathlib import Path
from typing import Any

from core.models import Segment, SegmentStatus
from utils.srt_helper import format_srt_timestamp, parse_srt_text, segments_to_srt

DEFAULT_MAX_CHARS_PER_LINE = 42
DEFAULT_MAX_LINES_PER_CUE = 2
MIN_CUE_DURATION_SECONDS = 0.1

_STRICT_TIME_RE = re.compile(
    r"^\s*(?:(\d+):)?([0-5]\d):([0-5]\d)(?:[.,](\d{1,3}))?\s*$"
)
_VTT_CUE_TIME_RE = re.compile(
    r"^\s*(\d{1,3}:)?([0-5]?\d):([0-5]\d)[.,](\d{3})\s*-->\s*(\d{1,3}:)?([0-5]?\d):([0-5]\d)[.,](\d{3})"
)


class SubtitleValidationError(ValueError):
    """Raised when a subtitle timestamp, duration, or file payload is invalid."""


def normalize_khmer_unicode(text: str) -> str:
    """Normalize Khmer Unicode text to NFC so base consonants & diacritics stay canonical."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", cleaned)


def split_khmer_clusters(text: str) -> list[str]:
    """Split text into indivisible visual/grapheme clusters safe for Khmer script.

    Keeps Khmer base consonants grouped with any subjoined coeng (`U+17D2` + consonant),
    dependent vowel signs (`U+17B6..U+17D3`, `U+17DD`), zero-width joiners, and
    combining marks so wrapping never breaks inside a syllable ligature.
    """
    normalized = normalize_khmer_unicode(text)
    if not normalized:
        return []

    clusters: list[str] = []
    i = 0
    n = len(normalized)
    while i < n:
        ch = normalized[i]
        cluster = [ch]
        i += 1

        while i < n:
            nxt = normalized[i]
            cp = ord(nxt)
            cat = unicodedata.category(nxt)
            # Attach coeng (U+17D2) + the following consonant atomically
            if nxt == "\u17d2":
                cluster.append(nxt)
                i += 1
                if i < n:
                    cluster.append(normalized[i])
                    i += 1
                continue
            # Attach Khmer vowel signs / diacritics (17B6..17D3, 17DD), combining marks, or ZWJ
            if (
                (0x17B6 <= cp <= 0x17D3)
                or cp == 0x17DD
                or cp == 0x200D
                or cat in ("Mn", "Mc", "Me")
            ):
                cluster.append(nxt)
                i += 1
                continue
            break

        clusters.append("".join(cluster))
    return clusters


def count_display_chars(line: str) -> int:
    """Count visual character clusters in a subtitle line (ignoring ZWSP `\u200b`)."""
    return sum(1 for c in split_khmer_clusters(line) if c != "\u200b")


def wrap_subtitle_text(
    text: str,
    max_chars_per_line: int = DEFAULT_MAX_CHARS_PER_LINE,
    max_lines: int = 0,
) -> str:
    """Wrap Khmer/UTF-8 subtitle text cleanly within `max_chars_per_line` clusters per line.

    Prefers whitespace, ZWSP (`\u200b`), and punctuation breaks; falls back to breaking
    only on complete Khmer grapheme cluster boundaries (never mid-ligature).
    """
    limit = max(8, int(max_chars_per_line))
    normalized = normalize_khmer_unicode(text).strip()
    if not normalized:
        return ""

    wrapped_lines: list[str] = []
    # Flatten existing explicit newlines first so re-wrapping reflows cleanly
    paragraphs = [p.strip() for p in normalized.split("\n") if p.strip()]
    for para in paragraphs:
        clusters = split_khmer_clusters(para)
        cur: list[str] = []
        last_break_idx: int | None = None

        for cl in clusters:
            cur.append(cl)
            visible_len = sum(1 for c in cur if c != "\u200b")
            if cl in (" ", "\t", "\u200b", "។", "៕", "៖", ",", ".", "!", "?", "，", "。", "！", "？"):
                last_break_idx = len(cur)

            if visible_len > limit:
                if last_break_idx is not None and last_break_idx > 0:
                    head = "".join(cur[:last_break_idx]).strip()
                    tail = cur[last_break_idx:]
                    if head:
                        wrapped_lines.append(head)
                    cur = [c for c in tail if not (not cur[:0] and c == " ")]
                    while cur and cur[0] == " ":
                        cur.pop(0)
                    last_break_idx = None
                else:
                    # Break strictly BEFORE the cluster that exceeded limit
                    overflow_cl = cur.pop()
                    head = "".join(cur).strip()
                    if head:
                        wrapped_lines.append(head)
                    cur = [] if overflow_cl == " " else [overflow_cl]
                    last_break_idx = None

        tail_str = "".join(cur).strip()
        if tail_str:
            wrapped_lines.append(tail_str)

    if max_lines > 0 and len(wrapped_lines) > max_lines:
        kept = wrapped_lines[: max_lines - 1]
        remainder = " ".join(wrapped_lines[max_lines - 1 :]).strip()
        kept.append(remainder)
        return "\n".join(kept)
    return "\n".join(wrapped_lines)


def format_vtt_timestamp(seconds: float) -> str:
    """Format non-negative seconds as a WebVTT timestamp (`HH:MM:SS.mmm`)."""
    safe = max(0.0, float(seconds))
    total_millis = round(safe * 1000)
    hours, rem = divmod(total_millis, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def parse_timestamp(raw: str) -> float:
    """Parse `HH:MM:SS,mmm`, `HH:MM:SS.mmm`, `MM:SS.mmm`, or numeric seconds strictly."""
    cleaned = (raw or "").strip()
    if not cleaned:
        raise SubtitleValidationError("Timestamp cannot be empty.")

    m = _STRICT_TIME_RE.match(cleaned)
    if m:
        h_str, m_str, s_str, ms_str = m.groups()
        hours = int(h_str) if h_str is not None else 0
        minutes = int(m_str)
        seconds = int(s_str)
        millis = int((ms_str or "0").ljust(3, "0")[:3])
        return round(hours * 3600.0 + minutes * 60.0 + seconds + millis / 1000.0, 3)

    try:
        numeric = float(cleaned)
    except ValueError as exc:
        raise SubtitleValidationError(
            f"Invalid timestamp '{cleaned}'. Use HH:MM:SS,mmm (or seconds)."
        ) from exc

    if numeric < 0.0:
        raise SubtitleValidationError(f"Timestamp cannot be negative ({numeric}s).")
    return round(numeric, 3)


def validate_time_range(start_seconds: float, end_seconds: float) -> tuple[float, float]:
    """Validate subtitle timestamps (non-negative and end > start)."""
    start = round(float(start_seconds), 3)
    end = round(float(end_seconds), 3)
    if start < 0.0:
        raise SubtitleValidationError(f"Start timestamp cannot be negative ({start:.3f}s).")
    if end < 0.0:
        raise SubtitleValidationError(f"End timestamp cannot be negative ({end:.3f}s).")
    if end <= start:
        raise SubtitleValidationError(
            f"End timestamp ({end:.3f}s) must be greater than start timestamp ({start:.3f}s)."
        )
    return start, end


def resolve_source_id(seg: Segment) -> int:
    """Return preserved original segment ID (falling back to current `index`)."""
    return seg.source_segment_id if seg.source_segment_id is not None else seg.index


def segments_to_vtt(segments: list[Segment], prefer_khmer: bool = True) -> str:
    """Serialize timed subtitle cues to UTF-8 WebVTT format."""
    lines: list[str] = ["WEBVTT", ""]
    for pos, seg in enumerate(segments, start=1):
        start_s = format_vtt_timestamp(max(0.0, seg.start_seconds))
        end_s = format_vtt_timestamp(max(seg.end_seconds, seg.start_seconds + 0.01))
        if prefer_khmer and seg.khmer_text.strip():
            text = normalize_khmer_unicode(seg.khmer_text).strip()
        else:
            text = normalize_khmer_unicode(seg.original_text or seg.khmer_text).strip()
        lines.append(str(pos))
        lines.append(f"{start_s} --> {end_s}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines)


def parse_vtt_text(content: str, *, as_khmer: bool = True) -> list[Segment]:
    """Parse UTF-8 WebVTT subtitle content into validated Segment cues."""
    normalized = normalize_khmer_unicode(content).lstrip("\ufeff").strip()
    if not normalized or not normalized.upper().startswith("WEBVTT"):
        raise SubtitleValidationError("Invalid WebVTT file: missing 'WEBVTT' header.")

    raw_blocks = re.split(r"\n\s*\n", normalized)
    segments: list[Segment] = []

    for block in raw_blocks[1:]:
        lines = [ln for ln in block.split("\n") if ln.strip() != ""]
        if not lines:
            continue
        head_upper = lines[0].strip().upper()
        if head_upper.startswith("NOTE") or head_upper.startswith("STYLE") or head_upper.startswith("REGION"):
            continue

        time_idx = 0
        if "-->" not in lines[0] and len(lines) > 1 and "-->" in lines[1]:
            time_idx = 1

        m = _VTT_CUE_TIME_RE.match(lines[time_idx])
        if not m:
            continue

        sh, sm, ss, sms, eh, em, es, ems = m.groups()
        start_sec = (int(sh[:-1]) * 3600.0 if sh else 0.0) + int(sm) * 60.0 + int(ss) + int(sms) / 1000.0
        end_sec = (int(eh[:-1]) * 3600.0 if eh else 0.0) + int(em) * 60.0 + int(es) + int(ems) / 1000.0
        start_sec, end_sec = validate_time_range(start_sec, max(end_sec, start_sec + 0.05))
        text = "\n".join(lines[time_idx + 1 :]).strip()

        idx = len(segments) + 1
        segments.append(
            Segment(
                index=idx,
                start_seconds=start_sec,
                end_seconds=end_sec,
                original_text="" if as_khmer else text,
                khmer_text=text if as_khmer else "",
                status=SegmentStatus.TRANSLATED if as_khmer and text else SegmentStatus.TRANSCRIBED,
                source_segment_id=idx,
            )
        )

    if not segments:
        raise SubtitleValidationError("No valid subtitle cues were found in the VTT file.")
    return segments


def segments_to_subtitle_json(
    segments: list[Segment],
    *,
    max_chars_per_line: int = DEFAULT_MAX_CHARS_PER_LINE,
) -> str:
    """Serialize internal subtitle JSON representation (UTF-8, preserving source IDs)."""
    payload: dict[str, Any] = {
        "format": "hakz_subtitles_v1",
        "encoding": "utf-8",
        "max_chars_per_line": int(max_chars_per_line),
        "cue_count": len(segments),
        "cues": [
            {
                "id": seg.index,
                "source_segment_id": resolve_source_id(seg),
                "start_seconds": round(max(0.0, float(seg.start_seconds)), 3),
                "end_seconds": round(max(float(seg.end_seconds), float(seg.start_seconds) + 0.01), 3),
                "original_text": normalize_khmer_unicode(seg.original_text),
                "khmer_text": normalize_khmer_unicode(seg.khmer_text),
                "status": seg.status.value,
            }
            for seg in segments
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def parse_subtitle_json_text(content: str) -> list[Segment]:
    """Parse internal subtitle JSON format into validated Segment objects."""
    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise SubtitleValidationError(f"Invalid subtitle JSON: {exc}") from exc

    cues_raw = data.get("cues") if isinstance(data, dict) else None
    if cues_raw is None and isinstance(data, dict):
        cues_raw = data.get("segments")
    if not isinstance(cues_raw, list) or not cues_raw:
        raise SubtitleValidationError("Subtitle JSON contains no cues.")

    segments: list[Segment] = []
    for pos, entry in enumerate(cues_raw, start=1):
        if not isinstance(entry, dict):
            continue
        start_s, end_s = validate_time_range(
            float(entry.get("start_seconds", 0.0)),
            float(entry.get("end_seconds", 0.0)),
        )
        cue_id = int(entry.get("id", pos))
        src_id_raw = entry.get("source_segment_id", cue_id)
        src_id = int(src_id_raw) if src_id_raw is not None else cue_id
        orig = normalize_khmer_unicode(str(entry.get("original_text", "") or ""))
        kh = normalize_khmer_unicode(str(entry.get("khmer_text", "") or ""))
        raw_status = str(entry.get("status", "") or "")
        status = next((s for s in SegmentStatus if s.value == raw_status), None)
        if status is None:
            status = SegmentStatus.TRANSLATED if kh.strip() else SegmentStatus.TRANSCRIBED
        segments.append(
            Segment(
                index=cue_id,
                start_seconds=start_s,
                end_seconds=end_s,
                original_text=orig,
                khmer_text=kh,
                status=status,
                source_segment_id=src_id,
            )
        )
    if not segments:
        raise SubtitleValidationError("Subtitle JSON contains no valid cues.")
    return segments


def export_subtitles_file(
    segments: list[Segment],
    output_path: str | Path,
    *,
    prefer_khmer: bool = True,
    max_chars_per_line: int = DEFAULT_MAX_CHARS_PER_LINE,
) -> Path:
    """Export subtitles as UTF-8 `.srt`, `.vtt`, or `.json` based on file extension."""
    if not segments:
        raise SubtitleValidationError("There are no subtitle cues to export.")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()

    if ext == ".vtt":
        text = segments_to_vtt(segments, prefer_khmer=prefer_khmer)
    elif ext == ".json":
        text = segments_to_subtitle_json(segments, max_chars_per_line=max_chars_per_line)
    else:
        text = segments_to_srt(segments, prefer_khmer=prefer_khmer)

    path.write_text(text, encoding="utf-8")
    return path


def import_subtitles_file(file_path: str | Path, *, as_khmer: bool = False) -> list[Segment]:
    """Import UTF-8 `.srt`, `.vtt`, or `.json` subtitle cues with validation."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Subtitle file not found: {file_path}")

    content = path.read_text(encoding="utf-8-sig")
    ext = path.suffix.lower()
    if ext == ".vtt":
        return parse_vtt_text(content, as_khmer=True)
    if ext == ".json":
        return parse_subtitle_json_text(content)

    parsed = parse_srt_text(content)
    out: list[Segment] = []
    for seg in parsed:
        validate_time_range(seg.start_seconds, max(seg.end_seconds, seg.start_seconds + 0.05))
        orig = normalize_khmer_unicode(seg.original_text)
        if as_khmer:
            out.append(
                replace(
                    seg,
                    original_text="",
                    khmer_text=orig,
                    status=SegmentStatus.TRANSLATED if orig.strip() else SegmentStatus.PENDING,
                    source_segment_id=resolve_source_id(seg),
                )
            )
        else:
            out.append(
                replace(
                    seg,
                    original_text=orig,
                    source_segment_id=resolve_source_id(seg),
                )
            )
    return out


def _renumber_preserving_source_ids(segments: list[Segment]) -> list[Segment]:
    """Keep display `index` contiguous (1..N) while strictly preserving `source_segment_id`."""
    out: list[Segment] = []
    for pos, seg in enumerate(segments, start=1):
        src_id = resolve_source_id(seg)
        out.append(replace(seg, index=pos, source_segment_id=src_id))
    return out


def add_subtitle_cue(
    segments: list[Segment],
    *,
    insert_after_row: int | None = None,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    original_text: str = "",
    khmer_text: str = "",
) -> list[Segment]:
    """Insert a new validated subtitle cue without mutating existing `source_segment_id`s."""
    items = [replace(s, source_segment_id=resolve_source_id(s)) for s in segments]

    if start_seconds is None or end_seconds is None:
        if insert_after_row is not None and 0 <= insert_after_row < len(items):
            anchor = items[insert_after_row]
            start = round(anchor.end_seconds, 3)
            end = round(anchor.end_seconds + 2.0, 3)
        elif items:
            start = round(items[-1].end_seconds, 3)
            end = round(items[-1].end_seconds + 2.0, 3)
        else:
            start, end = 0.0, 2.0
    else:
        start, end = validate_time_range(start_seconds, end_seconds)

    next_source_id = max((resolve_source_id(s) for s in items), default=0) + 1
    new_cue = Segment(
        index=len(items) + 1,
        start_seconds=start,
        end_seconds=end,
        original_text=normalize_khmer_unicode(original_text),
        khmer_text=normalize_khmer_unicode(khmer_text),
        status=SegmentStatus.TRANSLATED if khmer_text.strip() else SegmentStatus.PENDING,
        source_segment_id=next_source_id,
    )

    if insert_after_row is not None and 0 <= insert_after_row < len(items):
        items.insert(insert_after_row + 1, new_cue)
    else:
        items.append(new_cue)
    return _renumber_preserving_source_ids(items)


def delete_subtitle_cues(segments: list[Segment], row_indices: list[int]) -> list[Segment]:
    """Delete selected subtitle rows while preserving remaining `source_segment_id`s."""
    remove_set = set(row_indices)
    kept = [
        replace(seg, source_segment_id=resolve_source_id(seg))
        for pos, seg in enumerate(segments)
        if pos not in remove_set
    ]
    return _renumber_preserving_source_ids(kept)


def split_subtitle_cue(
    segments: list[Segment],
    row_index: int,
    *,
    split_ratio: float = 0.5,
) -> list[Segment]:
    """Split a cue in half (time + text along cluster/line boundaries), preserving source ID."""
    if row_index < 0 or row_index >= len(segments):
        raise SubtitleValidationError("Select a subtitle row to split.")

    seg = segments[row_index]
    start, end = validate_time_range(seg.start_seconds, seg.end_seconds)
    dur = end - start
    if dur < MIN_CUE_DURATION_SECONDS * 2:
        raise SubtitleValidationError(
            f"Cue #{seg.index} is too short ({dur:.2f}s) to split."
        )

    ratio = max(0.2, min(0.8, float(split_ratio)))
    mid = round(start + dur * ratio, 3)
    src_id = resolve_source_id(seg)

    def _split_text(raw: str) -> tuple[str, str]:
        norm = normalize_khmer_unicode(raw).strip()
        if not norm:
            return "", ""
        if "\n" in norm:
            lines = [ln.strip() for ln in norm.split("\n") if ln.strip()]
            if len(lines) >= 2:
                half = len(lines) // 2
                return "\n".join(lines[:half]), "\n".join(lines[half:])
        clusters = split_khmer_clusters(norm)
        if len(clusters) < 2:
            return norm, norm
        target = max(1, len(clusters) // 2)
        # Prefer splitting on nearby whitespace/ZWSP within +/-25% of midpoint
        best = target
        window = max(2, len(clusters) // 4)
        for offset in range(window + 1):
            for probe in (target + offset, target - offset):
                if 0 < probe < len(clusters) and clusters[probe] in (" ", "\u200b", "។", ",", "."):
                    best = probe + (0 if clusters[probe] in (" ", "\u200b") else 1)
                    break
            else:
                continue
            break
        first = "".join(clusters[:best]).strip()
        second = "".join(clusters[best:]).strip()
        return first or norm, second or norm

    orig1, orig2 = _split_text(seg.original_text)
    kh1, kh2 = _split_text(seg.khmer_text)

    first_cue = replace(
        seg,
        start_seconds=start,
        end_seconds=mid,
        original_text=orig1,
        khmer_text=kh1,
        source_segment_id=src_id,
    )
    second_cue = replace(
        seg,
        start_seconds=mid,
        end_seconds=end,
        original_text=orig2,
        khmer_text=kh2,
        audio_path="",
        raw_audio_duration=0.0,
        fitted_audio_duration=0.0,
        speed_factor=1.0,
        source_segment_id=src_id,
    )

    items = [replace(s, source_segment_id=resolve_source_id(s)) for s in segments]
    items[row_index : row_index + 1] = [first_cue, second_cue]
    return _renumber_preserving_source_ids(items)


def merge_subtitle_cues(segments: list[Segment], row_indices: list[int]) -> list[Segment]:
    """Merge 2 or more consecutive subtitle cues into one valid cue preserving source ID."""
    ordered = sorted(set(row_indices))
    if len(ordered) < 2:
        raise SubtitleValidationError("Select at least 2 subtitle rows to merge.")
    if ordered[-1] - ordered[0] + 1 != len(ordered):
        raise SubtitleValidationError("Merged subtitle cues must be consecutive rows.")
    if ordered[0] < 0 or ordered[-1] >= len(segments):
        raise SubtitleValidationError("Selected subtitle rows out of range.")

    group = [segments[i] for i in ordered]
    start = min(s.start_seconds for s in group)
    end = max(s.end_seconds for s in group)
    start, end = validate_time_range(start, end)

    orig_joined = "\n".join(
        normalize_khmer_unicode(s.original_text).strip()
        for s in group
        if s.original_text.strip()
    )
    kh_joined = "\n".join(
        normalize_khmer_unicode(s.khmer_text).strip()
        for s in group
        if s.khmer_text.strip()
    )
    primary = group[0]
    merged_cue = replace(
        primary,
        start_seconds=start,
        end_seconds=end,
        original_text=orig_joined,
        khmer_text=kh_joined,
        audio_path="",
        raw_audio_duration=0.0,
        fitted_audio_duration=0.0,
        speed_factor=1.0,
        status=SegmentStatus.TRANSLATED if kh_joined else primary.status,
        source_segment_id=resolve_source_id(primary),
    )

    items = [replace(s, source_segment_id=resolve_source_id(s)) for s in segments]
    items[ordered[0] : ordered[-1] + 1] = [merged_cue]
    return _renumber_preserving_source_ids(items)


def shift_subtitle_sync(
    segments: list[Segment],
    offset_seconds: float,
    row_indices: list[int] | None = None,
) -> list[Segment]:
    """Shift subtitle timestamps for manual synchronization while blocking negative times."""
    delta = float(offset_seconds)
    if abs(delta) < 1e-6:
        return list(segments)

    target_rows = set(row_indices) if row_indices else set(range(len(segments)))
    updated: list[Segment] = []
    for pos, seg in enumerate(segments):
        if pos not in target_rows:
            updated.append(replace(seg, source_segment_id=resolve_source_id(seg)))
            continue
        new_start = round(seg.start_seconds + delta, 3)
        new_end = round(seg.end_seconds + delta, 3)
        validate_time_range(new_start, new_end)
        updated.append(
            replace(
                seg,
                start_seconds=new_start,
                end_seconds=new_end,
                source_segment_id=resolve_source_id(seg),
            )
        )
    return updated


def apply_auto_wrap_to_segments(
    segments: list[Segment],
    *,
    max_chars_per_line: int = DEFAULT_MAX_CHARS_PER_LINE,
    max_lines: int = 0,
    target: str = "khmer",
) -> list[Segment]:
    """Wrap subtitle text cleanly across all cues while preserving IDs and timestamps."""
    wrapped: list[Segment] = []
    for seg in segments:
        new_kh = (
            wrap_subtitle_text(seg.khmer_text, max_chars_per_line=max_chars_per_line, max_lines=max_lines)
            if target in ("khmer", "both") and seg.khmer_text.strip()
            else normalize_khmer_unicode(seg.khmer_text)
        )
        new_orig = (
            wrap_subtitle_text(seg.original_text, max_chars_per_line=max_chars_per_line, max_lines=max_lines)
            if target in ("original", "both") and seg.original_text.strip()
            else normalize_khmer_unicode(seg.original_text)
        )
        wrapped.append(
            replace(
                seg,
                original_text=new_orig,
                khmer_text=new_kh,
                source_segment_id=resolve_source_id(seg),
            )
        )
    return wrapped


def active_subtitle_at(
    segments: list[Segment],
    position_seconds: float,
    *,
    prefer_khmer: bool = True,
) -> Segment | None:
    """Return the active cue matching `position_seconds` for live subtitle preview."""
    pos = float(position_seconds)
    for seg in segments:
        if seg.start_seconds <= pos <= seg.end_seconds:
            text = (
                seg.khmer_text.strip()
                if prefer_khmer and seg.khmer_text.strip()
                else seg.original_text.strip()
            )
            if text:
                return seg
    return None
