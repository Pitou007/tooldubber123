"""Tests for Khmer subtitle editor backend: SRT/VTT/JSON, Khmer Unicode wrapping, split/merge & sync."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.models import Segment, SegmentStatus
from services.subtitles import (
    SubtitleValidationError,
    active_subtitle_at,
    add_subtitle_cue,
    apply_auto_wrap_to_segments,
    count_display_chars,
    delete_subtitle_cues,
    export_subtitles_file,
    import_subtitles_file,
    merge_subtitle_cues,
    parse_timestamp,
    shift_subtitle_sync,
    split_khmer_clusters,
    split_subtitle_cue,
    validate_time_range,
    wrap_subtitle_text,
)


def test_khmer_unicode_cluster_wrapping_never_breaks_coeng() -> None:
    # "ខ្ញុំចង់ទៅសាលារៀន" has coeng clusters (ខ្ញុំ = ខ+្+ញ+ុ+ំ) that must never split mid-cluster
    phrase = "ខ្ញុំចង់ទៅសាលារៀននៅពេលព្រឹកនេះជាមួយមិត្តភក្តិទាំងអស់គ្នា"
    clusters = split_khmer_clusters(phrase)
    # Every cluster stays intact without leading orphan coeng or vowel diacritics
    for cl in clusters:
        assert not cl.startswith("\u17d2")
        assert not (0x17B6 <= ord(cl[0]) <= 0x17D3)

    wrapped = wrap_subtitle_text(phrase, max_chars_per_line=12)
    lines = wrapped.split("\n")
    assert len(lines) >= 2
    for ln in lines:
        assert count_display_chars(ln) <= 12
        # Verify no line starts with orphaned coeng or vowel sign
        assert not ln.startswith("\u17d2")
        assert not (0x17B6 <= ord(ln[0]) <= 0x17D3)


def test_timestamp_parsing_and_negative_duration_protection() -> None:
    assert parse_timestamp("00:01:02,500") == pytest.approx(62.5)
    assert parse_timestamp("01:02.250") == pytest.approx(62.25)
    assert parse_timestamp("15.75") == pytest.approx(15.75)

    with pytest.raises(SubtitleValidationError):
        parse_timestamp("-2.0")
    with pytest.raises(SubtitleValidationError):
        parse_timestamp("00:75:00,000")
    with pytest.raises(SubtitleValidationError):
        parse_timestamp("not-a-time")

    with pytest.raises(SubtitleValidationError, match="negative"):
        validate_time_range(-0.5, 2.0)
    with pytest.raises(SubtitleValidationError, match="greater than start"):
        validate_time_range(3.0, 2.5)
    with pytest.raises(SubtitleValidationError, match="greater than start"):
        validate_time_range(3.0, 3.0)


def test_srt_vtt_and_json_roundtrip_utf8_khmer(tmp_path: Path) -> None:
    segs = [
        Segment(
            index=1,
            start_seconds=0.5,
            end_seconds=2.5,
            original_text="你好，朋友！",
            khmer_text="សួស្តី មិត្តភក្តិ!",
            status=SegmentStatus.TRANSLATED,
            source_segment_id=10,
        ),
        Segment(
            index=2,
            start_seconds=3.0,
            end_seconds=5.2,
            original_text="快点走吧。",
            khmer_text="តោះ ទៅឱ្យលឿនឡើង។",
            status=SegmentStatus.TRANSLATED,
            source_segment_id=11,
        ),
    ]

    srt_p = export_subtitles_file(segs, tmp_path / "kh.srt", prefer_khmer=True)
    vtt_p = export_subtitles_file(segs, tmp_path / "kh.vtt", prefer_khmer=True)
    json_p = export_subtitles_file(segs, tmp_path / "kh.json", prefer_khmer=True, max_chars_per_line=36)

    vtt_text = vtt_p.read_text(encoding="utf-8")
    assert vtt_text.startswith("WEBVTT")
    assert "00:00:00.500 --> 00:00:02.500" in vtt_text
    assert "សួស្តី មិត្តភក្តិ!" in vtt_text

    re_vtt = import_subtitles_file(vtt_p)
    assert len(re_vtt) == 2
    assert re_vtt[0].khmer_text == "សួស្តី មិត្តភក្តិ!"

    raw_json = json.loads(json_p.read_text(encoding="utf-8"))
    assert raw_json["encoding"] == "utf-8"
    assert raw_json["cues"][0]["source_segment_id"] == 10
    re_json = import_subtitles_file(json_p)
    assert re_json[0].source_segment_id == 10
    assert re_json[1].original_text == "快点走吧。"

    re_srt = import_subtitles_file(srt_p, as_khmer=True)
    assert len(re_srt) == 2
    assert re_srt[1].khmer_text == "តោះ ទៅឱ្យលឿនឡើង។"


def test_cue_add_delete_split_merge_preserve_source_ids_and_sync() -> None:
    initial = [
        Segment(
            index=1,
            start_seconds=1.0,
            end_seconds=4.0,
            original_text="第一句 谢谢大家",
            khmer_text="សួស្តីអ្នកទាំងអស់គ្នា អរគុណច្រើន",
            status=SegmentStatus.TRANSLATED,
            source_segment_id=101,
        ),
        Segment(
            index=2,
            start_seconds=4.5,
            end_seconds=6.5,
            original_text="第二句",
            khmer_text="តោះចាប់ផ្តើម",
            status=SegmentStatus.TRANSLATED,
            source_segment_id=102,
        ),
    ]

    # Split row 0 -> preserves source_segment_id=101 on both halves!
    after_split = split_subtitle_cue(initial, 0)
    assert len(after_split) == 3
    assert [s.index for s in after_split] == [1, 2, 3]
    assert after_split[0].source_segment_id == 101
    assert after_split[1].source_segment_id == 101
    assert after_split[2].source_segment_id == 102
    assert after_split[0].end_seconds == pytest.approx(2.5)
    assert after_split[1].start_seconds == pytest.approx(2.5)

    # Merge rows 0 and 1 back together -> single cue keeping source_segment_id=101
    after_merge = merge_subtitle_cues(after_split, [0, 1])
    assert len(after_merge) == 2
    assert after_merge[0].source_segment_id == 101
    assert after_merge[0].start_seconds == pytest.approx(1.0)
    assert after_merge[0].end_seconds == pytest.approx(4.0)

    # Add & Delete preserve remaining cues' source_segment_ids
    after_add = add_subtitle_cue(after_merge, insert_after_row=0, khmer_text="បន្ថែមថ្មី")
    assert len(after_add) == 3
    assert after_add[2].source_segment_id == 102

    after_del = delete_subtitle_cues(after_add, [1])
    assert len(after_del) == 2
    assert [s.source_segment_id for s in after_del] == [101, 102]

    # Manual timestamp sync + negative timestamp block
    shifted = shift_subtitle_sync(after_del, +1.5)
    assert shifted[0].start_seconds == pytest.approx(2.5)
    with pytest.raises(SubtitleValidationError, match="negative"):
        shift_subtitle_sync(after_del, -2.0)

    # Auto-wrap + active cue preview lookup
    wrapped = apply_auto_wrap_to_segments(shifted, max_chars_per_line=15)
    assert "\n" in wrapped[0].khmer_text
    cue = active_subtitle_at(wrapped, 3.0)
    assert cue is not None
    assert cue.source_segment_id == 101
