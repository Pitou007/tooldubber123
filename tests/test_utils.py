"""Unit tests for time formatting, SRT, FFmpeg extraction, and transcriber."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import wave
from array import array
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from core.dubber import assemble_dub_audio_track, export_dubbed_mp4
from core.models import Segment, SegmentStatus, VideoInfo
from core.transcriber import (
    TranscriptionConfig,
    resolve_whisper_language,
    resolve_whisper_runtime,
    transcribe_wav_audio,
)
from infrastructure.hardware import HardwareProfile
from core.translator import (
    DEFAULT_PROMPT_PATH,
    TranslationError,
    chunk_segments,
    load_translation_prompt,
    translate_segments,
)
from core.tts import (
    fit_audio_to_segment,
    generate_tts_for_segments,
    resolve_voice_id,
    voices_for_provider,
)
from utils.config_helper import load_local_settings, save_local_settings
from utils.ffmpeg_helper import (
    SUPPORTED_VIDEO_EXTENSIONS,
    check_ffmpeg_tools,
    extract_audio_to_wav,
    generate_video_thumbnail,
    probe_video_metadata,
    validate_video_file,
)
from utils.temp_manager import ProjectTempManager
from utils.transcript_export import (
    export_transcript_json,
    export_transcript_srt,
    export_transcript_txt,
    filter_segments,
)
from utils.srt_helper import (
    export_srt_file,
    format_srt_timestamp,
    import_srt_file,
    parse_srt_text,
)
from utils.time_utils import format_file_size, format_timestamp, parse_frame_rate


def test_format_timestamp_with_and_without_millis() -> None:
    assert format_timestamp(0.0) == "00:00:00.000"
    assert format_timestamp(65.25) == "00:01:05.250"
    assert format_timestamp(3661.5, include_millis=False) == "01:01:01"
    assert format_timestamp(75.0, include_millis=False) == "01:15"
    assert format_timestamp(-5.0, include_millis=False) == "00:00"


def test_format_file_size() -> None:
    assert format_file_size(0) == "0 B"
    assert format_file_size(512) == "512 B"
    assert format_file_size(2048) == "2.0 KB"
    assert format_file_size(5 * 1024 * 1024) == "5.0 MB"


def test_parse_frame_rate() -> None:
    assert parse_frame_rate("30000/1001") == 29.97
    assert parse_frame_rate("24/1") == 24.0
    assert parse_frame_rate("60") == 60.0
    assert parse_frame_rate("0/0") == 0.0
    assert parse_frame_rate(None) == 0.0


def test_video_info_resolution_label() -> None:
    info = VideoInfo(file_path="sample.mp4", file_name="sample.mp4", width=1920, height=1080)
    assert info.resolution_label == "1920 x 1080"
    empty = VideoInfo(file_path="sample.mp4", file_name="sample.mp4")
    assert empty.resolution_label == "Unknown"


def test_segment_defaults() -> None:
    seg = Segment(index=1, start_seconds=0.0, end_seconds=2.5)
    assert seg.status == SegmentStatus.PENDING


def test_probe_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        probe_video_metadata("non_existent_video_file.mp4")


def test_check_ffmpeg_tools_returns_tuple() -> None:
    available, version_line, _ffprobe_path = check_ffmpeg_tools()
    assert isinstance(available, bool)
    assert isinstance(version_line, str)


def test_srt_roundtrip_and_validation(tmp_path: Path) -> None:
    assert format_srt_timestamp(3661.25) == "01:01:01,250"
    segments = [
        Segment(index=1, start_seconds=0.5, end_seconds=2.75, original_text="Hello world."),
        Segment(
            index=2,
            start_seconds=3.0,
            end_seconds=5.5,
            original_text="Line one\nLine two",
        ),
    ]
    srt_path = tmp_path / "test.srt"
    export_srt_file(segments, str(srt_path))

    imported = import_srt_file(str(srt_path))
    assert len(imported) == 2
    assert imported[0].start_seconds == 0.5
    assert imported[0].end_seconds == 2.75
    assert imported[0].original_text == "Hello world."
    assert imported[0].status == SegmentStatus.TRANSCRIBED
    assert imported[1].original_text == "Line one\nLine two"

    with pytest.raises(ValueError):
        parse_srt_text("   ")
    with pytest.raises(ValueError):
        parse_srt_text("not an srt file")


def test_extract_audio_to_wav_16k_mono(tmp_path: Path) -> None:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        pytest.skip("FFmpeg not available on PATH.")

    sample_mp4 = tmp_path / "with_audio.mp4"
    subprocess.run(
        [
            ffmpeg_path,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:d=1",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=stereo",
            "-shortest",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(sample_mp4),
        ],
        check=True,
        capture_output=True,
    )

    wav_path = tmp_path / "out.wav"
    result_path = extract_audio_to_wav(str(sample_mp4), str(wav_path))
    assert Path(result_path).is_file()

    with wave.open(result_path, "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2


def test_extract_audio_errors_missing_ffmpeg_and_no_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dummy_video = tmp_path / "dummy.mp4"
    dummy_video.write_bytes(b"fake")

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="FFmpeg is missing"):
        extract_audio_to_wav(str(dummy_video), str(tmp_path / "out.wav"))


def test_extract_audio_error_when_video_has_no_audio_track(tmp_path: Path) -> None:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        pytest.skip("FFmpeg not available on PATH.")

    silent_mp4 = tmp_path / "silent.mp4"
    subprocess.run(
        [
            ffmpeg_path,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:d=1",
            "-an",
            "-c:v",
            "libx264",
            str(silent_mp4),
        ],
        check=True,
        capture_output=True,
    )

    with pytest.raises(RuntimeError, match="No audio track"):
        extract_audio_to_wav(str(silent_mp4), str(tmp_path / "out.wav"))


def test_transcribe_wav_audio_with_mock_model(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_whisper_language("Auto Detect") is None
    assert resolve_whisper_language("English") == "en"

    class FakeModel:
        def transcribe(self, wav_path: str, language=None, vad_filter: bool = True):
            assert wav_path == "audio.wav"
            assert language is None
            assert vad_filter is True
            segs = [
                SimpleNamespace(start=0.0, end=2.5, text=" Hello world. "),
                SimpleNamespace(start=2.5, end=5.0, text="   "),
                SimpleNamespace(start=5.0, end=10.0, text="Testing Phase two."),
            ]
            info = SimpleNamespace(
                language="en", language_probability=0.97, duration=10.0
            )
            return iter(segs), info

    monkeypatch.setattr(
        "core.transcriber._load_whisper_model", lambda *_args, **_kwargs: FakeModel()
    )

    progress_values: list[float] = []
    streamed: list[Segment] = []
    result = transcribe_wav_audio(
        wav_path="audio.wav",
        model_size="small",
        language_label="Auto Detect",
        on_segment=streamed.append,
        on_progress=progress_values.append,
    )

    assert result.detected_language == "en"
    assert len(result.segments) == 2
    assert len(streamed) == 2
    assert result.segments[0].original_text == "Hello world."
    assert result.segments[0].status == SegmentStatus.TRANSCRIBED
    assert result.segments[1].index == 2
    assert progress_values == [0.25, 1.0]


def test_transcribe_wav_audio_loads_real_wav_as_ndarray_bypassing_pyav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    real_wav = tmp_path / "extracted_16k.wav"
    _write_test_tone_wav(real_wav, duration_sec=0.5, sample_rate=16000)

    seen_inputs: list[object] = []

    class FakeModel:
        def transcribe(self, audio_input, language=None, vad_filter: bool = True):
            seen_inputs.append(audio_input)
            return iter([]), SimpleNamespace(
                language="en", language_probability=0.95, duration=0.5
            )

    monkeypatch.setattr(
        "core.transcriber._load_whisper_model", lambda *_args, **_kwargs: FakeModel()
    )

    transcribe_wav_audio(str(real_wav))
    assert len(seen_inputs) == 1
    assert isinstance(seen_inputs[0], np.ndarray)
    assert seen_inputs[0].dtype == np.float32
    assert seen_inputs[0].shape == (8000,)


def test_transcribe_wav_audio_falls_back_to_cpu_on_cublas_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[bool] = []

    class BrokenCudaModel:
        def transcribe(self, _audio, language=None, vad_filter: bool = True):
            def _boom():
                raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
                yield  # pragma: no cover

            return _boom(), SimpleNamespace(language="en", language_probability=0.9, duration=1.0)

    class CpuModel:
        def transcribe(self, _audio, language=None, vad_filter: bool = True):
            segs = [SimpleNamespace(start=0.0, end=1.0, text="Fallback ok.")]
            return iter(segs), SimpleNamespace(language="en", language_probability=0.98, duration=1.0)

    def fake_loader(_size, on_log=None, force_cpu: bool = False):
        calls.append(force_cpu)
        return CpuModel() if force_cpu else BrokenCudaModel()

    monkeypatch.setattr("core.transcriber._load_whisper_model", fake_loader)
    logs: list[tuple[str, str]] = []
    result = transcribe_wav_audio(
        "missing_mock.wav",
        allow_cpu_fallback=True,
        on_log=lambda l, m: logs.append((l, m)),
    )

    assert calls == [False, True]
    assert len(result.segments) == 1
    assert result.segments[0].original_text == "Fallback ok."
    assert any(lvl == "WARN" and "cublas64_12.dll" in msg for lvl, msg in logs)


def test_local_config_roundtrip(tmp_path: Path) -> None:
    cfg = tmp_path / "nested" / "settings.json"
    assert load_local_settings(cfg) == {}

    save_local_settings({"gemini_api_key": "secret-123", "gemini_model": "gemini-3.8-flash"}, cfg)
    save_local_settings({"gemini_model": "gemini-2.5-flash"}, cfg)

    loaded = load_local_settings(cfg)
    assert loaded["gemini_api_key"] == "secret-123"
    assert loaded["gemini_model"] == "gemini-2.5-flash"


def test_load_translation_prompt_file_and_errors(tmp_path: Path) -> None:
    assert DEFAULT_PROMPT_PATH.is_file()
    prompt_text = load_translation_prompt()
    assert "natural" in prompt_text.lower()
    assert "khmer" in prompt_text.lower()
    assert "merge" in prompt_text.lower()

    custom_prompt = tmp_path / "custom.txt"
    custom_prompt.write_text("Custom Khmer prompt.", encoding="utf-8")
    assert load_translation_prompt(custom_prompt) == "Custom Khmer prompt."

    empty_prompt = tmp_path / "empty.txt"
    empty_prompt.write_text("   \n", encoding="utf-8")
    with pytest.raises(TranslationError, match="empty"):
        load_translation_prompt(empty_prompt)

    with pytest.raises(TranslationError, match="not found"):
        load_translation_prompt(tmp_path / "missing.txt")


def test_translate_segments_batches_preserves_numbering_and_retries(tmp_path: Path) -> None:
    prompt_file = tmp_path / "translate.txt"
    prompt_file.write_text("Translate naturally into short spoken Khmer.", encoding="utf-8")

    segments = [
        Segment(index=1, start_seconds=0.0, end_seconds=2.0, original_text="Hey there!", status=SegmentStatus.TRANSCRIBED),
        Segment(index=2, start_seconds=2.1, end_seconds=4.5, original_text="How is it going?", status=SegmentStatus.TRANSCRIBED),
        Segment(index=3, start_seconds=4.6, end_seconds=6.8, original_text="Let us get started.", status=SegmentStatus.TRANSCRIBED),
    ]
    assert len(chunk_segments(segments, batch_size=2)) == 2

    call_count = 0
    seen_system_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        assert request.headers.get("x-goog-api-key") == "test-api-key"
        assert "test-api-key" not in str(request.url)

        body = json.loads(request.content.decode("utf-8"))
        seen_system_prompts.append(body["systemInstruction"]["parts"][0]["text"])
        user_text = body["contents"][0]["parts"][0]["text"]

        # Fail the very first request with 429 to verify retry logic
        if call_count == 1:
            return httpx.Response(
                429,
                json={"error": {"message": "Rate limit hit", "status": "RESOURCE_EXHAUSTED"}},
                headers={"Retry-After": "1"},
            )

        # Return exact IDs requested in this batch
        if '"id": 1' in user_text:
            payload = [
                {"id": 1, "khmer": "សួស្តី!"},
                {"id": 2, "khmer": "សុខសប្បាយទេ?"},
            ]
        else:
            payload = [{"id": 3, "khmer": "តោះ ចាប់ផ្តើម!"}]

        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"thought": True, "text": "internal reasoning"},
                                {"text": json.dumps(payload, ensure_ascii=False)},
                            ]
                        }
                    }
                ]
            },
        )

    logs: list[tuple[str, str]] = []
    batches_emitted: list[list[Segment]] = []
    sleeps: list[float] = []

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = translate_segments(
            segments=segments,
            api_key="test-api-key",
            model="gemini-3.8-flash",
            source_language="English",
            prompt_path=prompt_file,
            batch_size=2,
            max_retries=2,
            on_batch_updated=batches_emitted.append,
            on_log=lambda lvl, msg: logs.append((lvl, msg)),
            http_client=client,
            sleep_fn=sleeps.append,
        )

    assert call_count == 3  # 1 failed + 1 retry for batch 1 + 1 for batch 2
    assert sleeps == [1.0]
    assert result.translated_count == 3
    assert result.failed_count == 0
    assert [s.index for s in result.segments] == [1, 2, 3]
    assert [s.khmer_text for s in result.segments] == [
        "សួស្តី!",
        "សុខសប្បាយទេ?",
        "តោះ ចាប់ផ្តើម!",
    ]
    assert all(s.status == SegmentStatus.TRANSLATED for s in result.segments)
    assert len(batches_emitted) == 2
    assert all(p == "Translate naturally into short spoken Khmer." for p in seen_system_prompts)
    assert any(lvl == "WARN" and "Retrying" in msg for lvl, msg in logs)


def test_translate_segments_retries_on_dropped_line_and_logs_failures(tmp_path: Path) -> None:
    prompt_file = tmp_path / "translate.txt"
    prompt_file.write_text("Prompt", encoding="utf-8")

    segments = [
        Segment(index=1, start_seconds=0.0, end_seconds=2.0, original_text="One"),
        Segment(index=2, start_seconds=2.0, end_seconds=4.0, original_text="Two"),
    ]

    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        # Simulate Gemini merging/dropping id 2 every time
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": json.dumps([{"id": 1, "khmer": "មួយ"}])}]
                        }
                    }
                ]
            },
        )

    logs: list[tuple[str, str]] = []
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = translate_segments(
            segments=segments,
            api_key="test-key",
            prompt_path=prompt_file,
            batch_size=2,
            max_retries=1,
            on_log=lambda lvl, msg: logs.append((lvl, msg)),
            http_client=client,
            sleep_fn=lambda _s: None,
        )

    assert attempts == 2
    assert result.translated_count == 0
    assert result.failed_count == 2
    assert all(s.status == SegmentStatus.ERROR for s in result.segments)
    assert any(lvl == "ERROR" and "missing id(s) [2]" in msg for lvl, msg in logs)


def test_translate_segments_fails_fast_on_auth_error(tmp_path: Path) -> None:
    prompt_file = tmp_path / "translate.txt"
    prompt_file.write_text("Prompt", encoding="utf-8")

    segments = [
        Segment(index=1, start_seconds=0.0, end_seconds=1.5, original_text="Hi"),
        Segment(index=2, start_seconds=1.5, end_seconds=3.0, original_text="Bye"),
    ]

    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            401,
            json={"error": {"message": "API key not valid.", "status": "UNAUTHENTICATED"}},
        )

    logs: list[tuple[str, str]] = []
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = translate_segments(
            segments=segments,
            api_key="bad-key",
            prompt_path=prompt_file,
            batch_size=1,
            max_retries=3,
            on_log=lambda lvl, msg: logs.append((lvl, msg)),
            http_client=client,
            sleep_fn=lambda _s: None,
        )

    assert calls == 1  # Fail fast without retrying batch 1 or calling batch 2
    assert result.failed_count == 2
    assert all(s.status == SegmentStatus.ERROR for s in result.segments)
    assert any(lvl == "ERROR" and "API key not valid" in msg for lvl, msg in logs)


def test_translate_segments_falls_back_on_503_overload(tmp_path: Path) -> None:
    prompt_file = tmp_path / "translate.txt"
    prompt_file.write_text("Prompt", encoding="utf-8")

    segments = [
        Segment(index=1, start_seconds=0.0, end_seconds=1.5, original_text="Hello"),
        Segment(index=2, start_seconds=1.5, end_seconds=3.0, original_text="World"),
    ]

    requested_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        model_name = url.split("/models/", 1)[1].split(":", 1)[0]
        requested_models.append(model_name)

        if model_name == "gemini-3.8-flash":
            return httpx.Response(
                503,
                json={"error": {"message": "High demand.", "status": "UNAVAILABLE"}},
            )

        user_text = json.loads(request.content.decode("utf-8"))["contents"][0]["parts"][0]["text"]
        seg_id = 1 if '"id": 1' in user_text else 2
        khmer = "សួស្តី" if seg_id == 1 else "ពិភពលោក"
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": json.dumps([{"id": seg_id, "khmer": khmer}])}]
                        }
                    }
                ]
            },
        )

    logs: list[tuple[str, str]] = []
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = translate_segments(
            segments=segments,
            api_key="test-key",
            model="gemini-3.8-flash",
            prompt_path=prompt_file,
            batch_size=1,
            max_retries=1,
            on_log=lambda lvl, msg: logs.append((lvl, msg)),
            http_client=client,
            sleep_fn=lambda _s: None,
        )

    assert result.translated_count == 2
    assert result.failed_count == 0
    assert requested_models == [
        "gemini-3.8-flash",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.6-flash",
    ]
    assert any("Switched active Gemini translation model" in msg for _lvl, msg in logs)


def _write_test_tone_wav(
    path: Path, duration_sec: float, sample_rate: int = 24000, freq: float = 440.0
) -> None:
    frames = max(1, int(round(duration_sec * sample_rate)))
    pcm = array(
        "h",
        [int(12000 * math.sin(2.0 * math.pi * freq * i / sample_rate)) for i in range(frames)],
    )
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def test_tts_provider_voice_helpers_and_duration_fitting(tmp_path: Path) -> None:
    assert resolve_voice_id("km-KH-PisethNeural (Male)") == "km-KH-PisethNeural"
    assert resolve_voice_id("Kore (Female)") == "Kore"
    assert "km-KH-SreymomNeural (Female)" in voices_for_provider("Edge TTS (Free)")
    assert "Kore (Female)" in voices_for_provider("Gemini TTS")

    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg not available on PATH.")

    # 1) Fits natively without speed-up -> OK
    short_raw = tmp_path / "short.wav"
    _write_test_tone_wav(short_raw, 1.0)
    raw_dur, fitted_dur, speed, status = fit_audio_to_segment(
        str(short_raw), str(tmp_path / "short_fitted.wav"), segment_duration=1.5
    )
    assert raw_dur == pytest.approx(1.0, abs=0.05)
    assert fitted_dur <= 1.5
    assert speed == 1.0
    assert status == SegmentStatus.OK

    # 2) Slightly too long (1.2x <= 1.3x) -> sped up to fit -> OK
    medium_raw = tmp_path / "medium.wav"
    _write_test_tone_wav(medium_raw, 2.4)
    _, fitted_dur, speed, status = fit_audio_to_segment(
        str(medium_raw), str(tmp_path / "medium_fitted.wav"), segment_duration=2.0
    )
    assert 1.15 <= speed <= 1.25
    assert fitted_dur <= 2.1
    assert status == SegmentStatus.OK

    # 3) Way too long (> 1.3x) -> capped at 1.3x and marked overflow
    long_raw = tmp_path / "long.wav"
    _write_test_tone_wav(long_raw, 3.4)
    _, fitted_dur, speed, status = fit_audio_to_segment(
        str(long_raw), str(tmp_path / "long_fitted.wav"), segment_duration=2.0
    )
    assert speed == 1.3
    assert fitted_dur > 2.0
    assert status == SegmentStatus.OVERFLOW


def test_generate_tts_for_segments_status_ok_overflow_and_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg not available on PATH.")

    def fake_synthesize_raw(
        text: str,
        output_dir: Path | str,
        file_stem: str,
        provider: str = "Edge TTS (Free)",
        voice_label: str = "km-KH-PisethNeural (Male)",
        gemini_api_key: str = "",
    ) -> str:
        raw_path = Path(output_dir) / f"{file_stem}_raw.wav"
        dur = 0.8 if text == "Short" else 3.2
        _write_test_tone_wav(raw_path, dur)
        return str(raw_path)

    monkeypatch.setattr("core.tts.synthesize_raw_tts", fake_synthesize_raw)

    segs = [
        Segment(index=1, start_seconds=0.0, end_seconds=1.5, khmer_text="Short"),
        Segment(index=2, start_seconds=1.5, end_seconds=3.0, khmer_text="Very long sentence"),
        Segment(index=3, start_seconds=3.0, end_seconds=4.0, khmer_text=""),
    ]
    result = generate_tts_for_segments(segs, tmp_path / "tts")

    assert result.ok_count == 1
    assert result.overflow_count == 1
    assert result.error_count == 1
    assert result.segments[0].status == SegmentStatus.OK
    assert Path(result.segments[0].audio_path).is_file()
    assert result.segments[1].status == SegmentStatus.OVERFLOW
    assert result.segments[1].speed_factor == 1.3
    assert result.segments[2].status == SegmentStatus.ERROR


def test_assemble_dub_track_and_export_dubbed_mp4(tmp_path: Path) -> None:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        pytest.skip("FFmpeg not available on PATH.")

    src_mp4 = tmp_path / "source.mp4"
    subprocess.run(
        [
            ffmpeg_path,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=navy:s=320x240:d=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:sample_rate=44100:duration=2",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )

    clip1 = tmp_path / "clip1.wav"
    _write_test_tone_wav(clip1, 0.5, sample_rate=44100, freq=660.0)

    segs = [
        Segment(
            index=1,
            start_seconds=0.5,
            end_seconds=1.5,
            original_text="Hello",
            khmer_text="សួស្តី",
            status=SegmentStatus.OK,
            audio_path=str(clip1),
        )
    ]

    dub_wav, mixed_count = assemble_dub_audio_track(segs, 2.0, str(tmp_path / "dub.wav"))
    assert mixed_count == 1
    assert Path(dub_wav).is_file()

    # Export with mixed audio (default)
    mixed_mp4 = tmp_path / "dubbed_mix.mp4"
    res_mix = export_dubbed_mp4(
        video_path=str(src_mp4),
        segments=segs,
        output_mp4_path=str(mixed_mp4),
        original_volume=15,
        dub_volume=100,
        mute_original=False,
        burn_subtitles=False,
    )
    assert Path(res_mix.output_path).is_file()
    assert not res_mix.muted_original
    assert not res_mix.burned_subtitles

    # Export with muted original audio + burned Khmer subtitles
    muted_sub_mp4 = tmp_path / "dubbed_muted_subs.mp4"
    res_sub = export_dubbed_mp4(
        video_path=str(src_mp4),
        segments=segs,
        output_mp4_path=str(muted_sub_mp4),
        original_volume=15,
        dub_volume=100,
        mute_original=True,
        burn_subtitles=True,
    )
    assert Path(res_sub.output_path).is_file()
    assert res_sub.muted_original
    assert res_sub.burned_subtitles


def test_video_validation_thumbnail_and_temp_manager(tmp_path: Path) -> None:
    assert {".mp4", ".mkv", ".mov", ".avi", ".webm"} <= SUPPORTED_VIDEO_EXTENSIONS

    empty_mp4 = tmp_path / "empty.mp4"
    empty_mp4.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        validate_video_file(str(empty_mp4))

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported video format"):
        validate_video_file(str(bad_ext))

    mgr = ProjectTempManager(tmp_path / "temp_root")
    thumb = mgr.thumbnail_path_for(str(bad_ext), project_id=7)
    wav = mgr.audio_wav_path_for(str(bad_ext), project_id=7)
    assert thumb.parent == wav.parent
    thumb.write_bytes(b"jpg")
    mgr.cleanup_project_temp(project_id=7)
    assert not thumb.exists()

    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        pytest.skip("FFmpeg not available on PATH.")

    sample_mkv = tmp_path / "clip.mkv"
    subprocess.run(
        [
            ffmpeg_path,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:d=1.5",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=stereo",
            "-shortest",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(sample_mkv),
        ],
        check=True,
        capture_output=True,
    )

    info = probe_video_metadata(str(sample_mkv))
    assert info.has_audio
    assert info.audio_channels == 2
    assert info.audio_sample_rate == 44100
    assert "44100 Hz" in info.audio_summary
    assert "fps" in info.fps_label

    thumb_out = tmp_path / "thumb.jpg"
    produced = generate_video_thumbnail(str(sample_mkv), str(thumb_out), timestamp_seconds=0.5)
    assert Path(produced).is_file()
    assert Path(produced).stat().st_size > 0

    # Cancellable audio extraction deletes partial file on cancel
    cancelled_wav = tmp_path / "cancelled.wav"
    with pytest.raises(RuntimeError, match="cancelled"):
        extract_audio_to_wav(
            str(sample_mkv),
            str(cancelled_wav),
            is_cancelled=lambda: True,
        )
    assert not cancelled_wav.exists()


def test_whisper_runtime_vram_check_and_large_v3_turbo_defaults(monkeypatch) -> None:
    cfg = TranscriptionConfig()
    assert cfg.model_size == "large-v3-turbo"
    assert cfg.batch_size == 4
    assert cfg.beam_size == 1
    assert cfg.cpu_threads == 4
    assert cfg.num_workers == 1
    assert cfg.vad_filter is True
    assert cfg.word_timestamps is True
    assert cfg.condition_on_previous_text is True

    with pytest.raises(ValueError, match="batch_size"):
        TranscriptionConfig(batch_size=3)

    monkeypatch.setattr(
        "core.transcriber._get_ctranslate2_cuda_info",
        lambda: (True, {"float16", "int8_float16", "int8"}),
    )

    hw_base = dict(
        os_name="Windows",
        os_version="11",
        python_version="3.11.9",
        cpu_name="13th Gen Intel Core i7",
        cpu_generation="13th Gen Intel Core i7",
        cpu_cores=14,
        cpu_threads=20,
        ram_total_gb=16.0,
        ctranslate2_cuda_devices=1,
        cudnn_available=True,
        cublas_available=True,
        cuda_ready=True,
    )
    hw_6gb = HardwareProfile(
        **hw_base,
        gpu_name="NVIDIA GeForce RTX 4050 Laptop GPU",
        gpu_vram_mb=6141,
    )
    plan_6gb = resolve_whisper_runtime("large-v3-turbo", hardware=hw_6gb)
    assert plan_6gb.device == "cuda"
    assert plan_6gb.compute_type == "float16"

    hw_2gb = HardwareProfile(
        **hw_base,
        gpu_name="Low VRAM GPU",
        gpu_vram_mb=2048,
    )
    plan_2gb = resolve_whisper_runtime("large-v3-turbo", hardware=hw_2gb)
    assert plan_2gb.device == "cuda"
    assert plan_2gb.compute_type == "int8_float16"

    hw_1gb = HardwareProfile(
        **hw_base,
        gpu_name="Tiny VRAM GPU",
        gpu_vram_mb=1024,
    )
    plan_1gb = resolve_whisper_runtime("large-v3-turbo", hardware=hw_1gb, allow_cpu_fallback=True)
    assert plan_1gb.device == "cpu"
    assert plan_1gb.compute_type == "int8"


def test_transcribe_oom_batch_size_stepdown_and_no_infinite_retry(monkeypatch) -> None:
    attempted_batches: list[int] = []

    class OomUntilBatch4Model:
        def transcribe(
            self,
            _audio,
            language=None,
            beam_size: int = 1,
            batch_size: int = 4,
            vad_filter: bool = True,
            word_timestamps: bool = True,
            condition_on_previous_text: bool = True,
        ):
            attempted_batches.append(batch_size)
            assert beam_size == 1
            assert vad_filter is True
            assert word_timestamps is True
            assert condition_on_previous_text is True
            if batch_size > 4:
                raise RuntimeError("CUDA out of memory while allocating workspace")
            seg = SimpleNamespace(
                start=0.0,
                end=1.4,
                text="你好，世界。",
                avg_logprob=-0.2,
                words=[
                    SimpleNamespace(word="你好", start=0.0, end=0.6, probability=0.96),
                    SimpleNamespace(word="世界", start=0.7, end=1.4, probability=0.94),
                ],
            )
            return iter([seg]), SimpleNamespace(language="zh", language_probability=0.97, duration=1.5)

    monkeypatch.setattr(
        "core.transcriber._load_whisper_model",
        lambda *_args, **_kwargs: OomUntilBatch4Model(),
    )
    logs: list[tuple[str, str]] = []
    res = transcribe_wav_audio(
        "mock_missing.wav",
        model_size="large-v3-turbo",
        language_label="Chinese",
        batch_size=8,
        on_log=lambda lvl, msg: logs.append((lvl, msg)),
    )
    assert attempted_batches == [8, 6, 4]
    assert res.final_batch_size == 4
    assert len(res.segments) == 1
    assert res.segments[0].confidence == pytest.approx(round(math.exp(-0.2), 3))
    assert len(res.segments[0].words) == 2
    assert any("batch_size=8" in msg and "reducing batch_size to 6" in msg for _, msg in logs)

    # Full OOM at batch_size=2 falls back once to CPU and never loops indefinitely
    cpu_attempted: list[tuple[bool, int]] = []

    class AlwaysOomGpuModel:
        def transcribe(self, _audio, batch_size: int = 4, **_kw):
            cpu_attempted.append((False, batch_size))
            raise RuntimeError("CUDA out of memory")

    class CpuOkModel:
        def transcribe(self, _audio, batch_size: int = 2, **_kw):
            cpu_attempted.append((True, batch_size))
            seg = SimpleNamespace(start=0.0, end=1.0, text="回退成功", avg_logprob=-0.1, words=[])
            return iter([seg]), SimpleNamespace(language="zh", language_probability=0.99, duration=1.0)

    monkeypatch.setattr(
        "core.transcriber._load_whisper_model",
        lambda _size, on_log=None, force_cpu=False, **_kw: (
            CpuOkModel() if force_cpu else AlwaysOomGpuModel()
        ),
    )
    fallback_res = transcribe_wav_audio("mock_missing.wav", batch_size=4, allow_cpu_fallback=True)
    assert cpu_attempted == [(False, 4), (False, 2), (True, 2)]
    assert fallback_res.segments[0].original_text == "回退成功"


def test_transcript_search_and_txt_json_srt_exports(tmp_path: Path) -> None:
    segs = [
        Segment(
            index=1,
            start_seconds=0.0,
            end_seconds=2.0,
            original_text="快跑！",
            khmer_text="រត់ទៅ!",
            confidence=0.92,
            words=[{"word": "快跑", "start": 0.1, "end": 1.8, "probability": 0.92}],
        ),
        Segment(
            index=2,
            start_seconds=2.5,
            end_seconds=4.0,
            original_text="不要回头。",
            khmer_text="កុំងាកក្រោយ។",
            confidence=0.88,
            words=[],
        ),
    ]
    assert len(filter_segments(segs, "快跑")) == 1
    assert len(filter_segments(segs, "2")) == 1
    assert len(filter_segments(segs, "")) == 2

    txt_p = export_transcript_txt(segs, tmp_path / "out.txt")
    json_p = export_transcript_json(segs, tmp_path / "out.json", detected_language="zh", duration_seconds=4.0)
    srt_p = export_transcript_srt(segs, tmp_path / "out.srt")

    assert "快跑！" in txt_p.read_text(encoding="utf-8")
    data = json.loads(json_p.read_text(encoding="utf-8"))
    assert data["language"] == "zh"
    assert data["segments"][0]["confidence"] == pytest.approx(0.92)
    assert data["segments"][0]["words"][0]["word"] == "快跑"
    assert "00:00:02,500 --> 00:00:04,000" in srt_p.read_text(encoding="utf-8")
