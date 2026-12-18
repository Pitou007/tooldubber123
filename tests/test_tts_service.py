"""Tests for provider-independent Khmer TTS architecture, verification, cache & timing."""

from __future__ import annotations

import math
import shutil
import wave
from array import array
from pathlib import Path

import pytest

from core.models import Segment, SegmentStatus
from database.repository import ProjectRepository
from services.tts import (
    KhmerVoiceSpec,
    SegmentAudioManager,
    TTSAudioCache,
    TTSProvider,
    TTSProviderCapabilities,
    TTSProviderConfig,
    TTSRawAudio,
    TTSRequest,
    UnsupportedKhmerVoiceError,
    create_tts_provider,
)


def _write_tone(path: Path, duration_sec: float, sample_rate: int = 24000, freq: float = 440.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = max(1, int(round(duration_sec * sample_rate)))
    pcm = array(
        "h",
        [int(10000 * math.sin(2.0 * math.pi * freq * i / sample_rate)) for i in range(frames)],
    )
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


class _FakeKhmerProvider(TTSProvider):
    def __init__(self, config: TTSProviderConfig, *, supports_pitch: bool = True) -> None:
        super().__init__(config)
        self._supports_pitch = supports_pitch
        self.calls: list[tuple[str, str, int]] = []
        self.fail_on: set[str] = set()

    @property
    def capabilities(self) -> TTSProviderCapabilities:
        return TTSProviderCapabilities(
            provider_id="edge_tts",
            display_name="Mock Khmer Provider",
            supports_khmer=True,
            supports_speed=True,
            supports_pitch=self._supports_pitch,
            supports_volume=True,
            max_workers=2,
            max_concurrent_requests=2,
        )

    def list_khmer_voices(self) -> list[KhmerVoiceSpec]:
        return [
            KhmerVoiceSpec(
                voice_id="km-KH-PisethNeural",
                display_name="km-KH-PisethNeural (Male)",
                supports_pitch=self._supports_pitch,
            )
        ]

    def synthesize(self, request: TTSRequest, output_dir: Path, file_stem: str) -> TTSRawAudio:
        self.verify_khmer_support(request.voice_id)
        self.calls.append((file_stem, request.text, request.pitch_hz))
        if request.text in self.fail_on:
            raise RuntimeError("Simulated provider error")
        raw_wav = output_dir / f"{file_stem}_raw.wav"
        dur = 2.8 if "វែង" in request.text else 1.0
        _write_tone(raw_wav, dur)
        return TTSRawAudio(file_path=str(raw_wav), provider_id="edge_tts", voice_id=request.voice_id)


def test_khmer_verification_refuses_unsupported_providers_and_voices() -> None:
    edge = create_tts_provider(TTSProviderConfig(provider_id="Edge TTS (Free)", voice_id="km-KH-PisethNeural"))
    spec = edge.verify_khmer_support("km-KH-PisethNeural")
    assert spec.locale == "km-KH"

    with pytest.raises(UnsupportedKhmerVoiceError, match="not a verified Khmer voice"):
        edge.verify_khmer_support("en-US-AriaNeural")

    class NonKhmerProvider(TTSProvider):
        @property
        def capabilities(self) -> TTSProviderCapabilities:
            return TTSProviderCapabilities(
                provider_id="english_only",
                display_name="English Only TTS",
                supports_khmer=False,
                supports_speed=True,
                supports_pitch=False,
                supports_volume=True,
            )

        def list_khmer_voices(self) -> list[KhmerVoiceSpec]:
            return []

        def synthesize(self, request: TTSRequest, output_dir: Path, file_stem: str) -> TTSRawAudio:
            raise AssertionError("Should never synthesize")

    bad = NonKhmerProvider(TTSProviderConfig(provider_id="english_only", voice_id="Aria"))
    with pytest.raises(UnsupportedKhmerVoiceError, match="does not support Khmer"):
        bad.verify_khmer_support()


def test_segment_audio_manager_mono_wav_cache_selective_regen_retry_and_timing(
    tmp_path: Path,
) -> None:
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg not available on PATH.")

    repo = ProjectRepository(db_path=tmp_path / "tts.db", workspaces_root=tmp_path / "ws")
    proj = repo.create_project("Khmer TTS Test", source_type="video", source_path="ep.mp4")

    # Per-project voice settings persistence
    repo.update_project_settings(
        proj.id,
        {"tts_provider": "Edge TTS (Free)", "khmer_voice": "km-KH-PisethNeural (Male)", "tts_pitch_hz": 4},
    )
    loaded_cfg = repo.get_project_settings(proj.id)
    assert loaded_cfg["tts_pitch_hz"] == 4

    cfg = TTSProviderConfig(
        provider_id="edge_tts",
        voice_id="km-KH-PisethNeural",
        speed_rate=1.0,
        volume_percent=110,
        pitch_hz=4,
        max_workers=2,
        concurrent_requests=2,
        batch_size=10,
        sample_rate=44100,
        channels=1,  # mono intermediate WAV
        cache_enabled=True,
    )
    assert cfg.channels == 1
    assert cfg.sample_rate == 44100

    provider = _FakeKhmerProvider(cfg, supports_pitch=False)
    provider.fail_on.add("បរាជ័យ")
    cache = TTSAudioCache(repo)
    mgr = SegmentAudioManager(config=cfg, provider=provider, cache=cache)

    logs: list[tuple[str, str]] = []
    segs = [
        Segment(index=1, start_seconds=0.0, end_seconds=2.0, khmer_text="សួស្តី"),
        Segment(index=2, start_seconds=2.0, end_seconds=3.5, khmer_text="ប្រយោគវែងណាស់"),
        Segment(index=3, start_seconds=3.5, end_seconds=5.0, khmer_text="បរាជ័យ"),
    ]
    tts_dir = Path(proj.workspace_dir) / "tts"
    res1 = mgr.synthesize_segments(segs, tts_dir, mode="all", on_log=lambda l, m: logs.append((l, m)))

    assert any("does not support pitch adjustment" in m for _, m in logs)
    assert res1.ok_count == 1
    assert res1.overflow_count == 1  # 2.8s / 1.5s > 1.3x -> overflow
    assert res1.error_count == 1
    assert len(provider.calls) == 3

    # Verify mono 44100 Hz intermediate WAV properties on segment #1
    with wave.open(res1.segments[0].audio_path, "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 44100

    # Retry failed segment only -> only segment 3 gets re-synthesized
    provider.fail_on.clear()
    provider.calls.clear()
    res_retry = mgr.synthesize_segments(res1.segments, tts_dir, mode="failed_only")
    assert [stem for stem, _, _ in provider.calls] == ["seg_0003"]
    assert res_retry.error_count == 0
    assert res_retry.ok_count == 2

    # Resume mode skips all valid existing clips -> zero duplicate synthesis calls
    provider.calls.clear()
    res_resume = mgr.synthesize_segments(res_retry.segments, tts_dir, mode="resume")
    assert provider.calls == []
    assert res_resume.ok_count == 2

    # Cache hit when re-running mode="all" on clean text -> zero provider API calls
    provider.calls.clear()
    res_cached = mgr.synthesize_segments(res_retry.segments, tts_dir, mode="all")
    assert provider.calls == []
    assert cache.count() >= 3

    # Regenerate ONLY selected segment #1 cleanly
    provider.calls.clear()
    res_sel = mgr.synthesize_segments(res_cached.segments, tts_dir, mode="selected", selected_indices={1})
    assert [stem for stem, _, _ in provider.calls] == ["seg_0001"]
    assert len(res_sel.segments) == 3

    # Voice preview clip works off the main batch without altering segments
    preview_wav = mgr.synthesize_voice_preview("សាកល្បងសំឡេង", tmp_path / "preview.wav")
    assert Path(preview_wav).is_file()

    # Manual timing correction re-times segment #2 cleanly without API call
    provider.calls.clear()
    seg2 = res_sel.segments[1]
    seg2.end_seconds = seg2.start_seconds + 3.0  # widen window so 2.8s fits cleanly!
    retimed = mgr.retime_segment_audio(seg2, tts_dir, manual_speed=1.05, volume_percent=100)
    assert provider.calls == []
    assert retimed.speed_factor == pytest.approx(1.05, abs=0.02)
    assert retimed.status == SegmentStatus.OK
