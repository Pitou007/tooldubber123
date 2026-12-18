"""End-to-end integration tests: Video Import -> Transcription -> Translation -> TTS -> Subtitles -> MP4 Export."""

from __future__ import annotations

import shutil
import struct
import subprocess
import time
import tracemalloc
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.job_queue import PipelineMetricsTracker
from core.models import Segment, SegmentStatus
from database.repository import ProjectRepository
from services.long_video_pipeline import iter_wav_chunks, transcribe_video_resumable
from services.rendering import RenderJobConfig, render_final_mp4
from services.subtitles import export_subtitles_file, import_subtitles_file, shift_subtitle_sync
from services.translation import (
    GlossaryEntry,
    ProviderConfig,
    TranslationCache,
    TranslationChunkRequest,
    TranslationChunkResponse,
    TranslationEngine,
    TranslationProvider,
)
from services.tts import (
    KhmerVoiceSpec,
    SegmentAudioManager,
    TTSAudioCache,
    TTSProvider,
    TTSProviderCapabilities,
    TTSProviderConfig,
    TTSRawAudio,
    TTSRequest,
)
from utils.ffmpeg_helper import probe_video_metadata


def _write_pcm_wav(path: Path, duration_sec: float, freq_hz: float = 330.0, rate: int = 16000) -> None:
    frames = max(1, int(round(duration_sec * rate)))
    sample_val = int(1200 if freq_hz > 0 else 0)
    data = struct.pack("<h", sample_val) * frames
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(data)


def test_full_end_to_end_pipeline_import_to_validated_mp4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        pytest.skip("FFmpeg not available on PATH.")

    repo = ProjectRepository(db_path=tmp_path / "e2e.db", workspaces_root=tmp_path / "ws")
    metrics = PipelineMetricsTracker()
    prompt_file = tmp_path / "translate.txt"
    prompt_file.write_text("Translate Chinese to natural Khmer dialogue.", encoding="utf-8")

    # 1. Video Import
    src_mp4 = tmp_path / "drama_clip.mp4"
    subprocess.run(
        [
            ffmpeg_path,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=navy:s=320x240:d=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:sample_rate=44100:duration=3",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )
    info = probe_video_metadata(str(src_mp4))
    assert info.duration_seconds >= 2.5
    assert info.audio_codec != "none"

    proj = repo.create_project(
        name="E2E Integration",
        source_type="video",
        source_path=str(src_mp4),
    )

    # 2. Video Import -> Chunked Transcription
    class FakeWhisper:
        def transcribe(self, _audio, **_kw):
            segs = [
                SimpleNamespace(start=0.2, end=1.4, text="李华，我们走吧。", avg_logprob=-0.1, words=[]),
                SimpleNamespace(start=1.5, end=2.8, text="前面就是客栈。", avg_logprob=-0.1, words=[]),
            ]
            return iter(segs), SimpleNamespace(language="zh", language_probability=0.98, duration=3.0)

    monkeypatch.setattr("services.long_video_pipeline._load_whisper_model", lambda *_a, **_kw: FakeWhisper())
    metrics.start_stage("E2E Pipeline", "Transcribing", 2)
    t_tr = time.perf_counter()
    tr_res = transcribe_video_resumable(
        video_path=str(src_mp4),
        workspace_dir=proj.workspace_dir,
        model_size="large-v3-turbo",
        chunk_seconds=600,
        repo=repo,
        project_id=proj.id,
    )
    tr_elapsed = time.perf_counter() - t_tr
    assert len(tr_res.segments) == 2
    assert tr_elapsed >= 0.0

    # 3. Transcription -> Translation (with glossary + cache)
    class FakeTranslator(TranslationProvider):
        def translate_chunk(self, request: TranslationChunkRequest) -> TranslationChunkResponse:
            mapping = {
                1: "លីហួរ តោះយើងទៅ!",
                2: "ខាងមុខនេះជាផ្ទះសំណាក់។",
            }
            return TranslationChunkResponse(
                translations={s.index: mapping[s.index] for s in request.chunk.segments},
                model_used=self.config.model,
            )

    tl_cfg = ProviderConfig(provider_id="gemini", model="mock", cache_enabled=True)
    engine = TranslationEngine(
        config=tl_cfg,
        provider=FakeTranslator(tl_cfg),
        cache=TranslationCache(repo),
        glossary=[GlossaryEntry(source_term="李华", target_term="លីហួរ", category="character")],
        prompt_path=prompt_file,
    )
    summary = engine.translate(tr_res.segments)
    tl_res = summary.result
    assert tl_res.translated_count == 2
    assert tl_res.failed_count == 0
    repo.save_segments(proj.id, tl_res.segments)

    # 4. Translation -> TTS (real PCM WAV generation + timing fit)
    class FakeKhmerTTS(TTSProvider):
        @property
        def capabilities(self) -> TTSProviderCapabilities:
            return TTSProviderCapabilities(
                provider_id="edge_tts",
                display_name="Fake Khmer TTS",
                supports_khmer=True,
                supports_speed=True,
                supports_pitch=False,
                supports_volume=True,
            )

        def list_khmer_voices(self) -> list[KhmerVoiceSpec]:
            return [KhmerVoiceSpec(voice_id="km-KH-PisethNeural", display_name="Piseth")]

        def synthesize(self, request: TTSRequest, output_dir: Path, file_stem: str) -> TTSRawAudio:
            raw = output_dir / f"{file_stem}_raw.wav"
            raw.parent.mkdir(parents=True, exist_ok=True)
            _write_pcm_wav(raw, duration_sec=0.9, rate=44100)
            return TTSRawAudio(file_path=str(raw), provider_id="edge_tts", voice_id=request.voice_id)

    tts_dir = Path(proj.workspace_dir) / "tts"
    tts_cfg = TTSProviderConfig(provider_id="edge_tts", voice_id="km-KH-PisethNeural")
    mgr = SegmentAudioManager(
        tts_cfg,
        provider=FakeKhmerTTS(tts_cfg),
        cache=TTSAudioCache(repo),
    )
    tts_res = mgr.synthesize_segments(tl_res.segments, output_dir=str(tts_dir))
    assert tts_res.ok_count == 2
    assert tts_res.error_count == 0
    for seg in tts_res.segments:
        assert seg.audio_path and Path(seg.audio_path).is_file()

    # 5. TTS -> Subtitle synchronization + SRT/VTT/JSON roundtrip
    synced = shift_subtitle_sync(tts_res.segments, offset_seconds=0.05)
    assert len(synced) == 2
    assert synced[0].start_seconds == pytest.approx(tts_res.segments[0].start_seconds + 0.05)
    srt_path = tmp_path / "synced_khmer.srt"
    vtt_path = tmp_path / "synced_khmer.vtt"
    json_path = tmp_path / "synced_khmer.json"
    export_subtitles_file(tts_res.segments, str(srt_path), prefer_khmer=True)
    export_subtitles_file(tts_res.segments, str(vtt_path), prefer_khmer=True)
    export_subtitles_file(tts_res.segments, str(json_path), prefer_khmer=True)
    loaded_json = import_subtitles_file(str(json_path))
    assert [s.khmer_text for s in loaded_json] == [s.khmer_text for s in tts_res.segments]

    # 6. Complete Video Export & FFprobe validation
    out_dir = tmp_path / "exports"
    render_res = render_final_mp4(
        RenderJobConfig(
            video_path=str(src_mp4),
            segments=tts_res.segments,
            output_directory=str(out_dir),
            output_filename="e2e_final.mp4",
            narration_mode="project_tts",
            subtitle_mode="both",
            encoder="libx264",
        ),
        repo=repo,
        project_id=proj.id,
    )
    assert Path(render_res.output_path).is_file()
    assert render_res.validation.valid is True
    assert render_res.burned_subtitles is True
    assert render_res.soft_subtitles_muxed is True
    assert render_res.validation.has_subtitle_stream is True
    assert len(repo.list_export_history(project_id=proj.id)) == 1


@pytest.mark.parametrize("duration_minutes", [5, 15, 30, 60])
def test_long_video_chunked_streaming_scales_with_bounded_memory(
    tmp_path: Path,
    duration_minutes: int,
) -> None:
    """Measure bounded-memory WAV chunk iteration for 5m, 15m, 30m, and 60m durations."""
    duration_sec = duration_minutes * 60.0
    wav_path = tmp_path / f"drama_{duration_minutes}m.wav"
    _write_pcm_wav(wav_path, duration_sec=duration_sec, freq_hz=0, rate=16000)

    tracemalloc.start()
    t0 = time.perf_counter()
    chunks_seen: list[tuple[int, float, int]] = []
    for idx, total, offset_sec, samples, total_dur in iter_wav_chunks(
        str(wav_path),
        chunk_seconds=600,
        overlap_seconds=10.0,
    ):
        chunks_seen.append((idx, offset_sec, len(samples)))
        assert total == (int(duration_sec) + 599) // 600
        assert total_dur == pytest.approx(duration_sec, abs=0.1)
    elapsed = time.perf_counter() - t0
    _current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    expected_chunks = (int(duration_sec) + 599) // 600
    assert len(chunks_seen) == expected_chunks
    # Constant O(chunk) traced memory allocation (~130 MiB peak across 15m/30m/60m videos)
    assert peak_mem < 150 * 1024 * 1024
    assert elapsed >= 0.0
