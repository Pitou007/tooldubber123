"""Background QThread workers so heavy tasks never freeze the UI."""

from __future__ import annotations

import inspect
import shutil
import tempfile
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from core.dubber import ExportResult, export_dubbed_mp4
from core.models import Segment, VideoInfo
from core.transcriber import TranscriptionResult, transcribe_wav_audio
from core.translator import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MAX_RETRIES,
    TranslationResult,
    translate_segments,
)
from services.translation import (
    GlossaryEntry,
    ProviderConfig,
    TranslationCache,
    TranslationEngine,
)

_DEFAULT_LEGACY_TRANSLATE_FN = translate_segments
from core.tts import (
    DEFAULT_EDGE_VOICE,
    DEFAULT_TTS_PROVIDER,
    MAX_SPEED_FACTOR,
    TTSBatchResult,
    generate_tts_for_segments,
)
from services.tts import (
    SegmentAudioManager,
    TTSAudioCache,
    TTSProviderConfig,
    resolve_tts_provider_id,
)

_DEFAULT_LEGACY_TTS_FN = generate_tts_for_segments
from database.repository import ProjectRepository
from infrastructure.cuda_runtime import (
    GpuInferenceTestResult,
    test_whisper_gpu_inference,
)
from infrastructure.hardware import (
    HardwareProfile,
    detect_hardware_profile,
    format_hardware_summary,
)
from services.document_importer import DocumentImportResult, import_document
from services.long_video_pipeline import transcribe_video_resumable
from services.media_downloader import (
    DownloadResult,
    MediaDownloadError,
    download_authorized_media,
)
from services.rendering import (
    FinalRenderResult,
    RenderJobConfig,
    detect_nvenc_support,
    render_final_mp4,
)
from services.story_extractor import ExtractedStory, extract_story_from_url
from services.story_video import combine_story_with_visual
from services.video_editor import VideoEditOptions, render_edited_mp4
from utils.ffmpeg_helper import (
    check_ffmpeg_tools,
    extract_audio_to_wav,
    generate_video_thumbnail,
    probe_video_metadata,
)


class FFmpegCheckWorker(QThread):
    """Checks FFmpeg/FFprobe availability off the main GUI thread."""

    log_message = Signal(str, str)  # (level, message)
    check_completed = Signal(bool, str, str)  # (available, version_line, ffprobe_path)

    def run(self) -> None:
        self.log_message.emit("INFO", "Checking FFmpeg environment...")
        available, version_line, ffprobe_path = check_ffmpeg_tools()
        if available:
            self.log_message.emit("INFO", f"Detected {version_line}")
            if ffprobe_path:
                self.log_message.emit("INFO", f"Detected ffprobe: {ffprobe_path}")
            else:
                self.log_message.emit(
                    "WARN",
                    "ffprobe was not found on PATH; video metadata will be limited.",
                )
        else:
            self.log_message.emit("WARN", f"FFmpeg check warning: {version_line}")
        self.check_completed.emit(available, version_line, ffprobe_path)


class VideoProbeWorker(QThread):
    """Probes an imported video's metadata and generates a thumbnail off the main GUI thread."""

    progress_changed = Signal(int, str)  # (percent, status_text)
    log_message = Signal(str, str)  # (level, message)
    probe_succeeded = Signal(object)  # VideoInfo
    probe_failed = Signal(str)

    def __init__(
        self,
        file_path: str,
        thumbnail_path: str | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._file_path = file_path
        self._thumbnail_path = thumbnail_path

    def run(self) -> None:
        try:
            if self.isInterruptionRequested():
                return
            self.progress_changed.emit(20, "Validating & inspecting video...")
            self.log_message.emit("INFO", f"Probing video metadata: {self._file_path}")

            info: VideoInfo = probe_video_metadata(self._file_path)

            if self.isInterruptionRequested():
                return

            if self._thumbnail_path and shutil.which("ffmpeg"):
                self.progress_changed.emit(60, "Generating video thumbnail...")
                try:
                    thumb_seek = min(5.0, info.duration_seconds * 0.1) if info.duration_seconds > 1.0 else 0.0
                    info.thumbnail_path = generate_video_thumbnail(
                        self._file_path,
                        self._thumbnail_path,
                        timestamp_seconds=thumb_seek,
                    )
                except Exception as thumb_exc:
                    self.log_message.emit("WARN", f"Thumbnail skipped: {thumb_exc}")

            if self.isInterruptionRequested():
                return
            self.progress_changed.emit(85, "Preparing video preview...")
            self.log_message.emit(
                "INFO",
                (
                    f"Loaded '{info.file_name}' | "
                    f"Resolution: {info.resolution_label} | "
                    f"FPS: {info.fps_label} | "
                    f"Video: {info.video_codec} | Audio: {info.audio_summary}"
                ),
            )
            self.progress_changed.emit(100, "Video ready for preview")
            self.probe_succeeded.emit(info)
        except Exception as exc:
            self.progress_changed.emit(0, "Failed to inspect video")
            self.log_message.emit("ERROR", f"Video probe failed: {exc}")
            self.probe_failed.emit(str(exc))


class ExtractAudioWorker(QThread):
    """Extracts 16kHz mono WAV into project temp storage with real progress & cancellation."""

    progress_changed = Signal(int, str)  # (percent, status_text)
    log_message = Signal(str, str)  # (level, message)
    extraction_succeeded = Signal(str)  # output_wav_path
    extraction_failed = Signal(str)

    def __init__(
        self,
        video_path: str,
        output_wav_path: str,
        duration_seconds: float = 0.0,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._video_path = video_path
        self._output_wav_path = output_wav_path
        self._duration_seconds = duration_seconds

    def run(self) -> None:
        try:
            if self.isInterruptionRequested():
                return
            self.progress_changed.emit(2, "Extracting 16kHz mono WAV via FFmpeg...")
            self.log_message.emit(
                "INFO",
                f"Extracting audio from '{Path(self._video_path).name}' -> '{Path(self._output_wav_path).name}'...",
            )
            out = extract_audio_to_wav(
                self._video_path,
                self._output_wav_path,
                total_duration_seconds=self._duration_seconds,
                on_progress=lambda pct: self.progress_changed.emit(
                    pct, f"Extracting audio ({pct}%)..."
                ),
                is_cancelled=self.isInterruptionRequested,
            )
            if self.isInterruptionRequested():
                self.progress_changed.emit(0, "Audio extraction cancelled")
                self.log_message.emit("WARN", "Audio extraction cancelled.")
                return
            self.progress_changed.emit(100, "Audio extraction complete")
            self.log_message.emit("INFO", f"Audio extracted to '{out}'.")
            self.extraction_succeeded.emit(out)
        except Exception as exc:
            self.progress_changed.emit(0, "Audio extraction failed")
            self.log_message.emit("ERROR", str(exc))
            self.extraction_failed.emit(str(exc))


class TranscribeWorker(QThread):
    """Extracts 16kHz mono WAV via FFmpeg and runs faster-whisper off the UI thread."""

    progress_changed = Signal(int, str)  # (percent, status_text)
    log_message = Signal(str, str)  # (level, message)
    segment_transcribed = Signal(object)  # Segment
    transcription_succeeded = Signal(object)  # TranscriptionResult
    transcription_failed = Signal(str)

    def __init__(
        self,
        video_path: str,
        model_size: str = "large-v3-turbo",
        language_label: str = "Auto Detect",
        batch_size: int = 4,
        beam_size: int = 1,
        cpu_threads: int = 4,
        num_workers: int = 1,
        vad_filter: bool = True,
        word_timestamps: bool = True,
        condition_on_previous_text: bool = True,
        device_mode: str = "auto",
        allow_cpu_fallback: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._video_path = video_path
        self._model_size = model_size
        self._language_label = language_label
        self._batch_size = batch_size
        self._beam_size = beam_size
        self._cpu_threads = cpu_threads
        self._num_workers = num_workers
        self._vad_filter = vad_filter
        self._word_timestamps = word_timestamps
        self._condition_on_previous_text = condition_on_previous_text
        self._device_mode = device_mode
        self._allow_cpu_fallback = allow_cpu_fallback

    def run(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vts_audio_") as temp_dir:
            wav_path = str(Path(temp_dir) / "extracted_16k_mono.wav")
            try:
                if self.isInterruptionRequested():
                    return

                self.progress_changed.emit(5, "Validating FFmpeg & audio track...")
                self.log_message.emit(
                    "INFO",
                    f"Extracting 16kHz mono WAV audio from '{Path(self._video_path).name}'...",
                )
                self.progress_changed.emit(15, "Extracting 16kHz mono WAV audio...")

                extract_audio_to_wav(
                    self._video_path,
                    wav_path,
                    is_cancelled=self.isInterruptionRequested,
                )

                if self.isInterruptionRequested():
                    return

                self.log_message.emit("INFO", "Audio extraction completed (16kHz mono WAV).")
                self.progress_changed.emit(35, f"Loading Whisper '{self._model_size}' model...")

                def handle_progress(ratio: float) -> None:
                    percent = 40 + int(ratio * 55)
                    self.progress_changed.emit(percent, "Transcribing speech...")

                kwargs = {
                    "wav_path": wav_path,
                    "model_size": self._model_size,
                    "language_label": self._language_label,
                    "on_segment": lambda seg: self.segment_transcribed.emit(seg),
                    "on_progress": handle_progress,
                    "on_log": lambda lvl, msg: self.log_message.emit(lvl, msg),
                    "is_cancelled": self.isInterruptionRequested,
                    "batch_size": self._batch_size,
                    "beam_size": self._beam_size,
                    "cpu_threads": self._cpu_threads,
                    "num_workers": self._num_workers,
                    "vad_filter": self._vad_filter,
                    "word_timestamps": self._word_timestamps,
                    "condition_on_previous_text": self._condition_on_previous_text,
                    "device_mode": self._device_mode,
                    "allow_cpu_fallback": self._allow_cpu_fallback,
                }
                try:
                    sig = inspect.signature(transcribe_wav_audio)
                    has_varkw = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in sig.parameters.values()
                    )
                    if not has_varkw:
                        kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
                except (TypeError, ValueError):
                    pass

                result: TranscriptionResult = transcribe_wav_audio(**kwargs)

                if self.isInterruptionRequested():
                    self.progress_changed.emit(0, "Transcription cancelled")
                    self.log_message.emit("WARN", "Transcription was cancelled.")
                    return

                count = len(result.segments)
                self.progress_changed.emit(100, f"Transcription complete ({count} segments)")
                self.log_message.emit(
                    "INFO",
                    f"Speech-to-text finished: {count} segment(s) extracted.",
                )
                self.transcription_succeeded.emit(result)
            except Exception as exc:
                self.progress_changed.emit(0, "Transcription failed")
                self.log_message.emit("ERROR", str(exc))
                self.transcription_failed.emit(str(exc))


class TranslateWorker(QThread):
    """Translates segments to natural Khmer using the provider-independent TranslationEngine."""

    progress_changed = Signal(int, str)  # (percent, status_text)
    log_message = Signal(str, str)  # (level, message)
    batch_updated = Signal(object)  # list[Segment]
    translation_succeeded = Signal(object)  # TranslationResult
    translation_failed = Signal(str)

    def __init__(
        self,
        segments: list[Segment],
        api_key: str,
        model: str = DEFAULT_GEMINI_MODEL,
        source_language: str = "Chinese",
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_retries: int = DEFAULT_MAX_RETRIES,
        prompt_path: Path | str | None = None,
        *,
        provider_id: str = "gemini",
        base_url: str = "",
        target_chunk_chars: int = 500,
        max_chunk_chars: int = 800,
        concurrent_requests: int = 3,
        context_sentences: int = 2,
        timeout_seconds: float = 90.0,
        rate_limit_rpm: int = 60,
        cache_enabled: bool = True,
        glossary: list[GlossaryEntry] | None = None,
        repo: ProjectRepository | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._segments = list(segments)
        self._api_key = api_key
        self._model = model
        self._source_language = source_language
        self._batch_size = batch_size
        self._max_retries = max_retries
        self._prompt_path = prompt_path
        self._provider_id = provider_id
        self._base_url = base_url
        self._target_chunk_chars = target_chunk_chars
        self._max_chunk_chars = max_chunk_chars
        self._concurrent_requests = concurrent_requests
        self._context_sentences = context_sentences
        self._timeout_seconds = timeout_seconds
        self._rate_limit_rpm = rate_limit_rpm
        self._cache_enabled = cache_enabled
        self._glossary = list(glossary or [])
        self._repo = repo

    def run(self) -> None:
        try:
            if self.isInterruptionRequested():
                return

            self.progress_changed.emit(2, "Loading translation prompt & glossary...")

            # Preserve existing monkeypatch compatibility when tests patch core.workers.translate_segments.
            if translate_segments is not _DEFAULT_LEGACY_TRANSLATE_FN:
                result: TranslationResult = translate_segments(
                    segments=self._segments,
                    api_key=self._api_key,
                    model=self._model,
                    source_language=self._source_language,
                    prompt_path=self._prompt_path,
                    batch_size=self._batch_size,
                    max_retries=self._max_retries,
                    on_batch_updated=lambda batch: self.batch_updated.emit(batch),
                    on_progress=lambda pct, text: self.progress_changed.emit(pct, text),
                    on_log=lambda lvl, msg: self.log_message.emit(lvl, msg),
                    is_cancelled=self.isInterruptionRequested,
                )
            else:
                cfg = ProviderConfig(
                    provider_id=self._provider_id,
                    model=self._model,
                    api_key=self._api_key,
                    base_url=self._base_url,
                    default_chunk_chars=self._target_chunk_chars,
                    max_chunk_chars=self._max_chunk_chars,
                    concurrent_requests=self._concurrent_requests,
                    context_sentences=self._context_sentences,
                    max_retries=self._max_retries,
                    timeout_seconds=self._timeout_seconds,
                    rate_limit_rpm=self._rate_limit_rpm,
                    cache_enabled=self._cache_enabled,
                )
                cache = TranslationCache(self._repo) if self._repo is not None else TranslationCache()
                engine = TranslationEngine(
                    config=cfg,
                    cache=cache,
                    glossary=self._glossary,
                    prompt_path=self._prompt_path,
                )
                summary = engine.translate(
                    self._segments,
                    source_language=self._source_language,
                    target_language="Khmer (km)",
                    on_batch_updated=lambda batch: self.batch_updated.emit(batch),
                    on_progress=lambda pct, text: self.progress_changed.emit(pct, text),
                    on_log=lambda lvl, msg: self.log_message.emit(lvl, msg),
                    is_cancelled=self.isInterruptionRequested,
                )
                result = summary.result

            if self.isInterruptionRequested():
                self.progress_changed.emit(0, "Translation cancelled")
                self.log_message.emit("WARN", "Translation was cancelled.")
                return

            if result.failed_count > 0 and result.translated_count == 0:
                summary = result.errors[0] if result.errors else "All translation batches failed."
                self.progress_changed.emit(0, "Translation failed")
                self.translation_failed.emit(summary)
                return

            if result.failed_count > 0:
                status_msg = (
                    f"Translation finished with errors "
                    f"({result.translated_count} translated, {result.failed_count} failed)"
                )
                self.progress_changed.emit(100, status_msg)
                self.log_message.emit("WARN", status_msg)
            else:
                status_msg = (
                    f"Translation complete ({result.translated_count} segment(s))"
                )
                self.progress_changed.emit(100, status_msg)
                self.log_message.emit("INFO", status_msg)

            self.translation_succeeded.emit(result)
        except Exception as exc:
            self.progress_changed.emit(0, "Translation failed")
            self.log_message.emit("ERROR", str(exc))
            self.translation_failed.emit(str(exc))


class TTSWorker(QThread):
    """Generates, caches, and duration-fits Khmer voice clips off the UI thread."""

    progress_changed = Signal(int, str)  # (percent, status_text)
    log_message = Signal(str, str)  # (level, message)
    segment_updated = Signal(object)  # Segment
    tts_succeeded = Signal(object)  # TTSBatchResult
    tts_failed = Signal(str)

    def __init__(
        self,
        segments: list[Segment],
        output_dir: str,
        provider: str = DEFAULT_TTS_PROVIDER,
        voice_label: str = DEFAULT_EDGE_VOICE,
        gemini_api_key: str = "",
        max_speed: float = MAX_SPEED_FACTOR,
        *,
        mode: str = "all",
        selected_indices: set[int] | None = None,
        speed_rate: float = 1.0,
        volume_percent: int = 100,
        pitch_hz: int = 0,
        max_workers: int = 2,
        concurrent_requests: int = 2,
        batch_size: int = 10,
        sample_rate: int = 44100,
        channels: int = 1,
        cache_enabled: bool = True,
        repo: ProjectRepository | None = None,
        project_id: int | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._segments = list(segments)
        self._output_dir = output_dir
        self._provider = provider
        self._voice_label = voice_label
        self._gemini_api_key = gemini_api_key
        self._max_speed = max_speed
        self._mode = mode
        self._selected_indices = set(selected_indices or ())
        self._speed_rate = speed_rate
        self._volume_percent = volume_percent
        self._pitch_hz = pitch_hz
        self._max_workers = max_workers
        self._concurrent_requests = concurrent_requests
        self._batch_size = batch_size
        self._sample_rate = sample_rate
        self._channels = channels
        self._cache_enabled = cache_enabled
        self._repo = repo
        self._project_id = project_id

    def run(self) -> None:
        try:
            if self.isInterruptionRequested():
                return

            self.progress_changed.emit(2, "Verifying Khmer TTS provider & voice...")
            if generate_tts_for_segments is not _DEFAULT_LEGACY_TTS_FN:
                result: TTSBatchResult = generate_tts_for_segments(
                    segments=self._segments,
                    output_dir=self._output_dir,
                    provider=self._provider,
                    voice_label=self._voice_label,
                    gemini_api_key=self._gemini_api_key,
                    max_speed=self._max_speed,
                    on_segment_updated=lambda seg: self.segment_updated.emit(seg),
                    on_progress=lambda pct, text: self.progress_changed.emit(pct, text),
                    on_log=lambda lvl, msg: self.log_message.emit(lvl, msg),
                    is_cancelled=self.isInterruptionRequested,
                )
            else:
                cfg = TTSProviderConfig(
                    provider_id=resolve_tts_provider_id(self._provider),
                    voice_id=self._voice_label,
                    api_key=self._gemini_api_key,
                    speed_rate=self._speed_rate,
                    volume_percent=self._volume_percent,
                    pitch_hz=self._pitch_hz,
                    max_fit_speed=self._max_speed,
                    max_workers=self._max_workers,
                    concurrent_requests=self._concurrent_requests,
                    batch_size=self._batch_size,
                    sample_rate=self._sample_rate,
                    channels=self._channels,
                    cache_enabled=self._cache_enabled,
                )
                cache = TTSAudioCache(self._repo) if self._repo is not None else TTSAudioCache()
                manager = SegmentAudioManager(config=cfg, cache=cache)

                def _handle_seg(seg: Segment) -> None:
                    self.segment_updated.emit(seg)
                    if self._repo is not None and self._project_id is not None:
                        self._repo.upsert_segments(self._project_id, [seg])

                result = manager.synthesize_segments(
                    segments=self._segments,
                    output_dir=self._output_dir,
                    mode=self._mode,
                    selected_indices=self._selected_indices,
                    on_segment_updated=_handle_seg,
                    on_progress=lambda pct, text: self.progress_changed.emit(pct, text),
                    on_log=lambda lvl, msg: self.log_message.emit(lvl, msg),
                    is_cancelled=self.isInterruptionRequested,
                )

            if self.isInterruptionRequested():
                self.progress_changed.emit(0, "TTS cancelled (partial progress saved)")
                self.log_message.emit("WARN", "TTS generation was cancelled.")
                return

            if (
                result.ok_count == 0
                and result.overflow_count == 0
                and result.error_count > 0
            ):
                summary = result.errors[0] if result.errors else "All TTS segments failed."
                self.progress_changed.emit(0, "TTS failed")
                self.tts_failed.emit(summary)
                return

            summary = (
                f"TTS complete: {result.ok_count} OK, "
                f"{result.overflow_count} overflow, {result.error_count} error"
            )
            level = (
                "WARN"
                if (result.overflow_count > 0 or result.error_count > 0)
                else "INFO"
            )
            self.progress_changed.emit(100, summary)
            self.log_message.emit(level, summary)
            self.tts_succeeded.emit(result)
        except Exception as exc:
            self.progress_changed.emit(0, "TTS failed")
            self.log_message.emit("ERROR", str(exc))
            self.tts_failed.emit(str(exc))


class VoicePreviewWorker(QThread):
    """Synthesizes a short Khmer voice preview sample off the UI thread."""

    log_message = Signal(str, str)
    preview_ready = Signal(str)  # wav_path
    preview_failed = Signal(str)

    def __init__(
        self,
        sample_text: str,
        output_wav_path: str,
        provider: str,
        voice_label: str,
        gemini_api_key: str = "",
        speed_rate: float = 1.0,
        volume_percent: int = 100,
        pitch_hz: int = 0,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._sample_text = sample_text
        self._output_wav_path = output_wav_path
        self._provider = provider
        self._voice_label = voice_label
        self._gemini_api_key = gemini_api_key
        self._speed_rate = speed_rate
        self._volume_percent = volume_percent
        self._pitch_hz = pitch_hz

    def run(self) -> None:
        try:
            cfg = TTSProviderConfig(
                provider_id=resolve_tts_provider_id(self._provider),
                voice_id=self._voice_label,
                api_key=self._gemini_api_key,
                speed_rate=self._speed_rate,
                volume_percent=self._volume_percent,
                pitch_hz=self._pitch_hz,
            )
            mgr = SegmentAudioManager(config=cfg)
            out_path = mgr.synthesize_voice_preview(
                self._sample_text,
                self._output_wav_path,
                on_log=lambda lvl, msg: self.log_message.emit(lvl, msg),
            )
            self.preview_ready.emit(out_path)
        except Exception as exc:
            self.log_message.emit("ERROR", f"Voice preview failed: {exc}")
            self.preview_failed.emit(str(exc))


class ExportVideoWorker(QThread):
    """Mixes original + dubbed Khmer audio and exports MP4 via FFmpeg off the UI thread."""

    progress_changed = Signal(int, str)  # (percent, status_text)
    log_message = Signal(str, str)  # (level, message)
    export_succeeded = Signal(object)  # ExportResult
    export_failed = Signal(str)

    def __init__(
        self,
        video_path: str,
        segments: list[Segment],
        output_mp4_path: str,
        original_volume: int = 15,
        dub_volume: int = 100,
        mute_original: bool = False,
        burn_subtitles: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._video_path = video_path
        self._segments = list(segments)
        self._output_mp4_path = output_mp4_path
        self._original_volume = original_volume
        self._dub_volume = dub_volume
        self._mute_original = mute_original
        self._burn_subtitles = burn_subtitles

    def run(self) -> None:
        try:
            if self.isInterruptionRequested():
                return

            result: ExportResult = export_dubbed_mp4(
                video_path=self._video_path,
                segments=self._segments,
                output_mp4_path=self._output_mp4_path,
                original_volume=self._original_volume,
                dub_volume=self._dub_volume,
                mute_original=self._mute_original,
                burn_subtitles=self._burn_subtitles,
                on_progress=lambda pct, text: self.progress_changed.emit(pct, text),
                on_log=lambda lvl, msg: self.log_message.emit(lvl, msg),
                is_cancelled=self.isInterruptionRequested,
            )
            self.log_message.emit(
                "INFO",
                f"Exported dubbed video to '{result.output_path}'.",
            )
            self.export_succeeded.emit(result)
        except Exception as exc:
            self.progress_changed.emit(0, "Export failed")
            self.log_message.emit("ERROR", str(exc))
            self.export_failed.emit(str(exc))


class FinalRenderWorker(QThread):
    """Final MP4 renderer supporting NVENC/libx264, subtitle mux/burn, validation & history."""

    progress_changed = Signal(int, str)
    log_message = Signal(str, str)
    render_succeeded = Signal(object)  # FinalRenderResult
    render_failed = Signal(str)

    def __init__(
        self,
        config: RenderJobConfig,
        *,
        repo: ProjectRepository | None = None,
        project_id: int | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._repo = repo
        self._project_id = project_id

    def run(self) -> None:
        try:
            if self.isInterruptionRequested():
                return
            result: FinalRenderResult = render_final_mp4(
                self._config,
                repo=self._repo,
                project_id=self._project_id,
                on_progress=lambda pct, text: self.progress_changed.emit(pct, text),
                on_log=lambda lvl, msg: self.log_message.emit(lvl, msg),
                is_cancelled=self.isInterruptionRequested,
            )
            self.log_message.emit(
                "INFO",
                f"Verified final MP4 ({result.encoder_used}): '{result.output_path}'.",
            )
            self.render_succeeded.emit(result)
        except Exception as exc:
            self.progress_changed.emit(0, "Final render failed")
            self.log_message.emit("ERROR", str(exc))
            self.render_failed.emit(str(exc))


class StoryVisualRenderWorker(QThread):
    """Combine Khmer story narration & subtitles with an authorized image or video file."""

    progress_changed = Signal(int, str)
    log_message = Signal(str, str)
    render_succeeded = Signal(object)  # FinalRenderResult
    render_failed = Signal(str)

    def __init__(
        self,
        visual_path: str,
        segments: list[Segment],
        output_mp4_path: str,
        *,
        subtitle_mode: str = "burn_in",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._visual_path = visual_path
        self._segments = segments
        self._output_mp4_path = output_mp4_path
        self._subtitle_mode = subtitle_mode

    def run(self) -> None:
        try:
            if self.isInterruptionRequested():
                return
            result: FinalRenderResult = combine_story_with_visual(
                self._visual_path,
                self._segments,
                self._output_mp4_path,
                subtitle_mode=self._subtitle_mode,
                on_progress=lambda pct, text: self.progress_changed.emit(pct, text),
                on_log=lambda lvl, msg: self.log_message.emit(lvl, msg),
                is_cancelled=self.isInterruptionRequested,
            )
            self.log_message.emit(
                "INFO",
                f"Verified story MP4 ({result.encoder_used}): '{result.output_path}'.",
            )
            self.render_succeeded.emit(result)
        except Exception as exc:
            self.progress_changed.emit(0, "Story visual render failed")
            self.log_message.emit("ERROR", str(exc))
            self.render_failed.emit(str(exc))


class GpuInferenceTestWorker(QThread):
    """Runs Windows CUDA DLL registration + real Faster-Whisper inference verification off-thread."""

    log_message = Signal(str, str)
    test_completed = Signal(object)  # GpuInferenceTestResult

    def __init__(
        self,
        model_size: str = "large-v3-turbo",
        allow_cpu_fallback: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._model_size = model_size
        self._allow_cpu_fallback = allow_cpu_fallback

    def run(self) -> None:
        res: GpuInferenceTestResult = test_whisper_gpu_inference(
            model_size=self._model_size,
            allow_cpu_fallback=self._allow_cpu_fallback,
            on_log=lambda lvl, msg: self.log_message.emit(lvl, msg),
        )
        self.test_completed.emit(res)


class HardwareCheckWorker(QThread):
    """Detects CPU generation, RAM, NVIDIA GPU VRAM, CUDA/cuDNN, and NVENC readiness."""

    log_message = Signal(str, str)  # (level, message)
    hardware_detected = Signal(object)  # HardwareProfile
    nvenc_checked = Signal(bool, str)  # (available, summary)

    def run(self) -> None:
        profile: HardwareProfile = detect_hardware_profile()
        self.log_message.emit("INFO", format_hardware_summary(profile))
        if profile.ctranslate2_cuda_devices > 0 and not profile.cuda_ready:
            missing_desc = "; ".join(profile.missing_cuda_dlls) or "cublas64_12.dll / cuDNN 9 DLLs"
            self.log_message.emit(
                "WARN",
                f"NVIDIA GPU detected, but required CUDA DLLs could not be loaded: {missing_desc}. "
                "See Settings -> CUDA Diagnostics for details or to enable explicit CPU fallback.",
            )
        nvenc_ok, nvenc_msg = detect_nvenc_support()
        self.log_message.emit("INFO" if nvenc_ok else "WARN", f"NVENC check: {nvenc_msg}")
        self.nvenc_checked.emit(nvenc_ok, nvenc_msg)
        self.hardware_detected.emit(profile)


class LongTranscribeWorker(QThread):
    """Chunked 60+ min video transcription with SQLite checkpoint recovery."""

    progress_changed = Signal(int, str)  # (percent, status_text)
    log_message = Signal(str, str)  # (level, message)
    segment_transcribed = Signal(object)  # Segment
    transcription_succeeded = Signal(object)  # TranscriptionResult
    transcription_failed = Signal(str)

    def __init__(
        self,
        video_path: str,
        workspace_dir: str,
        model_size: str = "large-v3-turbo",
        language_label: str = "Chinese",
        batch_size: int = 4,
        beam_size: int = 1,
        cpu_threads: int = 4,
        num_workers: int = 1,
        vad_filter: bool = True,
        word_timestamps: bool = True,
        condition_on_previous_text: bool = True,
        device_mode: str = "auto",
        allow_cpu_fallback: bool = False,
        repo: ProjectRepository | None = None,
        project_id: int | None = None,
        resume: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._video_path = video_path
        self._workspace_dir = workspace_dir
        self._model_size = model_size
        self._language_label = language_label
        self._batch_size = batch_size
        self._beam_size = beam_size
        self._cpu_threads = cpu_threads
        self._num_workers = num_workers
        self._vad_filter = vad_filter
        self._word_timestamps = word_timestamps
        self._condition_on_previous_text = condition_on_previous_text
        self._device_mode = device_mode
        self._allow_cpu_fallback = allow_cpu_fallback
        self._repo = repo
        self._project_id = project_id
        self._resume = resume

    def run(self) -> None:
        try:
            result = transcribe_video_resumable(
                video_path=self._video_path,
                workspace_dir=self._workspace_dir,
                model_size=self._model_size,
                language_label=self._language_label,
                batch_size=self._batch_size,
                beam_size=self._beam_size,
                cpu_threads=self._cpu_threads,
                num_workers=self._num_workers,
                vad_filter=self._vad_filter,
                word_timestamps=self._word_timestamps,
                condition_on_previous_text=self._condition_on_previous_text,
                device_mode=self._device_mode,
                allow_cpu_fallback=self._allow_cpu_fallback,
                repo=self._repo,
                project_id=self._project_id,
                resume=self._resume,
                on_segment=lambda seg: self.segment_transcribed.emit(seg),
                on_progress=lambda pct, text: self.progress_changed.emit(pct, text),
                on_log=lambda lvl, msg: self.log_message.emit(lvl, msg),
                is_cancelled=self.isInterruptionRequested,
            )
            if self.isInterruptionRequested():
                self.progress_changed.emit(0, "Transcription paused (checkpoint saved)")
                self.log_message.emit(
                    "WARN",
                    f"Transcription paused with {len(result.segments)} saved segment(s) in checkpoint.",
                )
                return

            count = len(result.segments)
            self.progress_changed.emit(100, f"Transcription complete ({count} segments)")
            self.log_message.emit(
                "INFO",
                f"Speech-to-text finished: {count} segment(s) ready.",
            )
            self.transcription_succeeded.emit(result)
        except Exception as exc:
            self.progress_changed.emit(0, "Transcription failed")
            self.log_message.emit("ERROR", str(exc))
            self.transcription_failed.emit(str(exc))


class DocumentImportWorker(QThread):
    """Imports TXT, DOCX, PDF, or EPUB files into segments off the UI thread."""

    progress_changed = Signal(int, str)
    log_message = Signal(str, str)
    document_imported = Signal(object)  # DocumentImportResult
    import_failed = Signal(str)

    def __init__(self, file_path: str, parent=None) -> None:
        super().__init__(parent)
        self._file_path = file_path

    def run(self) -> None:
        try:
            self.progress_changed.emit(20, "Reading document...")
            result: DocumentImportResult = import_document(self._file_path)
            self.progress_changed.emit(
                100, f"Imported {len(result.segments)} segment(s) from {result.file_type}"
            )
            self.log_message.emit(
                "INFO",
                f"Imported {result.file_type} '{result.file_name}' -> {len(result.segments)} segment(s).",
            )
            self.document_imported.emit(result)
        except Exception as exc:
            self.progress_changed.emit(0, "Document import failed")
            self.log_message.emit("ERROR", f"Document import failed: {exc}")
            self.import_failed.emit(str(exc))


class StoryExtractWorker(QThread):
    """Extracts readable story text from an authorized public webpage off-thread."""

    progress_changed = Signal(int, str)
    log_message = Signal(str, str)
    story_extracted = Signal(object)  # ExtractedStory
    extract_failed = Signal(str)

    def __init__(self, url: str, parent=None) -> None:
        super().__init__(parent)
        self._url = url

    def run(self) -> None:
        try:
            self.progress_changed.emit(25, "Fetching authorized webpage...")
            self.log_message.emit("INFO", f"Extracting story from: {self._url}")
            result: ExtractedStory = extract_story_from_url(self._url)
            self.progress_changed.emit(
                100, f"Extracted {len(result.segments)} segment(s)"
            )
            self.log_message.emit(
                "INFO",
                f"Extracted '{result.title}' ({len(result.segments)} segment(s)).",
            )
            self.story_extracted.emit(result)
        except Exception as exc:
            self.progress_changed.emit(0, "Story extraction failed")
            self.log_message.emit("ERROR", f"Story extraction failed: {exc}")
            self.extract_failed.emit(str(exc))


class MediaDownloadWorker(QThread):
    """Downloads authorized, non-DRM media off the UI thread."""

    progress_changed = Signal(int, str)
    log_message = Signal(str, str)
    download_succeeded = Signal(object)  # DownloadResult
    download_restricted = Signal(str)
    download_failed = Signal(str)

    def __init__(
        self,
        url: str,
        output_dir: str,
        authorized: bool,
        *,
        custom_filename: str | None = None,
        max_file_size_bytes: int | None = None,
        check_duplicates: bool = True,
        repo: ProjectRepository | None = None,
        project_id: int | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._url = url
        self._output_dir = output_dir
        self._authorized = authorized
        self._custom_filename = custom_filename
        self._max_file_size_bytes = max_file_size_bytes
        self._check_duplicates = check_duplicates
        self._repo = repo
        self._project_id = project_id

    def run(self) -> None:
        try:
            result: DownloadResult = download_authorized_media(
                url=self._url,
                output_dir=self._output_dir,
                authorized=self._authorized,
                custom_filename=self._custom_filename,
                max_file_size_bytes=self._max_file_size_bytes,
                check_duplicates=self._check_duplicates,
                repo=self._repo,
                project_id=self._project_id,
                on_progress=lambda pct, text: self.progress_changed.emit(pct, text),
                on_log=lambda lvl, msg: self.log_message.emit(lvl, msg),
                is_cancelled=self.isInterruptionRequested,
            )
            verb = "Reused existing library media" if result.is_duplicate else "Downloaded authorized media"
            self.log_message.emit(
                "INFO",
                f"{verb} '{Path(result.file_path).name}'.",
            )
            self.download_succeeded.emit(result)
        except MediaDownloadError as exc:
            msg = str(exc)
            if "cancelled" in msg.lower():
                self.progress_changed.emit(0, "Media download cancelled")
                self.log_message.emit("WARN", msg)
            elif exc.restricted:
                self.progress_changed.emit(0, "Source restricted — import local video instead")
                self.log_message.emit("WARN", msg)
                self.download_restricted.emit(msg)
                return
            else:
                self.progress_changed.emit(0, "Media download failed")
                self.log_message.emit("ERROR", msg)
            self.download_failed.emit(msg)
        except Exception as exc:
            self.progress_changed.emit(0, "Media download failed")
            self.log_message.emit("ERROR", str(exc))
            self.download_failed.emit(str(exc))


class EditExportWorker(QThread):
    """Renders edited/dubbed MP4 with playback speed, trim, mix, and subtitles."""

    progress_changed = Signal(int, str)
    log_message = Signal(str, str)
    export_succeeded = Signal(object)  # ExportResult
    export_failed = Signal(str)

    def __init__(
        self,
        video_path: str,
        segments: list[Segment],
        output_mp4_path: str,
        options: VideoEditOptions,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._video_path = video_path
        self._segments = list(segments)
        self._output_mp4_path = output_mp4_path
        self._options = options

    def run(self) -> None:
        try:
            result: ExportResult = render_edited_mp4(
                video_path=self._video_path,
                segments=self._segments,
                output_mp4_path=self._output_mp4_path,
                options=self._options,
                on_progress=lambda pct, text: self.progress_changed.emit(pct, text),
                on_log=lambda lvl, msg: self.log_message.emit(lvl, msg),
                is_cancelled=self.isInterruptionRequested,
            )
            self.log_message.emit(
                "INFO",
                f"Exported final MP4 to '{result.output_path}'.",
            )
            self.export_succeeded.emit(result)
        except Exception as exc:
            self.progress_changed.emit(0, "Export failed")
            self.log_message.emit("ERROR", str(exc))
            self.export_failed.emit(str(exc))


class FinalRenderWorker(QThread):
    """Final MP4 renderer supporting NVENC/libx264, subtitle mux/burn, validation & history."""

    progress_changed = Signal(int, str)
    log_message = Signal(str, str)
    render_succeeded = Signal(object)  # FinalRenderResult
    render_failed = Signal(str)

    def __init__(
        self,
        config: RenderJobConfig,
        *,
        repo: ProjectRepository | None = None,
        project_id: int | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._repo = repo
        self._project_id = project_id

    def run(self) -> None:
        try:
            if self.isInterruptionRequested():
                return
            result: FinalRenderResult = render_final_mp4(
                self._config,
                repo=self._repo,
                project_id=self._project_id,
                on_progress=lambda pct, text: self.progress_changed.emit(pct, text),
                on_log=lambda lvl, msg: self.log_message.emit(lvl, msg),
                is_cancelled=self.isInterruptionRequested,
            )
            self.log_message.emit(
                "INFO",
                f"Verified final MP4 ({result.encoder_used}): '{result.output_path}'.",
            )
            self.render_succeeded.emit(result)
        except Exception as exc:
            self.progress_changed.emit(0, "Final render failed")
            self.log_message.emit("ERROR", str(exc))
            self.render_failed.emit(str(exc))


class StoryVisualRenderWorker(QThread):
    """Combine Khmer story narration & subtitles with an authorized image or video file."""

    progress_changed = Signal(int, str)
    log_message = Signal(str, str)
    render_succeeded = Signal(object)  # FinalRenderResult
    render_failed = Signal(str)

    def __init__(
        self,
        visual_path: str,
        segments: list[Segment],
        output_mp4_path: str,
        *,
        subtitle_mode: str = "burn_in",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._visual_path = visual_path
        self._segments = segments
        self._output_mp4_path = output_mp4_path
        self._subtitle_mode = subtitle_mode

    def run(self) -> None:
        try:
            if self.isInterruptionRequested():
                return
            result: FinalRenderResult = combine_story_with_visual(
                self._visual_path,
                self._segments,
                self._output_mp4_path,
                subtitle_mode=self._subtitle_mode,
                on_progress=lambda pct, text: self.progress_changed.emit(pct, text),
                on_log=lambda lvl, msg: self.log_message.emit(lvl, msg),
                is_cancelled=self.isInterruptionRequested,
            )
            self.log_message.emit(
                "INFO",
                f"Verified story MP4 ({result.encoder_used}): '{result.output_path}'.",
            )
            self.render_succeeded.emit(result)
        except Exception as exc:
            self.progress_changed.emit(0, "Story visual render failed")
            self.log_message.emit("ERROR", str(exc))
            self.render_failed.emit(str(exc))


class GpuInferenceTestWorker(QThread):
    """Runs Windows CUDA DLL registration + real Faster-Whisper inference verification off-thread."""

    log_message = Signal(str, str)
    test_completed = Signal(object)  # GpuInferenceTestResult

    def __init__(
        self,
        model_size: str = "large-v3-turbo",
        allow_cpu_fallback: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._model_size = model_size
        self._allow_cpu_fallback = allow_cpu_fallback

    def run(self) -> None:
        res: GpuInferenceTestResult = test_whisper_gpu_inference(
            model_size=self._model_size,
            allow_cpu_fallback=self._allow_cpu_fallback,
            on_log=lambda lvl, msg: self.log_message.emit(lvl, msg),
        )
        self.test_completed.emit(res)
