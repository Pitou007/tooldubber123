"""Chunked long-video transcription pipeline with overlap deduplication & SQLite recovery."""

from __future__ import annotations

import gc
import re
import wave
from collections.abc import Callable
from pathlib import Path

from core.models import Segment
from core.transcriber import (
    ALLOWED_WHISPER_MODELS,
    TranscriptionConfig,
    TranscriptionResult,
    _invoke_loader,
    _load_whisper_model,
    transcribe_array_with_model,
)
from database.repository import ProjectRepository
from infrastructure.memory_cleanup import (
    acquire_gpu_model,
    release_gpu_model,
    safe_release_gpu_and_ram,
)
from utils.ffmpeg_helper import extract_audio_to_wav

DEFAULT_CHUNK_SECONDS = 600  # 10-minute chunks keep RAM flat on 60+ min videos
DEFAULT_OVERLAP_SECONDS = 10.0

_PUNCT_RE = re.compile(r"[\s，。！？、；：“”‘’（）()《》〈〉【】.,!?;:\-_'\"`]+")


def _normalize_overlap_text(text: str) -> str:
    return _PUNCT_RE.sub("", text).strip().lower()


def iter_wav_chunks(
    wav_path: str,
    chunk_seconds: int = DEFAULT_CHUNK_SECONDS,
    overlap_seconds: float | None = None,
):
    """Yield `(chunk_idx, total_chunks, offset_seconds, float32_ndarray, total_duration)`.

    Each chunk steps forward by `chunk_seconds`, reading up to
    `chunk_seconds + effective_overlap` seconds so speech straddling chunk
    boundaries is decoded intact before overlap deduplication merges chunks.
    """
    import numpy as np

    if overlap_seconds is None:
        effective_overlap = DEFAULT_OVERLAP_SECONDS if chunk_seconds >= 10 else 0.0
    else:
        effective_overlap = max(0.0, min(float(overlap_seconds), float(chunk_seconds) * 0.5))

    with wave.open(wav_path, "rb") as wf:
        rate = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        total_frames = wf.getnframes()
        if sampwidth != 2 or rate <= 0:
            raise RuntimeError(f"Invalid 16-bit PCM WAV file: {wav_path}")

        total_duration = total_frames / float(rate)
        step_frames = max(rate, int(chunk_seconds * rate))
        overlap_frames = int(effective_overlap * rate)
        total_chunks = max(1, (total_frames + step_frames - 1) // step_frames)

        for chunk_idx in range(total_chunks):
            start_frame = chunk_idx * step_frames
            has_next_chunk = chunk_idx + 1 < total_chunks
            read_frames = step_frames + (overlap_frames if has_next_chunk else 0)
            wf.setpos(start_frame)
            raw = wf.readframes(min(read_frames, total_frames - start_frame))
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            if channels > 1:
                samples = samples.reshape(-1, channels).mean(axis=1)
            yield chunk_idx, total_chunks, start_frame / float(rate), samples, total_duration


def deduplicate_overlap_segments(
    existing: list[Segment],
    incoming: list[Segment],
    proximity_seconds: float = 1.5,
) -> list[Segment]:
    """Merge `incoming` chunk segments onto `existing`, removing boundary duplicates."""
    merged = list(existing)
    for cand in incoming:
        cand_norm = _normalize_overlap_text(cand.original_text)
        if not cand_norm:
            continue

        matched_idx: int | None = None
        for idx in range(len(merged) - 1, -1, -1):
            prev = merged[idx]
            if prev.end_seconds < cand.start_seconds - proximity_seconds:
                break
            prev_norm = _normalize_overlap_text(prev.original_text)
            if not prev_norm:
                continue

            overlap_ok = min(prev.end_seconds, cand.end_seconds) >= max(
                prev.start_seconds, cand.start_seconds
            ) - proximity_seconds
            if not overlap_ok:
                continue

            same_text = cand_norm == prev_norm
            contained = len(min(cand_norm, prev_norm, key=len)) >= 2 and (
                cand_norm in prev_norm or prev_norm in cand_norm
            )
            if same_text or contained:
                matched_idx = idx
                break

        if matched_idx is not None:
            prev = merged[matched_idx]
            prev_norm = _normalize_overlap_text(prev.original_text)
            # Keep whichever transcript version is more complete at the boundary.
            if len(cand_norm) > len(prev_norm):
                prev.end_seconds = max(prev.end_seconds, cand.end_seconds)
                prev.original_text = cand.original_text
                if cand.confidence is not None:
                    prev.confidence = cand.confidence
                if cand.words:
                    prev.words = cand.words
            continue

        merged.append(cand)

    for idx, seg in enumerate(merged, start=1):
        seg.index = idx
    return merged


def transcribe_video_resumable(
    video_path: str,
    workspace_dir: str | Path,
    model_size: str = "large-v3-turbo",
    language_label: str = "Chinese",
    chunk_seconds: int = DEFAULT_CHUNK_SECONDS,
    overlap_seconds: float | None = None,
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
    on_segment: Callable[[Segment], None] | None = None,
    on_progress: Callable[[int, str], None] | None = None,
    on_log: Callable[[str, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> TranscriptionResult:
    """Extract WAV once and transcribe in bounded overlapped chunks with checkpoint recovery."""
    if model_size not in ALLOWED_WHISPER_MODELS:
        raise ValueError(
            f"Unsupported Whisper model '{model_size}'. Choose one of {ALLOWED_WHISPER_MODELS}."
        )

    cfg = TranscriptionConfig(
        model_size=model_size,
        language_label=language_label,
        batch_size=batch_size,
        beam_size=beam_size,
        cpu_threads=cpu_threads,
        num_workers=num_workers,
        vad_filter=vad_filter,
        word_timestamps=word_timestamps,
        condition_on_previous_text=condition_on_previous_text,
        device_mode=device_mode,
        allow_cpu_fallback=allow_cpu_fallback,
    )

    ws_path = Path(workspace_dir)
    ws_path.mkdir(parents=True, exist_ok=True)
    wav_path = ws_path / "extracted_16k_mono.wav"

    existing_segments: list[Segment] = []
    completed_chunks = 0
    if resume and repo is not None and project_id is not None:
        proj = repo.get_project(project_id)
        if proj is not None:
            completed_chunks = int(proj.checkpoint.get("completed_chunks", 0) or 0)
            existing_segments = repo.load_segments(project_id)
            saved_wav = str(proj.checkpoint.get("extracted_wav_path", "") or "")
            if saved_wav and Path(saved_wav).is_file():
                wav_path = Path(saved_wav)

    if not resume or not wav_path.is_file() or wav_path.stat().st_size == 0:
        if on_progress is not None:
            on_progress(5, "Extracting 16kHz mono WAV audio...")
        if on_log is not None:
            on_log("INFO", f"Extracting audio to '{wav_path.name}'...")
        extract_audio_to_wav(video_path, str(wav_path))
        completed_chunks = 0
        existing_segments = []
        if repo is not None and project_id is not None:
            repo.update_checkpoint(
                project_id,
                status="audio_extracted",
                last_completed_stage="extract_audio",
                checkpoint_updates={
                    "extracted_wav_path": str(wav_path),
                    "completed_chunks": 0,
                },
            )
    elif on_log is not None:
        on_log(
            "INFO",
            f"Resuming transcription from chunk {completed_chunks + 1} "
            f"({len(existing_segments)} saved segment(s))...",
        )

    if is_cancelled is not None and is_cancelled():
        return TranscriptionResult(existing_segments, "", 0.0, 0.0)

    if on_progress is not None:
        on_progress(15, f"Loading Whisper '{cfg.model_size}' model...")

    # Load model ONCE and reuse across every chunk under an active GPU lease.
    acquire_gpu_model("whisper")
    model = None
    pipeline_cache: dict[int, object] = {}
    collected: list[Segment] = list(existing_segments)
    detected_lang = ""
    lang_prob = 0.0
    total_duration = 0.0
    runtime_device = "auto"
    runtime_compute_type = "default"
    final_batch_size = cfg.batch_size

    try:
        model = _invoke_loader(
            _load_whisper_model,
            cfg.model_size,
            on_log=on_log,
            force_cpu=(cfg.device_mode == "cpu"),
            cpu_threads=cfg.cpu_threads,
            num_workers=cfg.num_workers,
            device_mode=cfg.device_mode,
            allow_cpu_fallback=cfg.allow_cpu_fallback,
        )

        if on_segment is not None and collected:
            for seg in collected:
                on_segment(seg)

        for chunk_idx, total_chunks, offset_sec, chunk_audio, total_duration in iter_wav_chunks(
            str(wav_path),
            chunk_seconds=chunk_seconds,
            overlap_seconds=overlap_seconds,
        ):
            if is_cancelled is not None and is_cancelled():
                break

            if chunk_idx < completed_chunks:
                continue

            if on_log is not None and total_chunks > 1:
                on_log(
                    "INFO",
                    f"Transcribing chunk {chunk_idx + 1}/{total_chunks} "
                    f"(offset {offset_sec:.0f}s, batch_size={cfg.batch_size})...",
                )

            chunk_res, model, active_batch = transcribe_array_with_model(
                model,
                chunk_audio,
                config=cfg,
                model_loader=_load_whisper_model,
                pipeline_cache=pipeline_cache,
                on_log=on_log if detected_lang == "" else None,
                is_cancelled=is_cancelled,
                time_offset=offset_sec,
                start_index=len(collected) + 1,
            )
            cfg.batch_size = active_batch
            final_batch_size = active_batch
            runtime_device = chunk_res.runtime_device
            runtime_compute_type = chunk_res.runtime_compute_type

            if not detected_lang and chunk_res.detected_language:
                detected_lang = chunk_res.detected_language
                lang_prob = chunk_res.language_probability
                if on_log is not None:
                    on_log(
                        "INFO",
                        f"Detected language: {detected_lang} (confidence: {lang_prob:.0%})",
                    )

            prev_count = len(collected)
            collected = deduplicate_overlap_segments(collected, chunk_res.segments)
            if on_segment is not None:
                for seg in collected[prev_count:]:
                    on_segment(seg)

            if is_cancelled is not None and is_cancelled():
                if repo is not None and project_id is not None and collected:
                    repo.save_segments(project_id, collected)
                break

            if repo is not None and project_id is not None:
                repo.save_segments(project_id, collected)
                repo.update_checkpoint(
                    project_id,
                    status="transcribing" if chunk_idx + 1 < total_chunks else "transcribed",
                    last_completed_stage="transcribe",
                    checkpoint_updates={
                        "extracted_wav_path": str(wav_path),
                        "completed_chunks": chunk_idx + 1,
                        "total_chunks": total_chunks,
                    },
                )

            if on_progress is not None:
                pct = 20 + int(((chunk_idx + 1) / total_chunks) * 78)
                on_progress(pct, f"Transcribed chunk {chunk_idx + 1}/{total_chunks}")

            del chunk_audio
            gc.collect()
    finally:
        pipeline_cache.clear()
        model = None
        release_gpu_model("whisper")
        safe_release_gpu_and_ram(force_gc=True, allow_gpu_purge=True)

    return TranscriptionResult(
        segments=collected,
        detected_language=detected_lang,
        language_probability=lang_prob,
        duration_seconds=total_duration,
        runtime_device=runtime_device,
        runtime_compute_type=runtime_compute_type,
        final_batch_size=final_batch_size,
    )
