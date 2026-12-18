"""Faster-Whisper (CTranslate2) speech-to-text transcription engine."""

from __future__ import annotations

import gc
import inspect
import math
import sys
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.models import Segment, SegmentStatus
from infrastructure.cuda_runtime import (
    CudaInitializationError,
    initialize_cuda_runtime,
    register_cuda_dll_directories,
)
from infrastructure.hardware import HardwareProfile, detect_hardware_profile

ALLOWED_WHISPER_MODELS: tuple[str, ...] = (
    "large-v3-turbo",
    "large-v3",
    "medium",
    "small",
    "base",
    "tiny",
)

VALID_BATCH_SIZES: tuple[int, ...] = (2, 4, 6, 8)

# Conservative baseline model footprint (MB) before batch/activation headroom.
MODEL_VRAM_REQUIREMENTS_MB: dict[str, dict[str, int]] = {
    "large-v3-turbo": {"float16": 2200, "int8_float16": 1400},
    "large-v3": {"float16": 3600, "int8_float16": 2200},
    "medium": {"float16": 1700, "int8_float16": 1100},
    "small": {"float16": 700, "int8_float16": 450},
    "base": {"float16": 350, "int8_float16": 250},
    "tiny": {"float16": 250, "int8_float16": 180},
}

LANGUAGE_CODE_MAP: dict[str, str | None] = {
    "Auto Detect": None,
    "English": "en",
    "Chinese": "zh",
    "Japanese": "ja",
    "Korean": "ko",
    "Thai": "th",
    "Vietnamese": "vi",
    "French": "fr",
    "Khmer": "km",
}


@dataclass(slots=True)
class TranscriptionConfig:
    """Validated inference settings for Faster-Whisper + CTranslate2."""

    model_size: str = "large-v3-turbo"
    language_label: str = "Chinese"
    batch_size: int = 4
    beam_size: int = 1
    cpu_threads: int = 4
    num_workers: int = 1
    vad_filter: bool = True
    word_timestamps: bool = True
    condition_on_previous_text: bool = True
    device_mode: str = "auto"  # auto / cuda / cpu
    allow_cpu_fallback: bool = False

    def __post_init__(self) -> None:
        if self.model_size not in ALLOWED_WHISPER_MODELS:
            raise ValueError(
                f"Unsupported Whisper model '{self.model_size}'. "
                f"Choose one of {ALLOWED_WHISPER_MODELS}."
            )
        if self.batch_size not in VALID_BATCH_SIZES:
            raise ValueError(
                f"Unsupported Whisper batch_size={self.batch_size}. "
                f"Choose one of {VALID_BATCH_SIZES}."
            )
        self.beam_size = max(1, int(self.beam_size))
        self.cpu_threads = max(1, int(self.cpu_threads))
        self.num_workers = max(1, int(self.num_workers))


@dataclass(slots=True)
class WhisperRuntimePlan:
    """Selected device, compute type, and dynamically detected GPU headroom."""

    device: str
    compute_type: str
    gpu_name: str = ""
    gpu_vram_mb: int = 0
    required_vram_mb: int = 0
    reason: str = ""


@dataclass(slots=True)
class TranscriptionResult:
    """Result returned after Faster-Whisper finishes decoding audio."""

    segments: list[Segment]
    detected_language: str
    language_probability: float
    duration_seconds: float
    runtime_device: str = "auto"
    runtime_compute_type: str = "default"
    final_batch_size: int = 4


def resolve_whisper_language(label: str) -> str | None:
    """Map a UI language label to a Whisper language code (None = auto-detect)."""
    return LANGUAGE_CODE_MAP.get(label, None)


def _get_ctranslate2_cuda_info() -> tuple[bool, set[str]]:
    """Return (has_cuda_device, supported_cuda_compute_types)."""
    try:
        import ctranslate2

        count = int(ctranslate2.get_cuda_device_count())
        if count <= 0:
            return False, set()
        supported: set[str] = set()
        try:
            supported = set(ctranslate2.get_supported_compute_types("cuda"))
        except Exception:
            supported = {"float16", "int8_float16", "int8"}
        return True, supported
    except Exception:
        return False, set()


def _can_use_cuda_runtime() -> bool:
    """Return True if CTranslate2 sees CUDA and required Windows CUDA/cuDNN DLLs are loadable."""
    from infrastructure.hardware import _can_load_dll

    has_cuda, _ = _get_ctranslate2_cuda_info()
    if not has_cuda:
        return False

    if sys.platform == "win32":
        cublas_ok = _can_load_dll(("cublas64_12.dll",))
        cudnn_ok = _can_load_dll(
            ("cudnn_ops64_9.dll", "cudnn64_9.dll", "cudnn_ops_infer64_8.dll", "cudnn64_8.dll")
        )
        return cublas_ok and cudnn_ok
    return True


def is_cuda_oom_error(exc: Exception) -> bool:
    """Return True when an exception indicates GPU / CUDA out-of-memory."""
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "out of memory",
            "cuda failed with error 2",
            "cublas_status_alloc_failed",
            "cuda allocation failed",
            "insufficient cuda memory",
        )
    )


def _is_cuda_runtime_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(token in msg for token in ("cublas", "cudnn", "cuda"))


def _release_cuda_memory() -> None:
    """Reclaim Python/CTranslate2 buffers between OOM retries."""
    gc.collect()


def resolve_whisper_runtime(
    model_size: str,
    hardware: HardwareProfile | None = None,
    force_cpu: bool = False,
    on_log: Callable[[str, str], None] | None = None,
    *,
    device_mode: str = "auto",
    allow_cpu_fallback: bool = False,
) -> WhisperRuntimePlan:
    """Inspect CUDA, CTranslate2 support, and detected GPU VRAM before loading Whisper."""
    if force_cpu or device_mode == "cpu":
        return WhisperRuntimePlan(
            device="cpu",
            compute_type="int8",
            reason="Explicit CPU mode selected by user.",
        )

    register_cuda_dll_directories(on_log=on_log)
    profile = hardware if hardware is not None else detect_hardware_profile()
    has_cuda, supported_types = _get_ctranslate2_cuda_info()

    if not has_cuda:
        if device_mode == "cuda" or (profile.gpu_vram_mb > 0 and not allow_cpu_fallback):
            msg = (
                f"CUDA GPU '{profile.gpu_name}' detected, but ctranslate2.get_cuda_device_count() returned 0. "
                "Cannot use GPU without silently downgrading."
            )
            if on_log is not None:
                on_log("ERROR", msg)
            raise CudaInitializationError(msg)
        return WhisperRuntimePlan(
            device="cpu",
            compute_type="int8",
            gpu_name=profile.gpu_name,
            gpu_vram_mb=profile.gpu_vram_mb,
            reason="CTranslate2 reports 0 CUDA devices and no NVIDIA GPU active.",
        )

    if sys.platform == "win32" and hardware is None and not _can_use_cuda_runtime():
        diag = initialize_cuda_runtime(on_log=None)
        missing_str = "; ".join(diag.missing_dlls) or "cublas64_12.dll / cuDNN 9 runtime DLLs"
        msg = (
            f"Faster-Whisper CUDA initialization failed: missing {missing_str}. "
            "Install CUDA 12 cuBLAS + cuDNN 9 (or enable explicit CPU fallback in Settings)."
        )
        if not allow_cpu_fallback:
            if on_log is not None:
                on_log("ERROR", msg)
            raise CudaInitializationError(msg, missing_dlls=diag.missing_dlls)
        return WhisperRuntimePlan(
            device="cpu",
            compute_type="int8",
            gpu_name=profile.gpu_name,
            gpu_vram_mb=profile.gpu_vram_mb,
            reason=msg,
        )

    if hardware is not None and not (
        profile.ctranslate2_cuda_devices > 0
        and profile.cublas_available
        and profile.cudnn_available
    ):
        missing_list = list(getattr(profile, "missing_cuda_dlls", ()) or ())
        missing_str = "; ".join(missing_list) or "cublas64_12.dll / cuDNN runtime DLLs"
        msg = (
            f"CUDA runtime incomplete on {profile.gpu_name or 'GPU'}: missing {missing_str}. "
            "Enable explicit CPU fallback or install CUDA 12 cuBLAS + cuDNN 9."
        )
        if not allow_cpu_fallback:
            if on_log is not None:
                on_log("ERROR", msg)
            raise CudaInitializationError(msg, missing_dlls=missing_list)
        return WhisperRuntimePlan(
            device="cpu",
            compute_type="int8",
            gpu_name=profile.gpu_name,
            gpu_vram_mb=profile.gpu_vram_mb,
            reason=msg,
        )

    reqs = MODEL_VRAM_REQUIREMENTS_MB.get(model_size, {"float16": 2200, "int8_float16": 1400})
    fp16_needed = reqs["float16"] + 500
    int8_fp16_needed = reqs["int8_float16"] + 400
    detected_vram = max(0, int(profile.gpu_vram_mb))

    # When nvidia-smi cannot report VRAM (0), still attempt float16 cleanly (OOM backoff handles pressure).
    if detected_vram == 0 or detected_vram >= fp16_needed:
        compute = "float16" if (not supported_types or "float16" in supported_types) else "default"
        return WhisperRuntimePlan(
            device="cuda",
            compute_type=compute,
            gpu_name=profile.gpu_name,
            gpu_vram_mb=detected_vram,
            required_vram_mb=fp16_needed,
            reason=(
                f"Detected {profile.gpu_name or 'CUDA GPU'} ({detected_vram} MiB VRAM) >= "
                f"{fp16_needed} MiB required for {model_size} ({compute})."
                if detected_vram > 0
                else f"CUDA available on {profile.gpu_name or 'GPU'}; using {compute}."
            ),
        )

    if detected_vram >= int8_fp16_needed and (not supported_types or "int8_float16" in supported_types):
        msg = (
            f"Detected {profile.gpu_name or 'CUDA GPU'} VRAM ({detected_vram} MiB) is below "
            f"{fp16_needed} MiB float16 headroom for '{model_size}'; using CUDA int8_float16."
        )
        if on_log is not None:
            on_log("WARN", msg)
        return WhisperRuntimePlan(
            device="cuda",
            compute_type="int8_float16",
            gpu_name=profile.gpu_name,
            gpu_vram_mb=detected_vram,
            required_vram_mb=int8_fp16_needed,
            reason=msg,
        )

    msg = (
        f"Detected GPU VRAM ({detected_vram} MiB on {profile.gpu_name or 'GPU'}) is below "
        f"minimum {int8_fp16_needed} MiB for '{model_size}'; falling back to CPU (int8)."
    )
    if on_log is not None:
        on_log("WARN", msg)
    return WhisperRuntimePlan(
        device="cpu",
        compute_type="int8",
        gpu_name=profile.gpu_name,
        gpu_vram_mb=detected_vram,
        required_vram_mb=int8_fp16_needed,
        reason=msg,
    )


def _load_whisper_model(
    model_size: str,
    on_log: Callable[[str, str], None] | None = None,
    force_cpu: bool = False,
    *,
    cpu_threads: int = 4,
    num_workers: int = 1,
    device_mode: str = "auto",
    allow_cpu_fallback: bool = False,
    runtime_plan: WhisperRuntimePlan | None = None,
):
    """Instantiate faster-whisper WhisperModel with strict Windows CUDA DLL registration."""
    register_cuda_dll_directories(on_log=on_log)
    from faster_whisper import WhisperModel

    plan = runtime_plan or resolve_whisper_runtime(
        model_size,
        force_cpu=force_cpu,
        on_log=on_log,
        device_mode=device_mode,
        allow_cpu_fallback=allow_cpu_fallback,
    )

    if plan.device == "cpu":
        if not force_cpu and device_mode != "cpu" and on_log is not None:
            on_log(
                "WARN",
                f"{plan.reason} Using explicit CPU fallback (int8, threads={cpu_threads}).",
            )
        return WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
            cpu_threads=cpu_threads,
            num_workers=num_workers,
        )

    if on_log is not None:
        vram_note = f"{plan.gpu_vram_mb} MiB VRAM" if plan.gpu_vram_mb > 0 else "VRAM unknown"
        on_log(
            "INFO",
            f"Initializing Whisper '{model_size}' on CUDA ({plan.compute_type}, "
            f"{plan.gpu_name or 'NVIDIA GPU'}, {vram_note}, threads={cpu_threads}, workers={num_workers}).",
        )
    try:
        return WhisperModel(
            model_size,
            device="cuda",
            compute_type=plan.compute_type,
            cpu_threads=cpu_threads,
            num_workers=num_workers,
        )
    except Exception as exc:
        if not allow_cpu_fallback:
            err_msg = (
                f"CUDA Whisper initialization failed for '{model_size}' ({plan.compute_type}): {exc}. "
                "Automatic silent CPU downgrade is disabled. Fix CUDA 12/cuDNN 9 or enable explicit CPU fallback."
            )
            if on_log is not None:
                on_log("ERROR", err_msg)
            raise CudaInitializationError(err_msg) from exc
        if on_log is not None:
            on_log(
                "WARN",
                f"CUDA Whisper init failed ({exc}); explicit CPU fallback enabled — using CPU (int8).",
            )
        return WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
            cpu_threads=cpu_threads,
            num_workers=num_workers,
        )


def _load_wav_as_float32(wav_path: str):
    """Load a 16-bit PCM WAV file into a mono float32 NumPy array (bypasses PyAV)."""
    import numpy as np

    with wave.open(wav_path, "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise RuntimeError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit: {wav_path}")

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples


def _build_batch_fallback_chain(requested_batch_size: int) -> list[int]:
    """Return strictly decreasing valid batch sizes starting at requested_batch_size."""
    chain = [b for b in sorted(VALID_BATCH_SIZES, reverse=True) if b <= requested_batch_size]
    if not chain:
        return [min(VALID_BATCH_SIZES)]
    return chain


def _invoke_loader(
    loader: Callable[..., Any],
    model_size: str,
    *,
    on_log: Callable[[str, str], None] | None = None,
    force_cpu: bool = False,
    cpu_threads: int = 4,
    num_workers: int = 1,
    device_mode: str = "auto",
    allow_cpu_fallback: bool = False,
) -> Any:
    """Invoke a model loader safely even if test doubles only accept minimal kwargs."""
    candidate_kwargs: dict[str, Any] = {
        "on_log": on_log,
        "force_cpu": force_cpu,
        "cpu_threads": cpu_threads,
        "num_workers": num_workers,
        "device_mode": device_mode,
        "allow_cpu_fallback": allow_cpu_fallback,
    }
    try:
        sig = inspect.signature(loader)
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if accepts_var_kw:
            kwargs = candidate_kwargs
        else:
            kwargs = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
    except (TypeError, ValueError):
        kwargs = {"on_log": on_log, "force_cpu": force_cpu}
    return loader(model_size, **kwargs)


def _extract_confidence(raw_seg: Any) -> float | None:
    avg_lp = getattr(raw_seg, "avg_logprob", None)
    if avg_lp is None:
        return None
    try:
        val = math.exp(float(avg_lp))
        return round(min(1.0, max(0.0, val)), 3)
    except (TypeError, ValueError, OverflowError):
        return None


def _extract_words(raw_seg: Any) -> list[dict[str, Any]]:
    raw_words = getattr(raw_seg, "words", None)
    if not raw_words:
        return []
    words: list[dict[str, Any]] = []
    for item in raw_words:
        word_text = str(getattr(item, "word", "") or "")
        if not word_text:
            continue
        start = round(max(0.0, float(getattr(item, "start", 0.0) or 0.0)), 3)
        end = round(max(start, float(getattr(item, "end", start) or start)), 3)
        prob_raw = getattr(item, "probability", None)
        prob = round(min(1.0, max(0.0, float(prob_raw))), 3) if prob_raw is not None else None
        entry: dict[str, Any] = {"word": word_text, "start": start, "end": end}
        if prob is not None:
            entry["probability"] = prob
        words.append(entry)
    return words


def _call_model_transcribe(
    active_model: Any,
    audio_input: Any,
    config: TranscriptionConfig,
    batch_size: int,
    pipeline_cache: dict[int, Any] | None = None,
):
    """Invoke BatchedInferencePipeline for real WhisperModel or signature-safe FakeModel."""
    language_code = resolve_whisper_language(config.language_label)
    desired_kwargs: dict[str, Any] = {
        "language": language_code,
        "beam_size": config.beam_size,
        "batch_size": batch_size,
        "vad_filter": config.vad_filter,
        "word_timestamps": config.word_timestamps,
        "condition_on_previous_text": config.condition_on_previous_text,
    }

    is_real_whisper = False
    try:
        from faster_whisper import BatchedInferencePipeline, WhisperModel

        is_real_whisper = isinstance(active_model, WhisperModel)
    except Exception:
        BatchedInferencePipeline = None  # type: ignore[assignment]

    if is_real_whisper and BatchedInferencePipeline is not None:
        key = id(active_model)
        pipeline = pipeline_cache.get(key) if pipeline_cache is not None else None
        if pipeline is None:
            pipeline = BatchedInferencePipeline(model=active_model)
            if pipeline_cache is not None:
                pipeline_cache[key] = pipeline
        return pipeline.transcribe(audio_input, **desired_kwargs)

    fn = active_model.transcribe
    try:
        sig = inspect.signature(fn)
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if accepts_var_kw:
            filtered = desired_kwargs
        else:
            filtered = {k: v for k, v in desired_kwargs.items() if k in sig.parameters}
    except (TypeError, ValueError):
        filtered = {"language": language_code, "vad_filter": config.vad_filter}

    return fn(audio_input, **filtered)


def transcribe_array_with_model(
    model: Any,
    audio_input: Any,
    *,
    config: TranscriptionConfig,
    model_loader: Callable[..., Any] | None = None,
    pipeline_cache: dict[int, Any] | None = None,
    on_segment: Callable[[Segment], None] | None = None,
    on_progress: Callable[[float], None] | None = None,
    on_log: Callable[[str, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    time_offset: float = 0.0,
    start_index: int = 1,
) -> tuple[TranscriptionResult, Any, int]:
    """Decode an audio chunk/array with OOM batch-size step-down and single CPU fallback.

    Returns ``(TranscriptionResult, active_model, final_batch_size)`` so callers reusing a
    long-lived WhisperModel across chunks keep both the live model and reduced batch size
    without reloading weights per chunk.
    """
    loader = model_loader or _load_whisper_model
    active_model = model
    cache = pipeline_cache if pipeline_cache is not None else {}

    model_device = str(getattr(getattr(active_model, "model", None), "device", "") or "")
    device_tag = "cpu" if model_device.lower() == "cpu" else "primary"
    tried_configs: set[tuple[str, int]] = set()

    def _run_once(candidate_model: Any, batch_size: int) -> TranscriptionResult:
        raw_segments, info = _call_model_transcribe(
            candidate_model,
            audio_input,
            config=config,
            batch_size=batch_size,
            pipeline_cache=cache,
        )

        detected_lang = str(getattr(info, "language", "") or "")
        lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
        total_duration = max(0.0, float(getattr(info, "duration", 0.0) or 0.0))

        if on_log is not None and detected_lang and time_offset == 0.0:
            on_log(
                "INFO",
                f"Detected language: {detected_lang} (confidence: {lang_prob:.0%})",
            )

        collected: list[Segment] = []
        for raw_seg in raw_segments:
            if is_cancelled is not None and is_cancelled():
                break

            text = str(getattr(raw_seg, "text", "") or "").strip()
            if not text:
                continue

            start_sec = round(max(0.0, float(raw_seg.start) + time_offset), 3)
            end_sec = round(max(start_sec, float(raw_seg.end) + time_offset), 3)

            words = _extract_words(raw_seg) if config.word_timestamps else []
            if words and time_offset != 0.0:
                words = [
                    {
                        **w,
                        "start": round(w["start"] + time_offset, 3),
                        "end": round(w["end"] + time_offset, 3),
                    }
                    for w in words
                ]

            segment = Segment(
                index=start_index + len(collected),
                start_seconds=start_sec,
                end_seconds=end_sec,
                original_text=text,
                khmer_text="",
                status=SegmentStatus.TRANSCRIBED,
                confidence=_extract_confidence(raw_seg),
                words=words,
            )
            collected.append(segment)

            if on_progress is not None and total_duration > 0.0:
                local_end = max(0.0, float(raw_seg.end))
                ratio = min(1.0, max(0.0, local_end / total_duration))
                on_progress(ratio)

        # Emit segments only once an attempt succeeds cleanly so OOM retries never emit duplicates.
        if on_segment is not None:
            for seg in collected:
                on_segment(seg)

        compute_type = str(
            getattr(getattr(candidate_model, "model", None), "compute_type", "")
            or ("int8" if device_tag == "cpu" else "float16")
        )
        return TranscriptionResult(
            segments=collected,
            detected_language=detected_lang,
            language_probability=lang_prob,
            duration_seconds=total_duration,
            runtime_device=device_tag,
            runtime_compute_type=compute_type,
            final_batch_size=batch_size,
        )

    batch_chain = _build_batch_fallback_chain(config.batch_size)
    last_exc: Exception | None = None

    for idx, batch in enumerate(batch_chain):
        cfg_key = (device_tag, batch)
        if cfg_key in tried_configs:
            continue
        tried_configs.add(cfg_key)
        try:
            res = _run_once(active_model, batch)
            return res, active_model, batch
        except Exception as exc:
            last_exc = exc
            if is_cuda_oom_error(exc):
                _release_cuda_memory()
                has_smaller = idx + 1 < len(batch_chain)
                if has_smaller:
                    next_batch = batch_chain[idx + 1]
                    if on_log is not None:
                        on_log(
                            "WARN",
                            f"CUDA out-of-memory at batch_size={batch}; reducing batch_size to {next_batch}.",
                        )
                    continue
                break
            if isinstance(exc, RuntimeError) and _is_cuda_runtime_error(exc):
                break
            raise

    # Only fall back to CPU when explicit CPU fallback is enabled (never silently downgrade).
    if device_tag != "cpu" and last_exc is not None and (
        is_cuda_oom_error(last_exc) or _is_cuda_runtime_error(last_exc)
    ):
        if not config.allow_cpu_fallback:
            err_msg = (
                f"CUDA transcription failed ({last_exc}). "
                "Automatic silent CPU downgrade is disabled; enable 'Allow CPU Fallback' or select CPU in Settings."
            )
            if on_log is not None:
                on_log("ERROR", err_msg)
            raise CudaInitializationError(err_msg) from last_exc

        cpu_batch = batch_chain[-1]
        cpu_key = ("cpu", cpu_batch)
        if cpu_key not in tried_configs:
            tried_configs.add(cpu_key)
            if on_log is not None:
                on_log(
                    "WARN",
                    f"CUDA inference failed ({last_exc}); falling back once to CPU (int8, batch_size={cpu_batch}).",
                )
            _release_cuda_memory()
            cpu_model = _invoke_loader(
                loader,
                config.model_size,
                on_log=on_log,
                force_cpu=True,
                cpu_threads=config.cpu_threads,
                num_workers=config.num_workers,
                device_mode="cpu",
                allow_cpu_fallback=True,
            )
            device_tag = "cpu"
            res = _run_once(cpu_model, cpu_batch)
            return res, cpu_model, cpu_batch

    assert last_exc is not None
    raise last_exc


def transcribe_wav_audio(
    wav_path: str,
    model_size: str = "large-v3-turbo",
    language_label: str = "Auto Detect",
    on_segment: Callable[[Segment], None] | None = None,
    on_progress: Callable[[float], None] | None = None,
    on_log: Callable[[str, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    *,
    batch_size: int = 4,
    beam_size: int = 1,
    cpu_threads: int = 4,
    num_workers: int = 1,
    vad_filter: bool = True,
    word_timestamps: bool = True,
    condition_on_previous_text: bool = True,
    device_mode: str = "auto",
    allow_cpu_fallback: bool = False,
    config: TranscriptionConfig | None = None,
) -> TranscriptionResult:
    """Run Faster-Whisper on a 16kHz mono WAV file and yield timed Segments."""
    cfg = config or TranscriptionConfig(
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

    language_code = resolve_whisper_language(cfg.language_label)
    if on_log is not None:
        lang_desc = language_code if language_code else "auto-detect"
        on_log(
            "INFO",
            f"Loading faster-whisper model '{cfg.model_size}' "
            f"(language={lang_desc}, device={cfg.device_mode}, allow_cpu_fallback={cfg.allow_cpu_fallback}, "
            f"batch_size={cfg.batch_size}, beam_size={cfg.beam_size})...",
        )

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
    if is_cancelled is not None and is_cancelled():
        return TranscriptionResult([], "", 0.0, 0.0)

    if on_log is not None:
        on_log("INFO", "Transcribing audio with faster-whisper...")

    audio_input = _load_wav_as_float32(wav_path) if Path(wav_path).is_file() else wav_path
    result, _active_model, _final_batch = transcribe_array_with_model(
        model,
        audio_input,
        config=cfg,
        model_loader=_load_whisper_model,
        on_segment=on_segment,
        on_progress=on_progress,
        on_log=on_log,
        is_cancelled=is_cancelled,
    )
    return result
