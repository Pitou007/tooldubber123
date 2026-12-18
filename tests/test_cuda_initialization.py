"""Tests for Windows CUDA DLL registration (os.add_dll_directory), strict fallback policy & Test GPU."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.transcriber import (
    CudaInitializationError,
    TranscriptionConfig,
    _load_whisper_model,
    resolve_whisper_runtime,
    transcribe_wav_audio,
)
from infrastructure import cuda_runtime
from infrastructure.hardware import HardwareProfile


def test_cuda_dll_discovery_registers_and_keeps_handles_alive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_cuda_bin = tmp_path / "CUDA" / "v12.4" / "bin"
    fake_cuda_bin.mkdir(parents=True)
    (fake_cuda_bin / "cublas64_12.dll").write_bytes(b"dll")

    fake_cudnn_bin = tmp_path / "CUDNN" / "v9.1" / "bin" / "12.4"
    fake_cudnn_bin.mkdir(parents=True)
    (fake_cudnn_bin / "cudnn_ops64_9.dll").write_bytes(b"dll")

    monkeypatch.setenv("HAKZ_CUDA_DIR", str(fake_cuda_bin))
    monkeypatch.setenv("HAKZ_CUDNN_DIR", str(fake_cudnn_bin))

    found_dirs = cuda_runtime.discover_cuda_dll_directories()
    if sys.platform == "win32":
        assert fake_cuda_bin.resolve() in found_dirs
        assert fake_cudnn_bin.resolve() in found_dirs

    added_paths: list[str] = []
    closed_called: list[bool] = []

    class FakeHandle:
        def close(self) -> None:
            closed_called.append(True)

    monkeypatch.setattr(os, "add_dll_directory", lambda p: added_paths.append(p) or FakeHandle(), raising=False)
    monkeypatch.setattr(cuda_runtime, "_REGISTERED_DIRS", [])
    monkeypatch.setattr(cuda_runtime, "_DLL_DIRECTORY_HANDLES", [])

    reg = cuda_runtime.register_cuda_dll_directories(extra_dirs=(fake_cuda_bin, fake_cudnn_bin))
    assert str(fake_cuda_bin.resolve()) in reg
    assert str(fake_cudnn_bin.resolve()) in reg
    assert len(cuda_runtime._DLL_DIRECTORY_HANDLES) >= 2
    assert not closed_called  # Handles remain open for app lifetime!


def test_initialize_cuda_runtime_reports_versions_and_exact_missing_dlls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cuda_runtime,
        "_locate_and_load_dll",
        lambda _names, _dirs: (False, "", ""),
    )
    logs: list[tuple[str, str]] = []
    diag = cuda_runtime.initialize_cuda_runtime(on_log=lambda l, m: logs.append((l, m)))
    report = diag.format_diagnostic_report()

    assert diag.ctranslate2_version != ""
    assert diag.faster_whisper_version != ""
    assert "cublas64_12.dll" in report
    assert "cudnn" in report.lower()
    if diag.cuda_device_count > 0:
        assert not diag.cuda_ready
        assert any("cublas64_12.dll" in item for item in diag.missing_dlls)
        assert any(lvl == "ERROR" and "cublas64_12.dll" in msg for lvl, msg in logs)


def test_never_silently_downgrades_to_cpu_when_cuda_fails_unless_explicit() -> None:
    broken_gpu = HardwareProfile(
        os_name="Windows",
        os_version="11",
        python_version="3.14.0",
        cpu_name="Intel Core i7",
        cpu_generation="13th Gen (i7)",
        cpu_cores=10,
        cpu_threads=20,
        ram_total_gb=16.0,
        gpu_name="NVIDIA GeForce RTX 4050 Laptop GPU",
        gpu_vram_mb=6141,
        ctranslate2_cuda_devices=1,
        cublas_available=False,
        cudnn_available=False,
        cuda_ready=False,
        missing_cuda_dlls=(
            "cublas64_12.dll (CUDA Toolkit 12.x / nvidia-cublas-cu12)",
            "cudnn_ops64_9.dll / cudnn64_9.dll (cuDNN 9.x / nvidia-cudnn-cu12)",
        ),
    )

    # Strict default: raises CudaInitializationError instead of silently dropping to CPU
    with pytest.raises(CudaInitializationError, match="cublas64_12.dll"):
        resolve_whisper_runtime("large-v3-turbo", hardware=broken_gpu, allow_cpu_fallback=False)

    # Explicit CPU fallback option: allowed & uses CPU (int8) without touching quality settings
    cfg = TranscriptionConfig(model_size="large-v3-turbo", batch_size=4, allow_cpu_fallback=True)
    assert cfg.beam_size == 1 and cfg.vad_filter is True and cfg.word_timestamps is True
    plan = resolve_whisper_runtime("large-v3-turbo", hardware=broken_gpu, allow_cpu_fallback=True)
    assert plan.device == "cpu"
    assert plan.compute_type == "int8"


def test_runtime_cublas_failure_raises_without_explicit_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingCudaModel:
        def transcribe(self, _audio, **_kw):
            def _boom():
                raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
                yield  # pragma: no cover

            return _boom(), SimpleNamespace(language="zh", language_probability=0.9, duration=1.0)

    monkeypatch.setattr(
        "core.transcriber._load_whisper_model",
        lambda *_a, **_kw: FailingCudaModel(),
    )
    with pytest.raises(CudaInitializationError, match="cublas64_12.dll"):
        transcribe_wav_audio("mock.wav", allow_cpu_fallback=False)


def test_gpu_inference_test_only_claims_active_after_real_inference_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cuda_runtime,
        "initialize_cuda_runtime",
        lambda on_log=None: cuda_runtime.CudaInitStatus(
            python_version="3.14.0",
            ctranslate2_version="4.9.3",
            faster_whisper_version="1.2.1",
            cuda_device_count=1,
            supported_compute_types=["float16", "int8"],
            missing_dlls=["cublas64_12.dll"],
            cublas_loaded=False,
            cudnn_loaded=False,
            cuda_ready=False,
            gpu_name="RTX 4050",
            gpu_vram_mb=6141,
        ),
    )
    res_fail = cuda_runtime.test_whisper_gpu_inference(
        model_size="large-v3-turbo",
        allow_cpu_fallback=False,
    )
    assert res_fail.success is False
    assert res_fail.verified_gpu_active is False
    assert res_fail.actual_device == "none"

    # Now simulate real CUDA DLLs ready + successful real inference
    monkeypatch.setattr(
        cuda_runtime,
        "initialize_cuda_runtime",
        lambda on_log=None: cuda_runtime.CudaInitStatus(
            python_version="3.14.0",
            ctranslate2_version="4.9.3",
            faster_whisper_version="1.2.1",
            cuda_device_count=1,
            supported_compute_types=["float16", "int8"],
            cublas_loaded=True,
            cudnn_loaded=True,
            cuda_ready=True,
            gpu_name="NVIDIA GeForce RTX 4050 Laptop GPU",
            gpu_vram_mb=6141,
        ),
    )

    class FakeCudaWhisperModel:
        def __init__(self, model_size, device="cuda", compute_type="float16", **_kw) -> None:
            assert model_size == "large-v3-turbo"
            assert device == "cuda"
            assert compute_type == "float16"

        def transcribe(self, pcm, **_kw):
            assert len(pcm) == 8000
            return iter([]), SimpleNamespace(language="zh", language_probability=0.95, duration=0.5)

    import faster_whisper

    monkeypatch.setattr(faster_whisper, "WhisperModel", FakeCudaWhisperModel)
    res_ok = cuda_runtime.test_whisper_gpu_inference(
        model_size="large-v3-turbo",
        allow_cpu_fallback=False,
    )
    assert res_ok.success is True
    assert res_ok.verified_gpu_active is True
    assert res_ok.actual_device == "cuda"
    assert res_ok.actual_compute_type == "float16"
