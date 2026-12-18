"""Release readiness tests: icon, version, frozen paths, FFmpeg discovery, CUDA checks & docs."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from app.version import APP_NAME, APP_VERSION, MIN_NVIDIA_DRIVER_CUDA12
from config.logging_config import get_default_logs_dir
from config.settings import get_project_root, get_resource_path, get_writable_data_root
from infrastructure.dependencies import verify_application_dependencies
from infrastructure.ffmpeg_runner import discover_ffmpeg_binaries, require_ffmpeg
from infrastructure.hardware import HardwareProfile, check_cuda_compatibility


def test_version_icon_and_release_documentation_files_present() -> None:
    root = Path(__file__).resolve().parent.parent
    assert APP_NAME == "Hakz Tool"
    assert APP_VERSION == "1.0.0"

    ico = root / "assets" / "hakz_tool.ico"
    assert ico.is_file() and ico.stat().st_size > 1000
    # Valid ICO header: reserved=0, type=1, count>=3
    raw = ico.read_bytes()
    assert raw[:4] == b"\x00\x00\x01\x00"

    for rel in (
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "docs/USER_GUIDE.md",
        "docs/INSTALLER_GUIDE.md",
        "docs/TROUBLESHOOTING.md",
        ".env.example",
        "config/performance.yaml",
        "prompts/translate.txt",
        "hakz_tool.spec",
        "installer/hakz_tool.iss",
        "installer/version_info.txt",
        "scripts/build_release.ps1",
    ):
        assert (root / rel).is_file(), f"Missing release artifact file: {rel}"


def test_frozen_paths_resolve_writable_appdata_instead_of_install_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.frozen", True, raising=False)
    monkeypatch.setattr("sys._MEIPASS", str(tmp_path / "bundle"), raising=False)
    (tmp_path / "bundle" / "prompts").mkdir(parents=True)
    (tmp_path / "bundle" / "prompts" / "translate.txt").write_text("prompt", encoding="utf-8")

    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    monkeypatch.delenv("HAKZ_DATA_DIR", raising=False)

    assert get_project_root() == tmp_path / "bundle"
    assert get_resource_path("prompts/translate.txt") == tmp_path / "bundle" / "prompts" / "translate.txt"
    assert get_writable_data_root() == tmp_path / "Roaming" / "HakzTool"
    assert get_default_logs_dir() == tmp_path / "Roaming" / "HakzTool" / "logs"


def test_ffmpeg_discovery_works_without_path_and_raises_clearly_when_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    monkeypatch.delenv("HAKZ_FFMPEG_PATH", raising=False)

    ff_none, _fp_none, src_none = discover_ffmpeg_binaries(search_system_locations=False)
    assert ff_none == ""
    assert src_none == "missing"

    fake_bin = tmp_path / "portable_ffmpeg"
    fake_bin.mkdir()
    fake_ff = fake_bin / "ffmpeg.exe"
    fake_fp = fake_bin / "ffprobe.exe"
    fake_ff.write_bytes(b"exe")
    fake_fp.write_bytes(b"exe")

    ff_found, fp_found, src_found = discover_ffmpeg_binaries(extra_dirs=(fake_bin,))
    assert Path(ff_found) == fake_ff
    assert Path(fp_found) == fake_fp
    assert src_found == "bundled"

    monkeypatch.setenv("HAKZ_FFMPEG_PATH", str(fake_ff))
    assert Path(require_ffmpeg()) == fake_ff


def test_cuda_compatibility_checks_cuda_and_cpu_fallback() -> None:
    cuda_ok_prof = HardwareProfile(
        os_name="Windows",
        os_version="10",
        python_version="3.11.0",
        cpu_name="Intel Core i7",
        cpu_generation="13th Gen",
        cpu_cores=10,
        cpu_threads=20,
        ram_total_gb=16.0,
        gpu_name="NVIDIA GeForce RTX 4050 Laptop GPU",
        gpu_vram_mb=6144,
        gpu_driver_version="555.97",
        ctranslate2_cuda_devices=1,
        cublas_available=True,
        cudnn_available=True,
        cuda_ready=True,
        recommended_device="cuda",
        recommended_compute_type="float16",
    )
    rep_ok = check_cuda_compatibility(cuda_ok_prof, min_driver=MIN_NVIDIA_DRIVER_CUDA12)
    assert rep_ok.compatible is True
    assert rep_ok.driver_meets_minimum is True

    missing_cublas_prof = HardwareProfile(
        os_name="Windows",
        os_version="10",
        python_version="3.11.0",
        cpu_name="Intel Core i7",
        cpu_generation="13th Gen",
        cpu_cores=10,
        cpu_threads=20,
        ram_total_gb=16.0,
        gpu_name="NVIDIA GeForce RTX 4050 Laptop GPU",
        gpu_vram_mb=6144,
        gpu_driver_version="510.10",
        ctranslate2_cuda_devices=1,
        cublas_available=False,
        cudnn_available=True,
        cuda_ready=False,
        recommended_device="cpu",
        recommended_compute_type="int8",
    )
    rep_fallback = check_cuda_compatibility(missing_cublas_prof, min_driver=MIN_NVIDIA_DRIVER_CUDA12)
    assert rep_fallback.compatible is False
    assert rep_fallback.driver_meets_minimum is False
    assert "CPU (int8)" in rep_fallback.summary
    assert "never packages NVIDIA drivers" in rep_fallback.guidance


def test_dependency_verification_report() -> None:
    report = verify_application_dependencies()
    assert report.all_core_ready is True
    summary = report.to_summary_text()
    assert APP_NAME in summary
    assert APP_VERSION in summary
    assert MIN_NVIDIA_DRIVER_CUDA12 in summary
    assert "1. NVIDIA GPU Detection:" in summary
    assert "2. CUDA 12 cuBLAS DLL:" in summary
    assert "3. cuDNN 9 DLL:" in summary
    assert "4. CTranslate2 CUDA Device Count:" in summary
    assert "5. Windows DLL Directories (os.add_dll_directory):" in summary
    assert "6. Faster-Whisper GPU Inference Verification:" in summary
    # Without inference verification, active device must report CPU (int8), not active GPU
    assert "Active Processing Device: CPU:" in summary

    verified_report = verify_application_dependencies(
        verified_gpu_active=True,
        verified_device="cuda",
        verified_compute_type="float16",
    )
    assert "Active Processing Device: GPU:" in verified_report.to_summary_text()


def test_troubleshooting_doc_contains_cuda_diagnostic_procedure() -> None:
    root = Path(__file__).resolve().parent.parent
    doc = (root / "docs" / "TROUBLESHOOTING.md").read_text(encoding="utf-8")
    for required in (
        "About -> Verify Dependencies",
        "cublas64_12.dll",
        "cuDNN 9",
        "os.add_dll_directory()",
        "GPU: NVIDIA RTX 4050 (CUDA, float16)",
        "CPU: Intel Core i7 (int8)",
    ):
        assert required in doc
