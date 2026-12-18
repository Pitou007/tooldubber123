"""Runtime dependency verification: Python packages, bundled assets, FFmpeg, and CUDA."""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass, field
from pathlib import Path

from app.version import APP_NAME, APP_VERSION, MIN_NVIDIA_DRIVER_CUDA12
from config.settings import get_resource_path, get_writable_data_root
from infrastructure.ffmpeg_runner import discover_ffmpeg_binaries
from infrastructure.hardware import (
    CudaCompatibilityReport,
    HardwareProfile,
    check_cuda_compatibility,
    detect_hardware_profile,
)
from utils.ffmpeg_helper import check_ffmpeg_tools

REQUIRED_PYTHON_MODULES: tuple[tuple[str, str], ...] = (
    ("PySide6", "Desktop Qt6 UI"),
    ("faster_whisper", "Speech-to-text ASR"),
    ("ctranslate2", "Whisper inference backend"),
    ("sqlalchemy", "SQLite persistence"),
    ("yaml", "YAML configuration loader"),
    ("httpx", "HTTP API & page client"),
    ("edge_tts", "Khmer Edge TTS"),
    ("docx", "DOCX importer"),
    ("pypdf", "PDF importer"),
    ("bs4", "HTML story parser"),
    ("trafilatura", "Article text extractor"),
)

REQUIRED_BUNDLED_ASSETS: tuple[str, ...] = (
    "config/performance.yaml",
    "prompts/translate.txt",
    "assets/hakz_tool.ico",
)


@dataclass(slots=True)
class DependencyVerificationReport:
    """Comprehensive pre-flight / About diagnostics report for clean-machine verification."""

    app_name: str
    app_version: str
    python_version: str
    frozen: bool
    missing_modules: list[str] = field(default_factory=list)
    missing_assets: list[str] = field(default_factory=list)
    ffmpeg_ok: bool = False
    ffmpeg_path: str = ""
    ffprobe_path: str = ""
    ffmpeg_discovery_source: str = "missing"
    ffmpeg_version: str = ""
    hardware: HardwareProfile | None = None
    cuda_report: CudaCompatibilityReport | None = None
    writable_data_dir: str = ""
    verified_gpu_active: bool = False
    verified_device: str = ""
    verified_compute_type: str = ""

    @property
    def all_core_ready(self) -> bool:
        return not self.missing_modules and not self.missing_assets

    def active_device_label(self) -> str:
        """Return verified active processing device label; never claim GPU active from detection alone."""
        gpu_name = self.hardware.gpu_name if self.hardware else "NVIDIA GPU"
        cpu_name = self.hardware.cpu_name if self.hardware else "CPU"
        if self.verified_gpu_active:
            compute = self.verified_compute_type or (
                self.hardware.recommended_compute_type if self.hardware else "float16"
            )
            return f"GPU: {gpu_name} (CUDA, {compute})"
        return f"CPU: {cpu_name} (int8)"

    def to_summary_text(self) -> str:
        hw = self.hardware
        gpu_detect_line = (
            f"{hw.gpu_name} ({hw.gpu_vram_mb} MiB, driver {hw.gpu_driver_version or 'unknown'})"
            if hw and hw.gpu_vram_mb > 0
            else (hw.gpu_name if hw else "Unknown")
        )
        cublas_line = "Available (cublas64_12.dll)" if hw and hw.cublas_available else "MISSING (cublas64_12.dll)"
        cudnn_line = "Available (cuDNN 9)" if hw and hw.cudnn_available else "MISSING (cuDNN 9)"
        ct2_count = hw.ctranslate2_cuda_devices if hw else 0
        dll_dirs = ", ".join(hw.cuda_dll_dirs) if hw and hw.cuda_dll_dirs else "None registered"
        if self.verified_gpu_active:
            inference_line = (
                f"Verified GPU inference succeeded -> {self.active_device_label()}"
            )
        elif self.cuda_report and self.cuda_report.compatible:
            inference_line = (
                "Not yet tested (GPU libraries detected, but GPU acceleration is NOT reported "
                "active until model load + inference test succeeds)"
            )
        else:
            inference_line = "GPU unavailable -> CPU (int8) fallback active"

        lines = [
            f"{self.app_name} v{self.app_version} ({'Packaged EXE' if self.frozen else 'Source'}) | Python {self.python_version}",
            f"Core Python Packages: {'All present' if not self.missing_modules else 'Missing: ' + ', '.join(self.missing_modules)}",
            f"Bundled Assets: {'All present' if not self.missing_assets else 'Missing: ' + ', '.join(self.missing_assets)}",
            (
                f"FFmpeg ({self.ffmpeg_discovery_source}): {self.ffmpeg_version} [{self.ffmpeg_path}]"
                if self.ffmpeg_ok
                else f"FFmpeg: NOT FOUND ({self.ffmpeg_version})"
            ),
            f"FFprobe: {self.ffprobe_path or 'Not found'}",
            f"1. NVIDIA GPU Detection: {gpu_detect_line}",
            f"2. CUDA 12 cuBLAS DLL: {cublas_line}",
            f"3. cuDNN 9 DLL: {cudnn_line}",
            f"4. CTranslate2 CUDA Device Count: {ct2_count}",
            f"5. Windows DLL Directories (os.add_dll_directory): {dll_dirs}",
            f"6. Faster-Whisper GPU Inference Verification: {inference_line}",
            f"Active Processing Device: {self.active_device_label()}",
            f"CUDA Compatibility Summary: {self.cuda_report.summary if self.cuda_report else 'Unknown'}",
            f"NVIDIA Driver Requirement: >= {MIN_NVIDIA_DRIVER_CUDA12} (user-installed; drivers are not bundled)",
            f"User Data Directory: {self.writable_data_dir}",
        ]
        return "\n".join(lines)


def verify_application_dependencies(
    *,
    verified_gpu_active: bool = False,
    verified_device: str = "",
    verified_compute_type: str = "",
) -> DependencyVerificationReport:
    """Verify Python modules, bundled resources, FFmpeg discovery, and CUDA compatibility."""
    missing_mods: list[str] = []
    for mod_name, label in REQUIRED_PYTHON_MODULES:
        try:
            importlib.import_module(mod_name)
        except Exception:
            missing_mods.append(f"{mod_name} ({label})")

    missing_assets: list[str] = []
    for rel in REQUIRED_BUNDLED_ASSETS:
        resolved = get_resource_path(rel)
        if not Path(resolved).is_file():
            missing_assets.append(rel)

    ff_path, fp_path, src = discover_ffmpeg_binaries()
    ff_ok, ff_ver, fp_ver_path = check_ffmpeg_tools()
    profile = detect_hardware_profile()
    cuda_rep = check_cuda_compatibility(profile, min_driver=MIN_NVIDIA_DRIVER_CUDA12)

    return DependencyVerificationReport(
        app_name=APP_NAME,
        app_version=APP_VERSION,
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        frozen=bool(getattr(sys, "frozen", False)),
        missing_modules=missing_mods,
        missing_assets=missing_assets,
        ffmpeg_ok=ff_ok,
        ffmpeg_path=ff_path,
        ffprobe_path=fp_path or fp_ver_path,
        ffmpeg_discovery_source=src,
        ffmpeg_version=ff_ver,
        hardware=profile,
        cuda_report=cuda_rep,
        writable_data_dir=str(get_writable_data_root()),
        verified_gpu_active=verified_gpu_active,
        verified_device=verified_device,
        verified_compute_type=verified_compute_type,
    )
