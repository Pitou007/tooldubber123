"""Dynamic CPU, RAM, NVIDIA GPU, VRAM, and CUDA/cuDNN diagnostics."""

from __future__ import annotations

import ctypes
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass


@dataclass(slots=True)
class HardwareProfile:
    """Detected host hardware and Faster-Whisper/CTranslate2 CUDA readiness."""

    os_name: str
    os_version: str
    python_version: str
    cpu_name: str
    cpu_generation: str
    cpu_cores: int
    cpu_threads: int
    ram_total_gb: float
    gpu_name: str = "None detected"
    gpu_vram_mb: int = 0
    gpu_driver_version: str = ""
    ctranslate2_cuda_devices: int = 0
    cublas_available: bool = False
    cudnn_available: bool = False
    cuda_ready: bool = False
    cuda_dll_dirs: tuple[str, ...] = ()
    missing_cuda_dlls: tuple[str, ...] = ()
    recommended_device: str = "cpu"
    recommended_compute_type: str = "int8"

    @property
    def gpu_vram_gb(self) -> float:
        """Return detected VRAM in GiB rounded to 2 decimals."""
        return round(self.gpu_vram_mb / 1024.0, 2) if self.gpu_vram_mb > 0 else 0.0


def _subprocess_flags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


def parse_cpu_generation(cpu_name: str) -> str:
    """Extract CPU generation label (e.g., '13th Gen Intel Core i7') from model string."""
    text = (cpu_name or "").strip()
    if not text:
        return "Unknown"

    gen_match = re.search(r"(\d+(?:st|nd|rd|th)\s+Gen)", text, re.IGNORECASE)
    brand_match = re.search(r"(i[3579]|Ryzen\s+\d|Core\s+Ultra\s+\d)", text, re.IGNORECASE)
    if gen_match and brand_match:
        return f"{gen_match.group(1)} ({brand_match.group(1)})"
    if gen_match:
        return gen_match.group(1)

    # Fallback for Intel Core i7-13650HX without '13th Gen' prefix
    model_num = re.search(r"i[3579]-(\d{4,5})", text, re.IGNORECASE)
    if model_num:
        digits = model_num.group(1)
        gen_num = digits[:2] if len(digits) >= 5 else digits[:1]
        return f"{gen_num}th Gen"
    return "Unknown"


def _detect_cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if str(val).strip():
                    return str(val).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def _detect_ram_gb() -> float:
    if sys.platform == "win32":
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return round(status.ullTotalPhys / (1024**3), 2)

    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024**2), 2)
    except OSError:
        pass
    return 0.0


def _detect_nvidia_gpu() -> tuple[str, int, str]:
    """Query GPU name, exact VRAM (MiB), and driver via nvidia-smi."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi and sys.platform == "win32":
        candidate = r"C:\Windows\System32\nvidia-smi.exe"
        if os.path.isfile(candidate):
            nvidia_smi = candidate
    if not nvidia_smi:
        return "None detected", 0, ""

    try:
        res = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
            creationflags=_subprocess_flags(),
        )
        if res.returncode != 0 or not res.stdout.strip():
            return "None detected", 0, ""
        first_line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 3:
            name = parts[0]
            try:
                vram_mb = int(float(parts[1]))
            except ValueError:
                vram_mb = 0
            driver = parts[2]
            return name, vram_mb, driver
    except (OSError, subprocess.SubprocessError):
        pass
    return "None detected", 0, ""


def _can_load_dll(names: tuple[str, ...]) -> bool:
    if sys.platform != "win32":
        return True
    for dll_name in names:
        try:
            ctypes.WinDLL(dll_name)
            return True
        except OSError:
            continue
    return False


def detect_hardware_profile() -> HardwareProfile:
    """Inspect CPU generation, RAM, NVIDIA GPU VRAM, and CTranslate2 CUDA readiness."""
    from infrastructure.cuda_runtime import register_cuda_dll_directories

    registered_dirs = tuple(register_cuda_dll_directories())

    cpu_name = _detect_cpu_name()
    cpu_gen = parse_cpu_generation(cpu_name)
    threads = os.cpu_count() or 1
    cores = max(1, threads // 2) if threads >= 4 else threads
    ram_gb = _detect_ram_gb()
    gpu_name, gpu_vram_mb, gpu_driver = _detect_nvidia_gpu()

    cuda_devices = 0
    try:
        import ctranslate2

        cuda_devices = int(ctranslate2.get_cuda_device_count())
    except Exception:
        cuda_devices = 0

    cublas_ok = _can_load_dll(("cublas64_12.dll",))
    cudnn_ok = _can_load_dll(
        ("cudnn_ops64_9.dll", "cudnn64_9.dll", "cudnn_ops_infer64_8.dll", "cudnn64_8.dll")
    )
    missing_dlls: list[str] = []
    if not cublas_ok:
        missing_dlls.append("cublas64_12.dll (CUDA Toolkit 12.x / nvidia-cublas-cu12)")
    if not cudnn_ok:
        missing_dlls.append("cudnn_ops64_9.dll / cudnn64_9.dll (cuDNN 9.x / nvidia-cudnn-cu12)")
    cuda_ready = cuda_devices > 0 and cublas_ok and cudnn_ok

    if cuda_ready:
        rec_device = "cuda"
        rec_compute = "float16" if gpu_vram_mb >= 4096 else "int8_float16"
    else:
        rec_device = "cpu"
        rec_compute = "int8"

    return HardwareProfile(
        os_name=platform.system(),
        os_version=platform.version(),
        python_version=platform.python_version(),
        cpu_name=cpu_name,
        cpu_generation=cpu_gen,
        cpu_cores=cores,
        cpu_threads=threads,
        ram_total_gb=ram_gb,
        gpu_name=gpu_name,
        gpu_vram_mb=gpu_vram_mb,
        gpu_driver_version=gpu_driver,
        ctranslate2_cuda_devices=cuda_devices,
        cublas_available=cublas_ok,
        cudnn_available=cudnn_ok,
        cuda_ready=cuda_ready,
        cuda_dll_dirs=registered_dirs,
        missing_cuda_dlls=tuple(missing_dlls),
        recommended_device=rec_device,
        recommended_compute_type=rec_compute,
    )


def format_hardware_summary(profile: HardwareProfile) -> str:
    """Return a concise single-line hardware & CUDA summary for logs/UI."""
    gpu_part = (
        f"{profile.gpu_name} ({profile.gpu_vram_mb} MiB, driver {profile.gpu_driver_version})"
        if profile.gpu_vram_mb > 0
        else profile.gpu_name
    )
    cuda_state = (
        f"CUDA Ready ({profile.recommended_compute_type})"
        if profile.cuda_ready
        else f"CPU fallback (cuBLAS={profile.cublas_available}, cuDNN={profile.cudnn_available})"
    )
    return (
        f"CPU: {profile.cpu_name} [{profile.cpu_generation}] | "
        f"RAM: {profile.ram_total_gb:.2f} GB | GPU: {gpu_part} | ASR: {cuda_state}"
    )


@dataclass(slots=True)
class CudaCompatibilityReport:
    """Driver & runtime DLL compatibility diagnosis for Faster-Whisper/CTranslate2."""

    compatible: bool
    driver_version: str
    min_required_driver: str
    driver_meets_minimum: bool
    ctranslate2_cuda_devices: int
    cublas_available: bool
    cudnn_available: bool
    fallback_mode: str
    summary: str
    guidance: str


def _parse_driver_tuple(ver: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", ver or "")
    return tuple(int(n) for n in nums[:3])


def check_cuda_compatibility(
    profile: HardwareProfile,
    *,
    min_driver: str = "525.60",
) -> CudaCompatibilityReport:
    """Evaluate NVIDIA driver version + CUDA 12/cuDNN DLL compatibility without bundling drivers."""
    parsed_drv = _parse_driver_tuple(profile.gpu_driver_version)
    parsed_min = _parse_driver_tuple(min_driver)
    driver_ok = bool(parsed_drv and parsed_drv >= parsed_min)

    compatible = (
        profile.ctranslate2_cuda_devices > 0
        and driver_ok
        and profile.cublas_available
        and profile.cudnn_available
    )

    if compatible:
        summary = (
            f"CUDA compatible: {profile.gpu_name} ({profile.gpu_vram_mb} MiB), "
            f"NVIDIA driver {profile.gpu_driver_version} (>= {min_driver}), "
            f"compute={profile.recommended_compute_type}."
        )
        guidance = (
            "CUDA 12 / cuDNN 9 libraries detected; verify model loading and inference "
            "via Test GPU before reporting active GPU acceleration."
        )
    elif profile.ctranslate2_cuda_devices <= 0 and profile.gpu_vram_mb <= 0:
        summary = "No NVIDIA CUDA GPU detected; using CPU (int8) mode."
        guidance = "No action required on CPU-only PCs."
    else:
        issues: list[str] = []
        if not driver_ok:
            issues.append(
                f"NVIDIA driver '{profile.gpu_driver_version or 'missing'}' is below required CUDA 12 minimum {min_driver}"
            )
        if not profile.cublas_available:
            issues.append("missing cublas64_12.dll (CUDA Toolkit 12.x)")
        if not profile.cudnn_available:
            issues.append("missing cuDNN 8/9 runtime DLL")
        summary = f"CUDA unavailable ({'; '.join(issues) or 'not initialized'}); using safe CPU (int8) fallback."
        guidance = (
            f"Hakz Tool never packages NVIDIA drivers. For RTX GPU acceleration, install NVIDIA driver >= {min_driver}, "
            "CUDA 12.x cuBLAS (cublas64_12.dll), and cuDNN 9.x on your Windows system."
        )

    return CudaCompatibilityReport(
        compatible=compatible,
        driver_version=profile.gpu_driver_version,
        min_required_driver=min_driver,
        driver_meets_minimum=driver_ok,
        ctranslate2_cuda_devices=profile.ctranslate2_cuda_devices,
        cublas_available=profile.cublas_available,
        cudnn_available=profile.cudnn_available,
        fallback_mode=f"{profile.recommended_device} ({profile.recommended_compute_type})",
        summary=summary,
        guidance=guidance,
    )
