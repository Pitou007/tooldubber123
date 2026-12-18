"""Windows CUDA 12 / cuDNN 9 DLL discovery, lifetime registration, and real Whisper GPU verification."""

from __future__ import annotations

import ctypes
import importlib.metadata
import os
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.version import MIN_NVIDIA_DRIVER_CUDA12

# Process-lifetime handles returned by os.add_dll_directory() on Windows.
# Never close these during app execution or Windows drops the search paths.
_LOCK = threading.Lock()
_DLL_DIRECTORY_HANDLES: list[Any] = []
_REGISTERED_DIRS: list[str] = []

_CUBLAS_DLLS: tuple[str, ...] = ("cublas64_12.dll", "cublasLt64_12.dll")
_CUDNN9_DLLS: tuple[str, ...] = (
    "cudnn_ops64_9.dll",
    "cudnn64_9.dll",
    "cudnn_cnn64_9.dll",
)
_CUDNN8_DLLS: tuple[str, ...] = ("cudnn_ops_infer64_8.dll", "cudnn64_8.dll")


class CudaInitializationError(RuntimeError):
    """Raised when CUDA initialization fails and explicit CPU fallback is disabled."""

    def __init__(
        self,
        message: str,
        *,
        missing_dlls: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.missing_dlls = list(missing_dlls or [])


@dataclass(slots=True)
class CudaInitStatus:
    """Exact Windows CUDA 12 / cuDNN / CTranslate2 initialization diagnostic result."""

    python_version: str
    ctranslate2_version: str
    faster_whisper_version: str
    cuda_device_count: int
    supported_compute_types: list[str] = field(default_factory=list)
    discovered_dirs: list[str] = field(default_factory=list)
    registered_dirs: list[str] = field(default_factory=list)
    found_dlls: dict[str, str] = field(default_factory=dict)
    missing_dlls: list[str] = field(default_factory=list)
    cublas_loaded: bool = False
    cudnn_loaded: bool = False
    cuda_ready: bool = False
    nvidia_driver_version: str = ""
    gpu_name: str = ""
    gpu_vram_mb: int = 0
    error_detail: str = ""

    def format_diagnostic_report(self) -> str:
        lines = [
            f"Python: {self.python_version} | CTranslate2: {self.ctranslate2_version} | Faster-Whisper: {self.faster_whisper_version}",
            f"ctranslate2.get_cuda_device_count(): {self.cuda_device_count}"
            + (
                f" ({self.gpu_name}, {self.gpu_vram_mb} MiB, driver {self.nvidia_driver_version})"
                if self.gpu_name and self.gpu_name != "None detected"
                else ""
            ),
            f"CTranslate2 CUDA compute types: {', '.join(self.supported_compute_types) or 'None'}",
            f"Registered DLL directories (os.add_dll_directory): {len(self.registered_dirs)}",
        ]
        for d in self.registered_dirs:
            lines.append(f"  + {d}")
        lines.append(
            f"CUDA 12 cuBLAS (cublas64_12.dll): {'Loaded (' + self.found_dlls.get('cublas64_12.dll', 'OK') + ')' if self.cublas_loaded else 'MISSING'}"
        )
        cudnn_hit = next(
            (f"{k} -> {v}" for k, v in self.found_dlls.items() if "cudnn" in k.lower()),
            "OK" if self.cudnn_loaded else "MISSING",
        )
        lines.append(f"cuDNN 9 runtime: {'Loaded (' + cudnn_hit + ')' if self.cudnn_loaded else 'MISSING'}")
        if self.missing_dlls:
            lines.append("Missing required DLLs / dependencies:")
            for item in self.missing_dlls:
                lines.append(f"  - {item}")
            lines.append(
                f"Required fix: Install NVIDIA Driver >= {MIN_NVIDIA_DRIVER_CUDA12} + CUDA 12 cuBLAS + cuDNN 9 "
                "(e.g. 'pip install nvidia-cublas-cu12 nvidia-cudnn-cu12' or official NVIDIA CUDA Toolkit 12 + cuDNN 9)."
            )
        if self.error_detail:
            lines.append(f"Detail: {self.error_detail}")
        return "\n".join(lines)


@dataclass(slots=True)
class GpuInferenceTestResult:
    """Result of an actual model load + test transcription run (never fabricated)."""

    success: bool
    verified_gpu_active: bool
    model_size: str
    actual_device: str
    actual_compute_type: str
    elapsed_seconds: float
    diagnostic: CudaInitStatus
    message: str


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "not installed"


def _dir_contains_cuda_dll(folder: Path) -> bool:
    if not folder.is_dir():
        return False
    targets = (*_CUBLAS_DLLS, *_CUDNN9_DLLS, *_CUDNN8_DLLS, "cudart64_12.dll")
    return any((folder / dll).is_file() for dll in targets)


def discover_cuda_dll_directories() -> list[Path]:
    """Discover real existing Windows directories containing CUDA 12 cuBLAS / cuDNN DLLs."""
    if sys.platform != "win32":
        return []

    raw_candidates: list[Path] = []

    # 1. User environment overrides
    for var in ("HAKZ_CUDA_DIR", "HAKZ_CUDNN_DIR", "CUDA_PATH", "CUDNN_PATH"):
        val = os.environ.get(var, "").strip()
        if val:
            p = Path(val)
            raw_candidates.extend([p, p / "bin"])

    # 2. Installed Python `nvidia` wheel DLL directories (venv / site-packages / PyInstaller bundle)
    site_roots: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        site_roots.extend([exe_dir, exe_dir / "_internal"])
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            site_roots.append(Path(meipass))
    for entry in sys.path:
        if entry:
            ep = Path(entry)
            if ep.is_dir():
                site_roots.append(ep)

    for root in site_roots:
        nvidia_root = root / "nvidia"
        if nvidia_root.is_dir():
            for sub in ("cublas", "cudnn", "cuda_runtime", "cufft", "cuda_nvrtc"):
                raw_candidates.append(nvidia_root / sub / "bin")
        torch_lib = root / "torch" / "lib"
        if torch_lib.is_dir():
            raw_candidates.append(torch_lib)

    # 3. Official NVIDIA CUDA Toolkit 12.x & cuDNN 9.x/8.x system installation directories
    pf = Path(os.environ.get("ProgramFiles") or r"C:\Program Files")
    cuda_base = pf / "NVIDIA GPU Computing Toolkit" / "CUDA"
    if cuda_base.is_dir():
        for ver_dir in sorted(cuda_base.glob("v12*"), reverse=True):
            raw_candidates.append(ver_dir / "bin")
        for ver_dir in sorted(cuda_base.glob("v11*"), reverse=True):
            raw_candidates.append(ver_dir / "bin")

    cudnn_base = pf / "NVIDIA" / "CUDNN"
    if cudnn_base.is_dir():
        for ver_dir in sorted(cudnn_base.glob("v9*"), reverse=True):
            for sub_12 in sorted(ver_dir.glob("bin/12*"), reverse=True):
                raw_candidates.append(sub_12)
            raw_candidates.append(ver_dir / "bin")
        for ver_dir in sorted(cudnn_base.glob("v8*"), reverse=True):
            raw_candidates.append(ver_dir / "bin")

    for custom_root in (Path(r"C:\tools\cuda\bin"), Path(r"C:\cuda\bin")):
        raw_candidates.append(custom_root)

    # 4. Existing PATH folders that contain CUDA/cuDNN DLLs
    for path_item in os.environ.get("PATH", "").split(os.pathsep):
        cleaned = path_item.strip().strip('"')
        if cleaned:
            raw_candidates.append(Path(cleaned))

    unique_valid: list[Path] = []
    seen: set[str] = set()
    for cand in raw_candidates:
        try:
            if not cand.is_dir():
                continue
            resolved = str(cand.resolve()).lower()
        except OSError:
            continue
        if resolved in seen:
            continue
        if _dir_contains_cuda_dll(cand):
            seen.add(resolved)
            unique_valid.append(cand.resolve())
    return unique_valid


def register_cuda_dll_directories(
    extra_dirs: tuple[Path, ...] = (),
    on_log: Callable[[str, str], None] | None = None,
) -> list[str]:
    """Register discovered CUDA/cuDNN DLL directories with os.add_dll_directory and keep handles alive."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return []

    dirs = list(discover_cuda_dll_directories())
    for ed in extra_dirs:
        if ed.is_dir() and ed.resolve() not in dirs:
            dirs.append(ed.resolve())

    with _LOCK:
        for folder in dirs:
            key = str(folder).lower()
            if key in {d.lower() for d in _REGISTERED_DIRS}:
                continue
            try:
                handle = os.add_dll_directory(str(folder))
                _DLL_DIRECTORY_HANDLES.append(handle)
                _REGISTERED_DIRS.append(str(folder))
                # Prepend to PATH as well so child native libs see the same DLL search order.
                cur_path = os.environ.get("PATH", "")
                if str(folder).lower() not in cur_path.lower():
                    os.environ["PATH"] = f"{folder}{os.pathsep}{cur_path}" if cur_path else str(folder)
                if on_log is not None:
                    on_log("INFO", f"Registered CUDA DLL directory: {folder}")
            except OSError as exc:
                if on_log is not None:
                    on_log("WARN", f"Could not register DLL directory '{folder}': {exc}")
        return list(_REGISTERED_DIRS)


def get_registered_cuda_dirs() -> list[str]:
    """Return currently active DLL directories whose handles remain open."""
    with _LOCK:
        return list(_REGISTERED_DIRS)


def _locate_and_load_dll(
    names: tuple[str, ...],
    search_dirs: list[Path],
) -> tuple[bool, str, str]:
    """Try loading one of `names` via WinDLL and resolve its full path if found on disk."""
    for dll_name in names:
        disk_path = ""
        for folder in search_dirs:
            cand = folder / dll_name
            if cand.is_file():
                disk_path = str(cand)
                break
        if sys.platform == "win32":
            try:
                ctypes.WinDLL(disk_path or dll_name)
                return True, dll_name, disk_path or dll_name
            except OSError:
                continue
        else:
            return True, dll_name, "non-windows"
    return False, "", ""


def initialize_cuda_runtime(
    on_log: Callable[[str, str], None] | None = None,
    *,
    extra_dirs: tuple[Path, ...] = (),
) -> CudaInitStatus:
    """Strictly follow Windows init order: discover -> add_dll_directory (keep handles) -> inspect CTranslate2 & DLLs."""
    # Step 1 & 2: Discover directories & keep os.add_dll_directory handles alive BEFORE CTranslate2 import/init
    discovered = discover_cuda_dll_directories()
    for ed in extra_dirs:
        if ed.is_dir() and ed.resolve() not in discovered:
            discovered.append(ed.resolve())
    registered = register_cuda_dll_directories(extra_dirs=extra_dirs, on_log=on_log)

    found_dlls: dict[str, str] = {}
    missing_dlls: list[str] = []

    cublas_ok, cublas_name, cublas_path = _locate_and_load_dll(("cublas64_12.dll",), discovered)
    if cublas_ok:
        found_dlls[cublas_name] = cublas_path
    else:
        missing_dlls.append("cublas64_12.dll (expected CUDA Toolkit 12.x / nvidia-cublas-cu12)")

    cudnn_ok, cudnn_name, cudnn_path = _locate_and_load_dll(
        (*_CUDNN9_DLLS, *_CUDNN8_DLLS), discovered
    )
    if cudnn_ok:
        found_dlls[cudnn_name] = cudnn_path
    else:
        missing_dlls.append(
            "cudnn_ops64_9.dll / cudnn64_9.dll (expected cuDNN 9.x for CUDA 12 / nvidia-cudnn-cu12)"
        )

    # Step 3: Import & query CTranslate2 + Faster-Whisper AFTER registering DLL dirs
    ct2_ver = _pkg_version("ctranslate2")
    fw_ver = _pkg_version("faster-whisper")
    device_count = 0
    supported_types: list[str] = []
    err_detail = ""
    try:
        import ctranslate2

        ct2_ver = getattr(ctranslate2, "__version__", ct2_ver)
        device_count = int(ctranslate2.get_cuda_device_count())
        if device_count > 0:
            try:
                supported_types = sorted(ctranslate2.get_supported_compute_types("cuda"))
            except Exception as exc:
                err_detail = f"Failed querying CTranslate2 CUDA compute types: {exc}"
    except Exception as exc:
        err_detail = f"Failed importing/querying CTranslate2: {exc}"

    if device_count <= 0 and not err_detail:
        err_detail = "ctranslate2.get_cuda_device_count() returned 0."

    cuda_ready = device_count > 0 and cublas_ok and cudnn_ok

    if on_log is not None:
        if cuda_ready:
            on_log(
                "INFO",
                f"CUDA runtime ready: CTranslate2 {ct2_ver}, {device_count} GPU(s), "
                f"cuBLAS={found_dlls.get(cublas_name, 'OK')}, cuDNN={found_dlls.get(cudnn_name, 'OK')}.",
            )
        elif device_count > 0:
            on_log(
                "ERROR",
                "CUDA initialization incomplete: missing "
                + "; ".join(missing_dlls),
            )

    from infrastructure.hardware import _detect_nvidia_gpu

    gpu_name, gpu_vram_mb, driver_ver = _detect_nvidia_gpu()
    return CudaInitStatus(
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        ctranslate2_version=ct2_ver,
        faster_whisper_version=fw_ver,
        cuda_device_count=device_count,
        supported_compute_types=supported_types,
        discovered_dirs=[str(d) for d in discovered],
        registered_dirs=registered,
        found_dlls=found_dlls,
        missing_dlls=missing_dlls,
        cublas_loaded=cublas_ok,
        cudnn_loaded=cudnn_ok,
        cuda_ready=cuda_ready,
        nvidia_driver_version=driver_ver,
        gpu_name=gpu_name,
        gpu_vram_mb=gpu_vram_mb,
        error_detail=err_detail,
    )


def test_whisper_gpu_inference(
    model_size: str = "large-v3-turbo",
    *,
    allow_cpu_fallback: bool = False,
    compute_type: str = "float16",
    on_log: Callable[[str, str], None] | None = None,
) -> GpuInferenceTestResult:
    """Execute strict initialization order and run a real small Whisper inference test.

    Never claims GPU acceleration is active unless real CUDA model load + inference succeed.
    """
    import numpy as np

    t0 = time.perf_counter()
    diag = initialize_cuda_runtime(on_log=on_log)

    if not diag.cuda_ready:
        reason = (
            "CUDA preflight failed: "
            + ("; ".join(diag.missing_dlls) if diag.missing_dlls else diag.error_detail or "CUDA unavailable")
        )
        if not allow_cpu_fallback:
            if on_log is not None:
                on_log("ERROR", f"{reason} (CPU fallback is disabled; not downgrading silently.)")
            return GpuInferenceTestResult(
                success=False,
                verified_gpu_active=False,
                model_size=model_size,
                actual_device="none",
                actual_compute_type="none",
                elapsed_seconds=round(time.perf_counter() - t0, 3),
                diagnostic=diag,
                message=reason,
            )

        # User explicitly requested/allowed CPU fallback verification
        try:
            from faster_whisper import WhisperModel

            if on_log is not None:
                on_log("WARN", f"{reason}. Running explicit CPU (int8) test inference...")
            model = WhisperModel(model_size, device="cpu", compute_type="int8", cpu_threads=4, num_workers=1)
            test_pcm = np.zeros(8000, dtype=np.float32)  # 0.5s 16 kHz mono audio
            segs_iter, _info = model.transcribe(test_pcm, beam_size=1, vad_filter=False)
            list(segs_iter)
            del model
            return GpuInferenceTestResult(
                success=True,
                verified_gpu_active=False,
                model_size=model_size,
                actual_device="cpu",
                actual_compute_type="int8",
                elapsed_seconds=round(time.perf_counter() - t0, 3),
                diagnostic=diag,
                message=f"CUDA unavailable ({'; '.join(diag.missing_dlls)}); explicit CPU (int8) inference verified.",
            )
        except Exception as cpu_exc:
            return GpuInferenceTestResult(
                success=False,
                verified_gpu_active=False,
                model_size=model_size,
                actual_device="cpu",
                actual_compute_type="int8",
                elapsed_seconds=round(time.perf_counter() - t0, 3),
                diagnostic=diag,
                message=f"CUDA unavailable and explicit CPU fallback inference failed: {cpu_exc}",
            )

    # Real CUDA model initialization + real inference test
    try:
        from faster_whisper import WhisperModel

        if on_log is not None:
            on_log("INFO", f"Testing real CUDA inference: Whisper '{model_size}' ({compute_type})...")
        model = WhisperModel(model_size, device="cuda", compute_type=compute_type)
        test_pcm = np.zeros(8000, dtype=np.float32)
        segs_iter, _info = model.transcribe(test_pcm, beam_size=1, vad_filter=False)
        list(segs_iter)
        del model
        elapsed = round(time.perf_counter() - t0, 3)
        msg = (
            f"VERIFIED: '{model_size}' ran real inference on CUDA ({compute_type}) "
            f"in {elapsed:.2f}s ({diag.gpu_name})."
        )
        if on_log is not None:
            on_log("INFO", msg)
        return GpuInferenceTestResult(
            success=True,
            verified_gpu_active=True,
            model_size=model_size,
            actual_device="cuda",
            actual_compute_type=compute_type,
            elapsed_seconds=elapsed,
            diagnostic=diag,
            message=msg,
        )
    except Exception as exc:
        err_msg = f"CUDA Whisper '{model_size}' ({compute_type}) failed during real inference test: {exc}"
        if on_log is not None:
            on_log("ERROR", err_msg)
        return GpuInferenceTestResult(
            success=False,
            verified_gpu_active=False,
            model_size=model_size,
            actual_device="cuda_failed",
            actual_compute_type=compute_type,
            elapsed_seconds=round(time.perf_counter() - t0, 3),
            diagnostic=diag,
            message=err_msg,
        )
