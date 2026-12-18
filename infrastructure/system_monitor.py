"""Real-time Windows CPU, RAM, NVIDIA GPU/VRAM, and storage usage telemetry."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class SystemTelemetry:
    """Live system utilization snapshot (no invented values)."""

    cpu_percent: float | None = None
    ram_used_gb: float = 0.0
    ram_total_gb: float = 0.0
    ram_percent: float = 0.0
    gpu_name: str = "None detected"
    gpu_util_percent: float | None = None
    vram_used_mb: int = 0
    vram_total_mb: int = 0
    storage_projects_mb: float = 0.0
    storage_exports_mb: float = 0.0
    storage_cache_mb: float = 0.0
    storage_logs_mb: float = 0.0
    disk_free_gb: float = 0.0


class _FileTime(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]


def _ft_to_int(ft: _FileTime) -> int:
    return (ft.dwHighDateTime << 32) | ft.dwLowDateTime


_prev_cpu_times: tuple[int, int, int] | None = None


def sample_cpu_percent() -> float | None:
    """Sample real Windows CPU utilization using GetSystemTimes deltas."""
    global _prev_cpu_times
    if sys.platform != "win32":
        return None
    idle, kernel, user = _FileTime(), _FileTime(), _FileTime()
    if not ctypes.windll.kernel32.GetSystemTimes(
        ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
    ):
        return None
    curr = (_ft_to_int(idle), _ft_to_int(kernel), _ft_to_int(user))
    prev = _prev_cpu_times
    _prev_cpu_times = curr
    if prev is None:
        return None
    d_idle = curr[0] - prev[0]
    d_total = (curr[1] - prev[1]) + (curr[2] - prev[2])
    if d_total <= 0:
        return 0.0
    busy = max(0.0, float(d_total - d_idle))
    return round(min(100.0, (busy / float(d_total)) * 100.0), 1)


def sample_ram_usage() -> tuple[float, float, float]:
    """Return `(used_gb, total_gb, percent)` via GlobalMemoryStatusEx."""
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

        st = _MemoryStatusEx()
        st.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            total_gb = st.ullTotalPhys / (1024**3)
            avail_gb = st.ullAvailPhys / (1024**3)
            used_gb = max(0.0, total_gb - avail_gb)
            return round(used_gb, 2), round(total_gb, 2), float(st.dwMemoryLoad)
    return 0.0, 0.0, 0.0


def sample_nvidia_usage() -> tuple[str, float | None, int, int]:
    """Query live GPU name, utilization %, VRAM used/total (MiB) via nvidia-smi."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi and sys.platform == "win32":
        candidate = r"C:\Windows\System32\nvidia-smi.exe"
        if os.path.isfile(candidate):
            nvidia_smi = candidate
    if not nvidia_smi:
        return "None detected", None, 0, 0

    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    try:
        res = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            creationflags=flags,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return "None detected", None, 0, 0
        parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
        if len(parts) >= 4:
            name = parts[0]
            try:
                util = float(parts[1])
            except ValueError:
                util = None
            try:
                used = int(float(parts[2]))
                total = int(float(parts[3]))
            except ValueError:
                used, total = 0, 0
            return name, util, used, total
    except (OSError, subprocess.SubprocessError):
        pass
    return "None detected", None, 0, 0


def directory_size_mb(path: Path) -> float:
    """Calculate total size of files under `path` in MiB."""
    if not path.is_dir():
        return 0.0
    total_bytes = 0
    try:
        for entry in path.rglob("*"):
            if entry.is_file():
                try:
                    total_bytes += entry.stat().st_size
                except OSError:
                    continue
    except OSError:
        return 0.0
    return round(total_bytes / (1024**2), 2)


def collect_system_telemetry(storage_root: Path, logs_dir: Path) -> SystemTelemetry:
    """Collect real live CPU, RAM, GPU/VRAM, and workspace storage metrics."""
    cpu_pct = sample_cpu_percent()
    ram_used, ram_total, ram_pct = sample_ram_usage()
    gpu_name, gpu_util, vram_used, vram_total = sample_nvidia_usage()

    projects_mb = directory_size_mb(storage_root / "projects")
    exports_mb = directory_size_mb(storage_root / "exports")
    cache_mb = directory_size_mb(storage_root / "cache") + directory_size_mb(
        storage_root / "temporary"
    )
    logs_mb = directory_size_mb(logs_dir)

    disk_target = storage_root if storage_root.exists() else Path.home()
    try:
        free_gb = round(shutil.disk_usage(disk_target).free / (1024**3), 1)
    except OSError:
        free_gb = 0.0

    return SystemTelemetry(
        cpu_percent=cpu_pct,
        ram_used_gb=ram_used,
        ram_total_gb=ram_total,
        ram_percent=ram_pct,
        gpu_name=gpu_name,
        gpu_util_percent=gpu_util,
        vram_used_mb=vram_used,
        vram_total_mb=vram_total,
        storage_projects_mb=projects_mb,
        storage_exports_mb=exports_mb,
        storage_cache_mb=cache_mb,
        storage_logs_mb=logs_mb,
        disk_free_gb=free_gb,
    )
