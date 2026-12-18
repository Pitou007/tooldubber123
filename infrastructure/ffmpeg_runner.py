"""FFmpeg command execution with real progress parsing and cancellation."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path


def subprocess_creation_flags() -> int:
    """Prevent console windows when invoking FFmpeg on Windows."""
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


def _candidate_ffmpeg_dirs(extra_dirs: tuple[Path, ...] = ()) -> list[Path]:
    dirs: list[Path] = list(extra_dirs)
    env_ff = os.environ.get("HAKZ_FFMPEG_PATH", "").strip()
    if env_ff:
        p = Path(env_ff)
        dirs.append(p.parent if p.is_file() or p.suffix.lower() == ".exe" else p)

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        dirs.extend(
            [
                exe_dir / "ffmpeg" / "bin",
                exe_dir / "ffmpeg",
                exe_dir / "tools" / "ffmpeg" / "bin",
                exe_dir,
            ]
        )
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            dirs.append(Path(meipass) / "ffmpeg" / "bin")

    if sys.platform == "win32":
        local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        dirs.extend(
            [
                local_app / "Microsoft" / "WinGet" / "Links",
                Path(r"C:\ffmpeg\bin"),
                Path(r"C:\Program Files\ffmpeg\bin"),
                Path(r"C:\Program Files (x86)\ffmpeg\bin"),
                Path(r"C:\ProgramData\chocolatey\bin"),
            ]
        )
    return dirs


def discover_ffmpeg_binaries(
    *,
    extra_dirs: tuple[Path, ...] = (),
    search_system_locations: bool | None = None,
) -> tuple[str, str, str]:
    """Locate `ffmpeg` and `ffprobe` across env/app-bundle, PATH, and standard Windows dirs.

    Returns ``(ffmpeg_path, ffprobe_path, discovery_source)``. Never assumes FFmpeg is on PATH.
    """
    exe_names = ("ffmpeg.exe", "ffprobe.exe") if sys.platform == "win32" else ("ffmpeg", "ffprobe")

    # 1. Explicit HAKZ_FFMPEG_PATH or app-bundled tools
    env_ff = os.environ.get("HAKZ_FFMPEG_PATH", "").strip()
    if env_ff:
        p = Path(env_ff)
        ff = p if p.is_file() else (p / exe_names[0])
        if ff.is_file():
            fp = ff.with_name(exe_names[1])
            return str(ff), (str(fp) if fp.is_file() else (shutil.which("ffprobe") or "")), "configured"

    # Check app-bundle dirs and caller-supplied extra_dirs
    app_dirs: list[Path] = list(extra_dirs)
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        app_dirs.extend([exe_dir / "ffmpeg" / "bin", exe_dir / "ffmpeg", exe_dir / "tools" / "ffmpeg" / "bin"])
    for d in app_dirs:
        ff = d / exe_names[0]
        if ff.is_file():
            fp = d / exe_names[1]
            return str(ff), (str(fp) if fp.is_file() else (shutil.which("ffprobe") or "")), "bundled"

    # 2. System PATH
    which_ff = shutil.which("ffmpeg")
    which_fp = shutil.which("ffprobe")
    if which_ff:
        return which_ff, which_fp or "", "PATH"

    # 3. Standard Windows install directories (skipped under pytest unless requested explicitly)
    scan_system = (
        bool(search_system_locations)
        if search_system_locations is not None
        else (not os.environ.get("PYTEST_CURRENT_TEST"))
    )
    if scan_system:
        for d in _candidate_ffmpeg_dirs():
            ff = d / exe_names[0]
            if ff.is_file():
                fp = d / exe_names[1]
                return str(ff), (str(fp) if fp.is_file() else ""), "system_dir"

    return "", which_fp or "", "missing"


def require_ffmpeg() -> str:
    """Return ffmpeg executable path or raise an actionable RuntimeError."""
    ff, _fp, _src = discover_ffmpeg_binaries()
    if not ff:
        raise RuntimeError(
            "FFmpeg is missing or not found on PATH or standard install folders. "
            "Install FFmpeg (e.g. 'winget install Gyan.FFmpeg'), place ffmpeg.exe inside the app 'ffmpeg/bin' folder, "
            "or set HAKZ_FFMPEG_PATH, then restart Hakz Tool."
        )
    return ff


def require_ffprobe() -> str:
    """Return ffprobe executable path if discovered, else ''."""
    _ff, fp, _src = discover_ffmpeg_binaries()
    return fp


def run_ffmpeg_with_progress(
    args: list[str],
    total_duration_seconds: float,
    cwd: str | Path | None = None,
    on_progress: Callable[[int], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> None:
    """Run an FFmpeg command using `-progress pipe:1` and stream real percentage updates."""
    ffmpeg_path = require_ffmpeg()
    cmd = [ffmpeg_path, "-nostdin", "-progress", "pipe:1", "-nostats", *args]

    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=subprocess_creation_flags(),
    )

    duration = max(0.1, float(total_duration_seconds or 0.0))
    last_pct = -1
    stderr_chunks: list[str] = []

    def _drain_stderr() -> None:
        if proc.stderr is None:
            return
        for err_line in proc.stderr:
            stderr_chunks.append(err_line)

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            if is_cancelled is not None and is_cancelled():
                proc.terminate()
                proc.wait(timeout=5)
                raise RuntimeError("FFmpeg processing cancelled by user.")

            line = raw_line.strip()
            if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
                raw_val = line.split("=", 1)[1].strip()
                if raw_val.isdigit():
                    # FFmpeg emits microseconds for both out_time_us and out_time_ms.
                    elapsed_sec = int(raw_val) / 1_000_000.0
                    pct = min(99, max(0, int((elapsed_sec / duration) * 100)))
                    if pct != last_pct and on_progress is not None:
                        last_pct = pct
                        on_progress(pct)
            elif line == "progress=end" and on_progress is not None:
                on_progress(100)

        stderr_thread.join(timeout=5)
        stderr_text = "".join(stderr_chunks)
        returncode = proc.wait()
        if returncode != 0:
            tail = [ln for ln in stderr_text.strip().splitlines() if ln.strip()]
            detail = "\n".join(tail[-4:]) if tail else f"exit code {returncode}"
            raise RuntimeError(f"FFmpeg failed: {detail}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
