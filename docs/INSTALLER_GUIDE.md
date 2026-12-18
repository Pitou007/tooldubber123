# Hakz Tool v1.0.0 — Windows Installation & Build Guide

## 1. System Requirements

- **Operating System:** Windows 10 or Windows 11 (64-bit)
- **RAM:** 16 GB recommended (8 GB minimum)
- **CPU:** Intel Core i7 (or equivalent multi-core x64 CPU)
- **GPU (Optional):** NVIDIA RTX GPU (e.g. RTX 4050) for CUDA Whisper + NVENC encoding
  - **Compatible NVIDIA Driver Requirement:** Driver **`>= 525.60`** (for CUDA 12.x)
  - **Verified Stack:** Python 3.11+ / `ctranslate2==4.9.3` / `faster-whisper==1.2.1`
  - **Important:** **Hakz Tool does NOT package or install NVIDIA drivers or arbitrary DLL files.** It never silently downgrades to CPU when CUDA initialization fails unless you explicitly enable **CPU Fallback (int8)** in Settings.
  - **Enabling CUDA 12 cuBLAS + cuDNN 9 on Windows:**
    - Option 1 (Python venv / source): install official NVIDIA wheels in `.venv`:
      `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12`
    - Option 2 (System-wide CUDA): install **NVIDIA CUDA Toolkit 12.x** (`cublas64_12.dll`) + **NVIDIA cuDNN 9.x for CUDA 12** (`cudnn64_9.dll` / `cudnn_ops64_9.dll`), or set `HAKZ_CUDA_DIR` / `CUDA_PATH`. Hakz Tool automatically registers existing DLL folders via `os.add_dll_directory()` at startup and keeps handles open.
    - Open **Settings -> CUDA Diagnostics -> Test GPU (large-v3-turbo CUDA)** to verify real inference passes before assuming GPU acceleration.
- **External Multimedia Runtime:** **FFmpeg & FFprobe** (Hakz Tool never assumes FFmpeg is pre-installed on PATH).

---

## 2. Installing FFmpeg (Required for Audio/Video Processing)

Hakz Tool automatically searches for `ffmpeg.exe` and `ffprobe.exe` in this order:
1. `HAKZ_FFMPEG_PATH` environment variable
2. `<HakzTool Install Folder>\ffmpeg\bin\` (portable side-by-side placement)
3. System `PATH`
4. Standard Windows install directories (`WinGet Links`, `C:\ffmpeg\bin`, `C:\Program Files\ffmpeg\bin`, `C:\ProgramData\chocolatey\bin`)

**Recommended quick install on Windows 10/11:**
```powershell
winget install --id Gyan.FFmpeg -e
```
Or download FFmpeg static Windows binaries (`ffmpeg.exe`, `ffprobe.exe`) and copy them into:
`<HakzTool Install Folder>\ffmpeg\bin\`

---

## 3. Installing Hakz Tool (End Users)

### Option A — Windows Installer (`HakzTool_Setup_1.0.0.exe`)
1. Double-click `HakzTool_Setup_1.0.0.exe`.
2. Choose install directory (default `C:\Program Files\Hakz Tool`) and optional Desktop shortcut.
3. Launch **Hakz Tool** -> open **About -> Verify Dependencies** to confirm FFmpeg and CUDA/CPU mode.

### Option B — Portable Folder (`release\HakzTool`)
1. Extract `HakzTool\` anywhere writable or on an external drive.
2. Optionally copy `.env.example` to `.env` if setting `GEMINI_API_KEY` or `HAKZ_FFMPEG_PATH`.
3. Double-click `HakzTool.exe`.

---

## 4. Building the Windows Release & Installer (Developers)

```powershell
# 1. Build standalone PyInstaller bundle + copy templates, docs, LICENSE & notices
powershell -ExecutionPolicy Bypass -File scripts\build_release.ps1

# 2. Verify executable dependency check in clean mode
dist\HakzTool\HakzTool.exe --check-deps

# 3. Optional: Compile Inno Setup Windows Installer (requires Inno Setup 6 'iscc.exe')
iscc installer\hakz_tool.iss
```
