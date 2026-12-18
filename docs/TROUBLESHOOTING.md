# Hakz Tool — Troubleshooting Guide

## 1. "FFmpeg not found" Warning or Export Fails
- **Cause:** FFmpeg binaries (`ffmpeg.exe`, `ffprobe.exe`) are not present on `PATH`, in standard install folders, or inside `<AppFolder>\ffmpeg\bin\`.
- **Fix:** Run `winget install --id Gyan.FFmpeg -e`, restart Hakz Tool, OR copy `ffmpeg.exe` & `ffprobe.exe` into `<HakzTool Folder>\ffmpeg\bin\`, OR set `HAKZ_FFMPEG_PATH=C:\path\to\ffmpeg\bin\ffmpeg.exe`.

## 2. Transcription Uses CPU (`int8`) or Reports CUDA DLL Errors

**Possible causes:**
- NVIDIA GPU driver is unavailable or incompatible (CUDA 12 requires NVIDIA driver `>= 525.60`).
- CTranslate2 cannot initialize CUDA (`ctranslate2.get_cuda_device_count()` returns `0` or raises).
- CUDA 12 cuBLAS runtime (`cublas64_12.dll`) is missing or cannot be loaded.
- cuDNN 9 runtime (`cudnn_ops64_9.dll` / `cudnn64_9.dll`) is missing or cannot be loaded.
- Windows DLL search paths (`os.add_dll_directory()`) are not configured before importing/initializing CTranslate2.
- GPU model loading or Faster-Whisper test inference fails (e.g., VRAM exhausted or incomplete model files).

**Diagnostic procedure:**
1. Open **About -> Verify Dependencies** (or **Settings -> Faster-Whisper CUDA, cuBLAS & cuDNN Diagnostics**).
2. Check NVIDIA GPU detection (device name, VRAM, driver version).
3. Check CUDA 12 cuBLAS DLL (`cublas64_12.dll`) availability.
4. Check cuDNN 9 DLL (`cudnn_ops64_9.dll` / `cudnn64_9.dll`) availability.
5. Check CTranslate2 CUDA device count (`ctranslate2.get_cuda_device_count()`).
6. Run an actual Faster-Whisper GPU inference test (**Settings -> Test GPU (`large-v3-turbo` CUDA)** or **About -> Test GPU Inference**).

**Supported DLL locations:**
- CUDA Toolkit installation directories (`CUDA_PATH\bin`, e.g., `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin`).
- NVIDIA runtime packages installed inside the Python virtual environment (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12` under `site-packages\nvidia\*\bin`).
- Other valid NVIDIA CUDA runtime directories (`HAKZ_CUDA_DIR`, `HAKZ_CUDNN_DIR`, bundled `_internal\nvidia\*\bin`) registered on Windows using `os.add_dll_directory()` with handles kept alive for the application's lifetime.

**Fix:**
- Update NVIDIA drivers when necessary (`>= 525.60`; Hakz Tool does not package NVIDIA drivers).
- Install compatible CUDA 12 cuBLAS and cuDNN 9 runtime libraries (e.g., `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12` inside the virtual environment, or NVIDIA CUDA Toolkit 12 + cuDNN 9).
- Configure Windows DLL search paths before initializing CTranslate2 (handled automatically at startup in `infrastructure/cuda_runtime.py`).
- Restart Hakz Tool after changing dependencies.

**Fallback behavior:**
- Hakz Tool supports explicit **CPU (`int8`)** transcription when GPU acceleration is unavailable (never silently downgraded without reporting).
- The active processing device is clearly displayed in the header badge, **Settings**, and **About -> Verify Dependencies**:
  - `GPU: NVIDIA RTX 4050 (CUDA, float16)` (example; uses the detected GPU name once verified)
  - `CPU: Intel Core i7 (int8)` (example; uses the detected CPU name when running on CPU or before GPU inference verification)
- Never report GPU acceleration as active based only on GPU detection. Successful Faster-Whisper model loading and inference are verified first.

## 3. Export Falls Back from `h264_nvenc` to `libx264`
- **Cause:** Hardware NVENC is unavailable or rejected by the GPU driver / FFmpeg build.
- **Behavior:** Hakz Tool automatically retries with `libx264` and validates the rendered MP4 streams with FFprobe before reporting completion.

## 4. Translation Errors (`HTTP 429` Rate Limit / `HTTP 503` / Invalid Key)
- **Invalid API Key (401/403):** Check your Gemini API key in **Settings**, `.env`, or system `GEMINI_API_KEY`.
- **Rate Limit / Overload (429 / 503):** Reduce `Translation -> Concurrent Requests` (`1-3`) in `config/performance.yaml`, enable **Translation Cache**, or retry failed batches.

## 5. CUDA Out of Memory (`OOM`)
- **Behavior:** Hakz Tool steps Whisper `batch_size` down (`8 -> 6 -> 4 -> 2`) and falls back to CPU `int8` automatically. Do not run other heavy VRAM apps during `large-v3-turbo` transcription.

## 6. Crash / Interrupted Job Recovery
- **Fix:** Relaunch Hakz Tool, open **Dashboard -> Process / Resume Queue** or **History -> Open / Recover Project**, and click **Resume** in **Transcript Editor** to continue from the last completed chunk checkpoint in SQLite.

## 7. Inspecting Error Logs
- Open **About -> Open Error Logs Folder** (or open `%APPDATA%\HakzTool\logs\hakz_tool.log`) and share the latest traceback with support.
