# Hakz Tool — Chinese-to-Khmer AI Drama Studio

Windows 10/11 desktop application built with **Python 3.11+**, **PySide6**, **FFmpeg/FFprobe**, **Faster-Whisper (CTranslate2)**, **Gemini API**, **Edge TTS / Gemini TTS**, and **SQLite + SQLAlchemy** for translating Chinese dramas and written stories into **Khmer** audio, subtitles, and edited MP4 videos.

---

## Key Capabilities

- **Video & Audio Pipeline**: Import local videos, inspect streams (`QThread` FFprobe), preview playback with speed control (`0.5x`–`2.0x`), extract 16kHz mono WAV audio, and transcribe Chinese (`zh`) or multi-language speech with Faster-Whisper.
- **60+ Minute Video Support & Job Recovery**: Automatically splits long videos into 10-minute audio chunks, saves intermediate segments and chunk checkpoints to **SQLite**, keeps RAM usage flat, and allows recovering/resuming projects via **Projects & History**.
- **Natural Conversational Khmer Translation**: Batch Gemini API translation using editable prompt [prompts/translate.txt](prompts/translate.txt), automatic transient retry and model fallback (`gemini-3.8-flash` → `gemini-3.6-flash` → `gemini-flash-latest`), and secure credential storage (`GEMINI_API_KEY` env var or Windows DPAPI encryption).
- **Khmer AI Narration & Timing Fit**: Synthesize Khmer speech (`Edge TTS (Free)` or `Gemini TTS`), preview per-row audio (`▶`), automatically speed up clips slightly (`<= 1.3x`) to match segment windows, and show per-segment status (`OK`, `overflow`, `Error`).
- **Subtitle & Video/Audio Editing**: Edit subtitle text and timestamps in-table or via the row editor, add/remove cues, export Original or Khmer `.srt`, adjust background/dub volume or mute original audio completely, normalize audio (`loudnorm`), trim start/end times, change export playback speed (`setpts` + `atempo`), burn Khmer subtitles, and export MP4 with real FFmpeg progress.
- **Documents & Authorized Web Content**:
  - Import **TXT** (UTF-8 / GB18030 / GBK / Big5), **DOCX**, **PDF** (non-encrypted), and **EPUB** files.
  - Extract clean story text from publicly accessible, authorized web pages (`trafilatura` / `BeautifulSoup`).
  - Download media from URLs only with explicit user authorization and strict refusal of DRM, login walls, or paywalls.

---

## Architecture

```text
Tool/
├── main.py                        # Hakz Tool entry point (delegates to app.application.run_app)
├── requirements.txt               # Compatible dependency versions
├── .env.example                   # Environment variable template (GEMINI_API_KEY, HAKZ_LOG_LEVEL)
├── config/
│   ├── settings.py                # AppConfig, .env / DPAPI settings, pre-job validation
│   ├── performance.yaml           # Pipeline performance tuning (chunks, batch size, TTS speed cap)
│   └── logging_config.py          # Rotating file logger writing to logs/hakz_tool.log
├── app/
│   ├── bootstrap.py               # Storage/logs/DB init, FFmpeg & CUDA/cuDNN dependency checks
│   └── application.py             # PySide6 QApplication startup & graceful shutdown
├── prompts/
│   └── translate.txt              # Editable translation system prompt
├── infrastructure/
│   ├── hardware.py                # Dynamic CPU generation, RAM, NVIDIA GPU VRAM & CUDA/cuDNN detection
│   ├── credentials.py             # GEMINI_API_KEY env var & Windows DPAPI encrypted local storage
│   └── ffmpeg_runner.py           # Real FFmpeg `-progress pipe:1` runner with cancellation
├── database/
│   ├── db.py                      # SQLite + SQLAlchemy engine & schema init
│   ├── models.py                  # Project, SegmentRecord, ProcessingJob ORM models
│   └── repository.py              # Project CRUD, incremental checkpoints & job history
├── services/
│   ├── document_importer.py       # TXT, DOCX, PDF, EPUB importer -> timed segments
│   ├── story_extractor.py         # Authorized webpage story extractor
│   ├── media_downloader.py        # Authorized non-DRM media downloader (yt-dlp / httpx)
│   ├── long_video_pipeline.py     # Chunked 60+ min WAV transcription with checkpoint recovery
│   └── video_editor.py            # Playback speed, trim, mix, loudnorm & burned subtitles -> MP4
├── core/                          # Models, exceptions, events, transcriber, translator, TTS, dubber & workers
├── utils/                         # Config, FFmpeg probe/extract, SRT & time formatting helpers
├── ui/                            # PySide6 dark UI (MainWindow, Settings, Preview, Table, Projects, Logs)
├── storage/                       # Auto-created projects/, cache/, temporary/, exports/
├── logs/                          # Auto-created rotating application logs (hakz_tool.log)
└── tests/                         # Pytest foundation, service, DB, FFmpeg & UI test suites
```

---

## Hardware, CUDA, cuDNN & Driver Requirements

Hakz Tool detects your CPU generation, RAM, GPU model, and exact VRAM automatically at startup—no values are hardcoded.

### Faster-Whisper & CTranslate2 CUDA Notes (Important)
> Installing PyTorch (`torch`) does **not** automatically configure Faster-Whisper/CTranslate2 CUDA support unless its CUDA DLLs are explicitly visible to Windows.

To run **Faster-Whisper (`ctranslate2 >= 4.4.0`)** on an NVIDIA GPU (e.g., **RTX 4050**) on Windows 10/11:
1. **NVIDIA GPU Driver**: Recent Game Ready / Studio Driver supporting CUDA 12.x (`>= 525.60`, tested on `555.97`).
2. **CUDA Toolkit 12.x**: Provides `cublas64_12.dll` and `cublasLt64_12.dll` on your system `PATH` (e.g., `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin`).
3. **cuDNN 9.x (for CUDA 12)** (or cuDNN 8.x matching your `ctranslate2` build): Provides `cudnn_ops64_9.dll` / `cudnn64_9.dll` on `PATH`.
4. **Automatic Safe CPU Fallback**: If `cublas64_12.dll` or `cudnn` DLLs are not present on `PATH`, Hakz Tool detects this upfront (and catches lazy CUDA runtime errors) and runs Faster-Whisper safely on CPU (`int8`) without lowering your selected model size (`small`, `medium`, `large-v3`).

---

## Setup & Running from Source

1. Install **Python 3.11+** (64-bit) and ensure **FFmpeg** & **FFprobe** are on `PATH`:
   ```powershell
   ffmpeg -version
   ffprobe -version
   ```
2. Create and activate the virtual environment, then install dependencies:
   ```powershell
   cd c:\Everything\Tool
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. *(Optional)* Copy `.env.example` to `.env` if you prefer setting `GEMINI_API_KEY` or `HAKZ_LOG_LEVEL` via environment variables.
4. Launch Hakz Tool:
   ```powershell
   .\.venv\Scripts\python.exe main.py
   ```

---

## Automated Tests (Pytest)

Run the full test suite:
```powershell
python -m pytest -v
```

---

## Packaging for Windows (PyInstaller)

1. Install PyInstaller:
   ```powershell
   pip install pyinstaller
   ```
2. Build the `--onedir` Windows bundle from `c:\Everything\Tool`:
   ```powershell
   pyinstaller `
     --noconfirm `
     --clean `
     --windowed `
     --onedir `
     --name "HakzTool" `
     --add-data "prompts;prompts" `
     --add-data "config;config" `
     --collect-all faster_whisper `
     --collect-all ctranslate2 `
     --collect-all edge_tts `
     --collect-all trafilatura `
     --collect-all yt_dlp `
     main.py
   ```
3. Copy `ffmpeg.exe` and `ffprobe.exe` into `dist\HakzTool\` (or ensure FFmpeg is installed on `PATH` on the target Windows PC).
4. *(Optional)* Copy `prompts\translate.txt` alongside `HakzTool.exe` if you want end users to customize the translation prompt outside `_internal\`.
5. Run the packaged executable:
   ```powershell
   .\dist\HakzTool\HakzTool.exe
   ```
