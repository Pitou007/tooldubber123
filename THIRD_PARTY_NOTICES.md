# Third-Party Software Notices

Hakz Tool uses the following open-source libraries and external tools. Original licenses and copyright notices remain with their respective authors.

| Component | Purpose | License | Distribution Notes |
|---|---|---|---|
| **PySide6 / Qt 6** | Desktop GUI & media preview | LGPLv3 | Bundled dynamically as runtime libraries |
| **Faster-Whisper** | Whisper speech-to-text pipeline | MIT | Bundled Python package |
| **CTranslate2** | Fast Transformer/Whisper inference runtime | MIT | Bundled CPU/CUDA backend (drivers NOT bundled) |
| **SQLAlchemy** | SQLite ORM & database persistence | MIT | Bundled Python package |
| **PyYAML** | YAML performance config parsing | MIT | Bundled Python package |
| **httpx** | Async/sync HTTP client with strict redirect checks | BSD-3-Clause | Bundled Python package |
| **edge-tts** | Microsoft Edge online Khmer TTS voices | LGPLv3 | Bundled Python package |
| **python-docx** | Word `.docx` text importer | MIT | Bundled Python package |
| **pypdf** | PDF text extraction | BSD-3-Clause | Bundled Python package |
| **BeautifulSoup4** | HTML cleaning & extraction | MIT | Bundled Python package |
| **Trafilatura** | Web article extraction | Apache-2.0 | Bundled Python package |
| **yt-dlp** | Authorized public media extractor | Unlicense | Bundled Python package |
| **python-dotenv** | Local `.env` loading | BSD-3-Clause | Bundled Python package |
| **PyInstaller** | Windows executable packager | GPLv2 w/ Bootloader Exception | Build tool |
| **FFmpeg / FFprobe** | Audio extraction, mixing & MP4 encoding | LGPLv2.1+ / GPLv3 (build-dependent) | **External binary** (never assumes PATH; user installs or places in `ffmpeg/bin/`) |

## Important Hardware & Driver Notice

- **NVIDIA Display Drivers are NOT packaged inside Hakz Tool.** Users wanting NVIDIA CUDA GPU acceleration must install official NVIDIA Game Ready / Studio Drivers (`>= 525.60` for CUDA 12.x), CUDA 12 cuBLAS (`cublas64_12.dll`), and cuDNN 9.x directly from NVIDIA.
- Without compatible NVIDIA CUDA libraries, Hakz Tool automatically runs Faster-Whisper in **CPU (`int8`)** mode and MP4 export in **`libx264`** mode.
