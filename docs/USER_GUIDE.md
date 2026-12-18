# Hakz Tool v1.0.0 — User Guide

Welcome to **Hakz Tool**, the desktop studio for translating Chinese drama videos, stories, and documents into Khmer narration and subtitles.

## 1. Quick Start Workflow

1. **Create or Import a Project**
   - Open **Dashboard** -> **Create New Project** or drag-and-drop an `.mp4`, `.mkv`, `.mov`, `.avi`, or `.webm` video onto **Video Translator**.
2. **Transcribe Chinese Speech**
   - Default RTX 4050 profile: `large-v3-turbo`, `float16` (automatic CPU `int8` fallback if CUDA libraries are absent), batch size `4`, 10-minute bounded chunks for 60+ min videos.
   - Edit source text inline, search lines, or export `.txt`, `.json`, `.srt` in **Transcript Editor**.
3. **Translate Chinese to Natural Khmer**
   - Enter your Gemini API key (stored encrypted locally via Windows DPAPI, or `.env`) or configure Ollama / OpenAI-compatible provider in **Settings**.
   - Add consistent character names, titles, locations, and terms in the **Glossary Editor**.
   - Edit the system prompt template anytime in **Settings -> Khmer Translation System Prompt (`prompts/translate.txt`)**.
4. **Generate Khmer AI Voice**
   - Open **Khmer AI Voice**, preview verified Khmer voices (`km-KH-PisethNeural`, `km-KH-SreymomNeural`, or Gemini TTS), adjust speed/volume, and synthesize all, selected, failed, or missing segments.
   - Clips longer than the dialogue slot are bounded (`<= 1.3x` speedup) and flagged as **overflow** for manual timing adjustments.
5. **Edit Khmer Subtitles**
   - Open **Subtitle Editor** to split, merge, add, delete, shift timestamps, wrap lines cleanly without breaking Khmer Coeng clusters, and export UTF-8 `.srt`, `.vtt`, or `.json`.
6. **Edit Video/Audio & Export Final MP4**
   - Open **Video Editor** to trim, crop, resize, adjust playback speed, fade audio, mix optional background music, mute or duck original audio, customize Khmer subtitle style, and render final validated MP4 (`h264_nvenc` with automatic `libx264` fallback).
7. **Website Story & Document Translation**
   - Open **Website Story Translator** to extract readable stories from permitted public URLs (SSRF-protected, ads/nav stripped, no CAPTCHA/paywall bypass) or import `.txt`, `.docx`, `.pdf`, or `.epub`, edit text, translate to Khmer, generate voice, and combine with an authorized image or video.
8. **Authorized Media Library**
   - Open **Media Library** to validate direct/public URLs, control max download size & custom filenames, skip duplicates (URL & SHA-256), inspect Download History, rename/delete files, and clean temporary/cache storage.

## 2. Data & Logs Locations

When installed on Windows:
- **Settings & Encrypted Keys:** `%APPDATA%\VideoTranslatorStudio\settings.json`
- **Projects, SQLite Database, Caches & Exports:** `%APPDATA%\HakzTool\`
- **Error & Application Logs:** `%APPDATA%\HakzTool\logs\hakz_tool.log` (accessible from **About -> Open Error Logs Folder**)
