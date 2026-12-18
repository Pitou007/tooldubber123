# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build specification for Hakz Tool (Windows x64 desktop release)."""

from __future__ import annotations

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

block_cipher = None

# Never package NVIDIA drivers or massive host CUDA toolkit DLLs inside the installer.
_EXCLUDED_BINARY_PREFIXES = (
    "nvcuda",
    "nvml",
    "nvapi",
    "nvencodeapi",
    "nvfatbin",
    "nvcuvid",
    "cudart",
    "cublas",
    "cudnn",
    "cufft",
    "curand",
    "cusolver",
    "cusparse",
)

datas = [
    ("assets/hakz_tool.ico", "assets"),
    ("config/performance.yaml", "config"),
    ("prompts/translate.txt", "prompts"),
    ("docs", "docs"),
    ("LICENSE", "."),
    ("THIRD_PARTY_NOTICES.md", "."),
    (".env.example", "."),
]
datas += collect_data_files("trafilatura")
datas += collect_data_files("justext", excludes=["*.pyc"]) if __import__("importlib").util.find_spec("justext") else []
datas += collect_data_files("faster_whisper")

hiddenimports = (
    collect_submodules("ctranslate2")
    + collect_submodules("faster_whisper")
    + collect_submodules("edge_tts")
    + [
        "sqlalchemy.dialects.sqlite",
        "yt_dlp",
        "trafilatura",
        "bs4",
        "docx",
        "pypdf",
        "yaml",
        "httpx",
        "dotenv",
    ]
)

a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "scipy", "pandas"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# Enforce policy: strip any accidentally picked-up NVIDIA driver / CUDA runtime DLLs
a.binaries = [
    entry
    for entry in a.binaries
    if not any(entry[0].lower().rsplit("\\", 1)[-1].startswith(pfx) for pfx in _EXCLUDED_BINARY_PREFIXES)
]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="HakzTool",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon="assets/hakz_tool.ico",
    version="installer/version_info.txt",
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="HakzTool",
)
