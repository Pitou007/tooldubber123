"""Secure API credential storage using environment variables and Windows DPAPI."""

from __future__ import annotations

import base64
import ctypes
import os
import sys
from ctypes import wintypes
from pathlib import Path

from utils.config_helper import load_local_settings, save_local_settings

DPAPI_PREFIX = "dpapi:v1:"
ENV_GEMINI_API_KEY = "GEMINI_API_KEY"


class _DataBlob(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def protect_secret(plaintext: str) -> str:
    """Encrypt a secret string using Windows DPAPI (CurrentUser scope)."""
    clean = (plaintext or "").strip()
    if not clean:
        return ""
    if sys.platform != "win32":
        return clean

    raw = clean.encode("utf-8")
    in_blob = _DataBlob(len(raw), ctypes.create_string_buffer(raw, len(raw)))
    out_blob = _DataBlob()

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "HakzToolCredential",
        None,
        None,
        None,
        0,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise OSError("Windows DPAPI CryptProtectData failed.")
    try:
        encrypted = ctypes.string_at(out_blob.pbData, out_blob.cbData)
        return DPAPI_PREFIX + base64.b64encode(encrypted).decode("ascii")
    finally:
        kernel32.LocalFree(out_blob.pbData)


def unprotect_secret(stored_value: str) -> str:
    """Decrypt a DPAPI-protected secret, or return plaintext if legacy/non-Windows."""
    text = (stored_value or "").strip()
    if not text:
        return ""
    if not text.startswith(DPAPI_PREFIX):
        return text
    if sys.platform != "win32":
        return ""

    payload = base64.b64decode(text[len(DPAPI_PREFIX) :].encode("ascii"))
    in_blob = _DataBlob(len(payload), ctypes.create_string_buffer(payload, len(payload)))
    out_blob = _DataBlob()

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        None,
        None,
        None,
        0,
        ctypes.byref(out_blob),
    )
    if not ok:
        return ""
    try:
        decrypted = ctypes.string_at(out_blob.pbData, out_blob.cbData)
        return decrypted.decode("utf-8")
    finally:
        kernel32.LocalFree(out_blob.pbData)


def has_env_gemini_api_key() -> bool:
    """Return True when GEMINI_API_KEY is set in the process environment."""
    return bool(os.environ.get(ENV_GEMINI_API_KEY, "").strip())


def get_gemini_api_key(config_path: Path | str | None = None) -> str:
    """Load Gemini API key from secure local storage or GEMINI_API_KEY env var."""
    saved = load_local_settings(config_path)
    encrypted = str(saved.get("gemini_api_key_dpapi", "") or "").strip()
    if encrypted:
        decoded = unprotect_secret(encrypted)
        if decoded:
            return decoded

    # Migrate legacy plaintext key if present in settings.json.
    legacy = str(saved.get("gemini_api_key", "") or "").strip()
    if legacy:
        if sys.platform == "win32":
            set_gemini_api_key(legacy, config_path=config_path)
        return legacy

    return os.environ.get(ENV_GEMINI_API_KEY, "").strip()


def set_gemini_api_key(api_key: str, config_path: Path | str | None = None) -> Path:
    """Persist Gemini API key encrypted via DPAPI (removing any plaintext field)."""
    clean = (api_key or "").strip()
    if sys.platform == "win32":
        token = protect_secret(clean) if clean else ""
        return save_local_settings(
            {
                "gemini_api_key_dpapi": token,
                "gemini_api_key": "",
            },
            config_path=config_path,
        )
    return save_local_settings({"gemini_api_key": clean}, config_path=config_path)
