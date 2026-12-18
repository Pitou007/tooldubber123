"""NVENC hardware encoder probing and libx264 fallback helpers."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass

from infrastructure.ffmpeg_runner import subprocess_creation_flags


@dataclass(frozen=True, slots=True)
class NVENCConfig:
    """RTX 4050 NVENC baseline parameters + libx264 software fallback."""

    encoder: str = "h264_nvenc"
    preset: str = "p4"
    tune: str = "hq"
    rc: str = "vbr"
    cq: int = 23
    fallback_encoder: str = "libx264"
    fallback_preset: str = "medium"
    fallback_crf: int = 20
    audio_codec: str = "aac"
    audio_bitrate: str = "192k"
    audio_sample_rate: int = 44100
    rendering_workers: int = 1


def detect_nvenc_support(ffmpeg_path: str | None = None) -> tuple[bool, str]:
    """Detect whether FFmpeg + local NVIDIA GPU can actually run `h264_nvenc`."""
    exe = ffmpeg_path or shutil.which("ffmpeg")
    if not exe:
        return False, "FFmpeg executable not found on PATH."

    flags = subprocess_creation_flags()
    try:
        enc_res = subprocess.run(
            [exe, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
            creationflags=flags,
        )
    except Exception as exc:
        return False, f"Could not query FFmpeg encoders: {exc}"

    if "h264_nvenc" not in (enc_res.stdout or ""):
        return False, "Installed FFmpeg build does not list h264_nvenc."

    # Run a 1-frame smoke encode so driver/GPU mismatches are detected accurately before full render.
    try:
        smoke = subprocess.run(
            [
                exe,
                "-hide_banner",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=128x128:d=0.05",
                "-vframes",
                "1",
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p4",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=12,
            check=False,
            creationflags=flags,
        )
    except Exception as exc:
        return False, f"NVENC smoke check error: {exc}"

    if smoke.returncode == 0:
        return True, "h264_nvenc hardware encoder verified."

    lines = (smoke.stderr or "").strip().splitlines()
    reason = lines[-1] if lines else f"exit code {smoke.returncode}"
    return False, f"h264_nvenc unavailable ({reason}); using libx264 fallback."


def is_nvenc_runtime_error(message: str) -> bool:
    """Return True if an FFmpeg error message indicates NVENC/CUDA encode failure."""
    msg = (message or "").lower()
    return any(
        tok in msg
        for tok in (
            "nvenc",
            "nvcuda",
            "cuda",
            "openencodesessionex",
            "no capable devices",
            "h264_nvenc",
        )
    )


def build_video_encoder_args(
    encoder_choice: str = "auto",
    *,
    quality_mode: str = "final",
    nvenc_cfg: NVENCConfig | None = None,
    nvenc_available: bool | None = None,
) -> tuple[list[str], str]:
    """Return `(ffmpeg_video_codec_args, resolved_encoder_name)`."""
    cfg = nvenc_cfg or NVENCConfig()
    choice = (encoder_choice or "auto").strip().lower()

    if choice == "copy":
        return ["-c:v", "copy"], "copy"

    if quality_mode == "preview":
        return [
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "28",
            "-pix_fmt",
            "yuv420p",
        ], "libx264"

    want_nvenc = choice in ("auto", "h264_nvenc", "nvenc")
    if want_nvenc:
        nvenc_ok = nvenc_available if nvenc_available is not None else detect_nvenc_support()[0]
        if nvenc_ok:
            return [
                "-c:v",
                cfg.encoder,
                "-preset",
                cfg.preset,
                "-tune",
                cfg.tune,
                "-rc",
                cfg.rc,
                "-cq",
                str(cfg.cq),
                "-b:v",
                "0",
                "-pix_fmt",
                "yuv420p",
            ], cfg.encoder
        if choice == "h264_nvenc":
            # Explicitly requested h264_nvenc on machine without NVENC -> still fallback safely or fail?
            # Requirement: "Detect NVENC availability. Use libx264 fallback."
            pass

    return [
        "-c:v",
        cfg.fallback_encoder,
        "-preset",
        cfg.fallback_preset,
        "-crf",
        str(cfg.fallback_crf),
        "-pix_fmt",
        "yuv420p",
    ], cfg.fallback_encoder
