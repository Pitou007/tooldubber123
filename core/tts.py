"""Khmer Text-to-Speech synthesis and duration fitting (Phase 4)."""

from __future__ import annotations

import asyncio
import base64
import json
import shutil
import subprocess
import sys
import wave
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import httpx

from core.models import Segment, SegmentStatus
from core.translator import GEMINI_API_BASE_URL

TTS_PROVIDERS = ["Edge TTS (Free)", "Gemini TTS"]

EDGE_TTS_VOICES = [
    "km-KH-PisethNeural (Male)",
    "km-KH-SreymomNeural (Female)",
]

GEMINI_TTS_VOICES = [
    "Kore (Female)",
    "Puck (Male)",
    "Charon (Male)",
    "Aoede (Female)",
    "Fenrir (Male)",
]

DEFAULT_TTS_PROVIDER = TTS_PROVIDERS[0]
DEFAULT_EDGE_VOICE = EDGE_TTS_VOICES[0]
DEFAULT_GEMINI_TTS_VOICE = GEMINI_TTS_VOICES[0]
DEFAULT_GEMINI_TTS_MODEL = "gemini-3.8-flash-tts"
MAX_SPEED_FACTOR = 1.3
TARGET_SAMPLE_RATE = 44100
TARGET_CHANNELS = 2


@dataclass(slots=True)
class TTSBatchResult:
    """Summary returned after generating and fitting TTS clips for all segments."""

    segments: list[Segment]
    ok_count: int
    overflow_count: int
    error_count: int
    output_dir: str
    errors: list[str]


def _subprocess_creation_flags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


def voices_for_provider(provider: str) -> list[str]:
    """Return UI voice options for the selected TTS provider."""
    if provider == "Gemini TTS":
        return list(GEMINI_TTS_VOICES)
    return list(EDGE_TTS_VOICES)


def resolve_voice_id(voice_label: str) -> str:
    """Strip parenthesized gender/description suffix from a UI voice label."""
    text = (voice_label or "").strip()
    if "(" in text:
        text = text.split("(", 1)[0].strip()
    return text or "km-KH-PisethNeural"


def probe_audio_duration(audio_path: str) -> float:
    """Measure an audio file's duration in seconds using wave or ffprobe."""
    path = Path(audio_path)
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Audio file is missing or empty: {audio_path}")

    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                rate = wf.getframerate()
                frames = wf.getnframes()
                if rate > 0:
                    return frames / float(rate)
        except wave.Error:
            pass

    ffprobe_path = shutil.which("ffprobe")
    if not ffprobe_path:
        raise RuntimeError("ffprobe is required to measure synthesized audio duration.")

    result = subprocess.run(
        [
            ffprobe_path,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        check=False,
        creationflags=_subprocess_creation_flags(),
    )
    if result.returncode != 0 or not result.stdout:
        raise RuntimeError(f"ffprobe could not read duration for '{path.name}'.")

    payload = json.loads(result.stdout)
    raw_dur = (payload.get("format") or {}).get("duration")
    if raw_dur is None:
        for stream in payload.get("streams", []):
            if stream.get("duration") is not None:
                raw_dur = stream["duration"]
                break
    if raw_dur is None:
        raise RuntimeError(f"Duration missing from ffprobe output for '{path.name}'.")
    return max(0.0, float(raw_dur))


def _synthesize_edge_tts(text: str, voice_id: str, output_mp3_path: str) -> str:
    """Synthesize speech using edge-tts into an MP3 file."""
    import edge_tts

    async def _run() -> None:
        comm = edge_tts.Communicate(text=text, voice=voice_id)
        await comm.save(output_mp3_path)

    asyncio.run(_run())
    out = Path(output_mp3_path)
    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError("Edge TTS returned an empty audio file.")
    return str(out)


def _synthesize_gemini_tts(
    text: str,
    voice_id: str,
    output_wav_path: str,
    api_key: str,
    tts_model: str = DEFAULT_GEMINI_TTS_MODEL,
    http_client: httpx.Client | None = None,
) -> str:
    """Synthesize speech via Gemini TTS generateContent audio modality into a WAV file."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise RuntimeError("Gemini TTS requires a Gemini API key in Settings.")

    url = f"{GEMINI_API_BASE_URL}/{tts_model}:generateContent"
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            "Speak the following Khmer line naturally at a conversational pace:\n"
                            f"{text}"
                        )
                    }
                ],
            }
        ],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {
                        "voiceName": voice_id,
                    }
                }
            },
        },
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": clean_key,
    }

    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=60.0)
    try:
        response = client.post(url, headers=headers, json=payload)
    except httpx.RequestError as exc:
        raise RuntimeError(f"Gemini TTS network error: {exc}") from exc
    finally:
        if owns_client:
            client.close()

    if response.status_code >= 400:
        detail = response.text.strip()[:250]
        try:
            err = response.json().get("error", {})
            if err.get("message"):
                detail = err["message"]
        except Exception:
            pass
        raise RuntimeError(f"Gemini TTS failed (HTTP {response.status_code}): {detail}")

    data = response.json()
    candidates = data.get("candidates") or []
    inline_data = None
    for cand in candidates:
        parts = ((cand.get("content") or {}).get("parts")) or []
        for part in parts:
            if isinstance(part, dict) and "inlineData" in part:
                inline_data = part["inlineData"]
                break
        if inline_data:
            break

    if not inline_data or not inline_data.get("data"):
        raise RuntimeError("Gemini TTS returned no inline audio data.")

    raw_bytes = base64.b64decode(inline_data["data"])
    mime_type = str(inline_data.get("mimeType") or "").lower()
    out_path = Path(output_wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if "wav" in mime_type:
        out_path.write_bytes(raw_bytes)
    else:
        # Gemini inline PCM output defaults to 24kHz, 16-bit signed mono PCM.
        sample_rate = 24000
        if "rate=" in mime_type:
            try:
                rate_part = mime_type.split("rate=", 1)[1].split(";", 1)[0]
                sample_rate = int(rate_part)
            except ValueError:
                sample_rate = 24000
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(raw_bytes)

    if not out_path.is_file() or out_path.stat().st_size == 0:
        raise RuntimeError("Gemini TTS produced an empty audio file.")
    return str(out_path)


def synthesize_raw_tts(
    text: str,
    output_dir: Path | str,
    file_stem: str,
    provider: str = DEFAULT_TTS_PROVIDER,
    voice_label: str = DEFAULT_EDGE_VOICE,
    gemini_api_key: str = "",
) -> str:
    """Synthesize a single line of text with the chosen TTS provider."""
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("Khmer text is empty; cannot synthesize speech.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    voice_id = resolve_voice_id(voice_label)

    if provider == "Gemini TTS":
        raw_path = out_dir / f"{file_stem}_raw.wav"
        return _synthesize_gemini_tts(
            text=clean_text,
            voice_id=voice_id,
            output_wav_path=str(raw_path),
            api_key=gemini_api_key,
        )

    raw_path = out_dir / f"{file_stem}_raw.mp3"
    return _synthesize_edge_tts(
        text=clean_text,
        voice_id=voice_id,
        output_mp3_path=str(raw_path),
    )


def fit_audio_to_segment(
    raw_audio_path: str,
    output_wav_path: str,
    segment_duration: float,
    max_speed: float = MAX_SPEED_FACTOR,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    channels: int = TARGET_CHANNELS,
    volume_percent: int = 100,
    manual_speed: float | None = None,
    min_speed: float = 0.75,
) -> tuple[float, float, float, SegmentStatus]:
    """Normalize a TTS clip to PCM WAV and fit duration with bounded speed/volume adjustment.

    Never assumes synthesized speech duration equals dialogue duration; probes actual
    input and output WAV durations and guards against extreme time stretching.
    """
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise RuntimeError(
            "FFmpeg is missing or not found on PATH. Install FFmpeg to process TTS audio."
        )

    target_dur = max(0.2, float(segment_duration))
    raw_dur = probe_audio_duration(raw_audio_path)

    if manual_speed is not None:
        speed_factor = max(float(min_speed), min(float(max_speed), float(manual_speed)))
        estimated_dur = raw_dur / max(0.1, speed_factor)
        status = SegmentStatus.OK if estimated_dur <= target_dur + 0.05 else SegmentStatus.OVERFLOW
    elif raw_dur <= target_dur:
        speed_factor = 1.0
        status = SegmentStatus.OK
    else:
        needed = raw_dur / target_dur
        if needed <= max_speed:
            speed_factor = round(needed, 4)
            status = SegmentStatus.OK
        else:
            speed_factor = float(max_speed)
            status = SegmentStatus.OVERFLOW

    out_path = Path(output_wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    filters: list[str] = []
    if abs(speed_factor - 1.0) > 0.002:
        # Support any bounded factor safely via chained atempo filters (FFmpeg accepts 0.5..2.0 per stage).
        rem = speed_factor
        while rem > 2.0:
            filters.append("atempo=2.0000")
            rem /= 2.0
        while rem < 0.5:
            filters.append("atempo=0.5000")
            rem /= 0.5
        filters.append(f"atempo={rem:.4f}")

    vol_ratio = max(0.0, min(2.0, float(volume_percent) / 100.0))
    if abs(vol_ratio - 1.0) > 0.005:
        filters.append(f"volume={vol_ratio:.3f}")

    cmd = [
        ffmpeg_path,
        "-y",
        "-i",
        str(raw_audio_path),
    ]
    if filters:
        cmd.extend(["-af", ",".join(filters)])
    cmd.extend(
        [
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(int(sample_rate)),
            "-ac",
            str(int(channels)),
            str(out_path),
        ]
    )

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
        creationflags=_subprocess_creation_flags(),
    )
    if result.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
        detail = (result.stderr or "").strip().splitlines()
        msg = detail[-1] if detail else f"exit code {result.returncode}"
        raise RuntimeError(f"FFmpeg audio fitting failed: {msg}")

    fitted_dur = probe_audio_duration(str(out_path))
    final_status = (
        SegmentStatus.OK
        if fitted_dur <= target_dur + 0.05
        else SegmentStatus.OVERFLOW
    )
    return round(raw_dur, 3), round(fitted_dur, 3), round(speed_factor, 2), final_status


def generate_tts_for_segments(
    segments: list[Segment],
    output_dir: Path | str,
    provider: str = DEFAULT_TTS_PROVIDER,
    voice_label: str = DEFAULT_EDGE_VOICE,
    gemini_api_key: str = "",
    max_speed: float = MAX_SPEED_FACTOR,
    on_segment_updated: Callable[[Segment], None] | None = None,
    on_progress: Callable[[int, str], None] | None = None,
    on_log: Callable[[str, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> TTSBatchResult:
    """Synthesize and duration-fit Khmer TTS clips for all segments."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total = len(segments)
    if total == 0:
        return TTSBatchResult([], 0, 0, 0, str(out_dir), [])

    if on_log is not None:
        on_log(
            "INFO",
            (
                f"Starting Khmer TTS ({provider}, voice: {resolve_voice_id(voice_label)}) "
                f"for {total} segment(s)..."
            ),
        )

    updated: list[Segment] = []
    ok_count = 0
    overflow_count = 0
    error_count = 0
    errors: list[str] = []

    for pos, seg in enumerate(segments, start=1):
        if is_cancelled is not None and is_cancelled():
            break

        if on_progress is not None:
            pct = int(((pos - 1) / total) * 100)
            on_progress(pct, f"Generating voice {pos}/{total} (segment #{seg.index})...")

        if not seg.khmer_text.strip():
            err_msg = f"Segment #{seg.index} has empty Khmer text."
            errors.append(err_msg)
            error_count += 1
            err_seg = replace(
                seg,
                audio_path="",
                raw_audio_duration=0.0,
                fitted_audio_duration=0.0,
                speed_factor=1.0,
                status=SegmentStatus.ERROR,
            )
            updated.append(err_seg)
            if on_log is not None:
                on_log("ERROR", err_msg)
            if on_segment_updated is not None:
                on_segment_updated(err_seg)
            continue

        try:
            stem = f"seg_{seg.index:04d}"
            raw_path = synthesize_raw_tts(
                text=seg.khmer_text,
                output_dir=out_dir,
                file_stem=stem,
                provider=provider,
                voice_label=voice_label,
                gemini_api_key=gemini_api_key,
            )
            fitted_wav = out_dir / f"{stem}_fitted.wav"
            seg_dur = max(0.2, seg.end_seconds - seg.start_seconds)
            raw_dur, fitted_dur, speed, status = fit_audio_to_segment(
                raw_audio_path=raw_path,
                output_wav_path=str(fitted_wav),
                segment_duration=seg_dur,
                max_speed=max_speed,
            )

            done_seg = replace(
                seg,
                audio_path=str(fitted_wav),
                raw_audio_duration=raw_dur,
                fitted_audio_duration=fitted_dur,
                speed_factor=speed,
                status=status,
            )
            updated.append(done_seg)

            if status == SegmentStatus.OVERFLOW:
                overflow_count += 1
                if on_log is not None:
                    on_log(
                        "WARN",
                        (
                            f"Segment #{seg.index} overflow: {fitted_dur:.2f}s > {seg_dur:.2f}s "
                            f"(sped up {speed:.2f}x from {raw_dur:.2f}s)."
                        ),
                    )
            else:
                ok_count += 1
                if on_log is not None and speed > 1.0:
                    on_log(
                        "INFO",
                        (
                            f"Segment #{seg.index} OK: fitted {raw_dur:.2f}s -> "
                            f"{fitted_dur:.2f}s at {speed:.2f}x."
                        ),
                    )

            if on_segment_updated is not None:
                on_segment_updated(done_seg)
        except Exception as exc:
            err_msg = f"Segment #{seg.index} TTS failed: {exc}"
            errors.append(err_msg)
            error_count += 1
            err_seg = replace(
                seg,
                audio_path="",
                raw_audio_duration=0.0,
                fitted_audio_duration=0.0,
                speed_factor=1.0,
                status=SegmentStatus.ERROR,
            )
            updated.append(err_seg)
            if on_log is not None:
                on_log("ERROR", err_msg)
            if on_segment_updated is not None:
                on_segment_updated(err_seg)

        if on_progress is not None:
            pct = int((pos / total) * 100)
            on_progress(pct, f"Generated voice {pos}/{total}")

    return TTSBatchResult(
        segments=updated,
        ok_count=ok_count,
        overflow_count=overflow_count,
        error_count=error_count,
        output_dir=str(out_dir),
        errors=errors,
    )
