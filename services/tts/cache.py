"""SQLite / in-memory cache for generated Khmer TTS segment WAV clips."""

from __future__ import annotations

import hashlib
import shutil
import threading
from pathlib import Path
from typing import Any, Protocol


class TTSCacheBackend(Protocol):
    """Minimal cache contract implemented by ProjectRepository or memory stores."""

    def get_cached_tts_audio(self, cache_key: str) -> dict[str, Any] | None: ...

    def put_cached_tts_audio(
        self,
        *,
        cache_key: str,
        provider_id: str,
        voice_id: str,
        khmer_text: str,
        audio_path: str,
        raw_duration: float,
        fitted_duration: float,
        speed_factor: float,
        status: str,
    ) -> None: ...

    def count_cached_tts_audio(self) -> int: ...

    def clear_tts_cache(self) -> int: ...


def build_tts_cache_key(
    *,
    provider_id: str,
    voice_id: str,
    khmer_text: str,
    speed_rate: float,
    volume_percent: int,
    pitch_hz: int,
    target_duration: float,
    max_fit_speed: float,
    sample_rate: int,
    channels: int,
) -> str:
    """Deterministic SHA-256 key over synthesis parameters & segment duration window."""
    canonical = "\x1f".join(
        [
            provider_id.strip().lower(),
            voice_id.strip(),
            f"{float(speed_rate):.2f}",
            str(int(volume_percent)),
            str(int(pitch_hz)),
            f"{round(float(target_duration), 2):.2f}",
            f"{float(max_fit_speed):.2f}",
            str(int(sample_rate)),
            str(int(channels)),
            khmer_text.strip(),
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class InMemoryTTSCacheBackend:
    """Thread-safe memory backend when running without a SQLite repository."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = {}

    def get_cached_tts_audio(self, cache_key: str) -> dict[str, Any] | None:
        with self._lock:
            item = self._entries.get(cache_key)
            if item is None:
                return None
            p = Path(item["audio_path"])
            if not p.is_file() or p.stat().st_size == 0:
                self._entries.pop(cache_key, None)
                return None
            return dict(item)

    def put_cached_tts_audio(self, **kwargs: Any) -> None:
        with self._lock:
            self._entries[kwargs["cache_key"]] = dict(kwargs)

    def count_cached_tts_audio(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear_tts_cache(self) -> int:
        with self._lock:
            n = len(self._entries)
            self._entries.clear()
            return n


class TTSAudioCache:
    """Caches generated Khmer TTS clips and copies them into per-segment WAV paths cleanly."""

    def __init__(self, backend: TTSCacheBackend | None = None) -> None:
        self._backend: TTSCacheBackend = (
            backend if backend is not None else InMemoryTTSCacheBackend()
        )
        self._lock = threading.Lock()

    def try_materialize(
        self,
        *,
        cache_key: str,
        target_wav_path: Path,
    ) -> dict[str, Any] | None:
        """If cached audio exists on disk, copy to `target_wav_path` (keeping clips separate)."""
        with self._lock:
            hit = self._backend.get_cached_tts_audio(cache_key)
        if hit is None:
            return None

        src = Path(hit["audio_path"])
        target_wav_path.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != target_wav_path.resolve():
            shutil.copy2(src, target_wav_path)
            hit = {**hit, "audio_path": str(target_wav_path)}
        return hit

    def store(
        self,
        *,
        cache_key: str,
        provider_id: str,
        voice_id: str,
        khmer_text: str,
        audio_path: str,
        raw_duration: float,
        fitted_duration: float,
        speed_factor: float,
        status: str,
    ) -> None:
        with self._lock:
            self._backend.put_cached_tts_audio(
                cache_key=cache_key,
                provider_id=provider_id,
                voice_id=voice_id,
                khmer_text=khmer_text,
                audio_path=audio_path,
                raw_duration=raw_duration,
                fitted_duration=fitted_duration,
                speed_factor=speed_factor,
                status=status,
            )

    def count(self) -> int:
        with self._lock:
            return self._backend.count_cached_tts_audio()

    def clear(self) -> int:
        with self._lock:
            return self._backend.clear_tts_cache()
