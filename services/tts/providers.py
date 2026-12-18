"""Concrete Khmer TTS providers with explicit locale verification and registry."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path

import httpx

from core.tts import DEFAULT_GEMINI_TTS_MODEL, _synthesize_gemini_tts
from services.tts.base import (
    KhmerVoiceSpec,
    TTSProvider,
    TTSProviderCapabilities,
    TTSProviderConfig,
    TTSRawAudio,
    TTSRequest,
    UnsupportedKhmerVoiceError,
)

VERIFIED_EDGE_KHMER_VOICES: tuple[KhmerVoiceSpec, ...] = (
    KhmerVoiceSpec(
        voice_id="km-KH-PisethNeural",
        display_name="km-KH-PisethNeural (Male)",
        locale="km-KH",
        gender="Male",
        supports_speed=True,
        supports_pitch=True,
        supports_volume=True,
        verified_khmer=True,
    ),
    KhmerVoiceSpec(
        voice_id="km-KH-SreymomNeural",
        display_name="km-KH-SreymomNeural (Female)",
        locale="km-KH",
        gender="Female",
        supports_speed=True,
        supports_pitch=True,
        supports_volume=True,
        verified_khmer=True,
    ),
)

VERIFIED_GEMINI_KHMER_VOICES: tuple[KhmerVoiceSpec, ...] = (
    KhmerVoiceSpec(
        voice_id="Kore",
        display_name="Kore (Female)",
        locale="multilingual-km",
        gender="Female",
        supports_speed=False,
        supports_pitch=False,
        supports_volume=False,
        verified_khmer=True,
    ),
    KhmerVoiceSpec(
        voice_id="Puck",
        display_name="Puck (Male)",
        locale="multilingual-km",
        gender="Male",
        supports_speed=False,
        supports_pitch=False,
        supports_volume=False,
        verified_khmer=True,
    ),
    KhmerVoiceSpec(
        voice_id="Charon",
        display_name="Charon (Male)",
        locale="multilingual-km",
        gender="Male",
        supports_speed=False,
        supports_pitch=False,
        supports_volume=False,
        verified_khmer=True,
    ),
    KhmerVoiceSpec(
        voice_id="Aoede",
        display_name="Aoede (Female)",
        locale="multilingual-km",
        gender="Female",
        supports_speed=False,
        supports_pitch=False,
        supports_volume=False,
        verified_khmer=True,
    ),
    KhmerVoiceSpec(
        voice_id="Fenrir",
        display_name="Fenrir (Male)",
        locale="multilingual-km",
        gender="Male",
        supports_speed=False,
        supports_pitch=False,
        supports_volume=False,
        verified_khmer=True,
    ),
)

PROVIDER_UI_TO_ID: dict[str, str] = {
    "Edge TTS (Free)": "edge_tts",
    "edge_tts": "edge_tts",
    "Gemini TTS": "gemini_tts",
    "gemini_tts": "gemini_tts",
}


def resolve_tts_provider_id(label_or_id: str) -> str:
    """Normalize a UI provider label or provider ID into a canonical registry key."""
    cleaned = (label_or_id or "").strip()
    return PROVIDER_UI_TO_ID.get(cleaned, cleaned.lower() or "edge_tts")


def _format_edge_rate(speed_rate: float) -> str:
    pct = round((float(speed_rate) - 1.0) * 100.0)
    pct = max(-50, min(100, pct))
    return f"{pct:+d}%"


def _format_edge_pitch(pitch_hz: int) -> str:
    hz = max(-20, min(20, int(pitch_hz)))
    return f"{hz:+d}Hz"


def verify_live_edge_khmer_voices() -> list[str]:
    """Query Edge TTS live voice directory to confirm active `km-KH` voice ShortNames."""
    import edge_tts

    async def _list() -> list[str]:
        voices = await edge_tts.list_voices()
        return [
            str(v.get("ShortName"))
            for v in voices
            if str(v.get("Locale", "")).lower().startswith("km-")
        ]

    return asyncio.run(_list())


class EdgeKhmerTTSProvider(TTSProvider):
    """Microsoft Edge Neural TTS provider supporting native `km-KH` Khmer & pitch control."""

    @property
    def capabilities(self) -> TTSProviderCapabilities:
        return TTSProviderCapabilities(
            provider_id="edge_tts",
            display_name="Edge TTS (Free)",
            supports_khmer=True,
            supports_speed=True,
            supports_pitch=True,
            supports_volume=True,
            max_workers=2,
            max_concurrent_requests=2,
        )

    def list_khmer_voices(self) -> list[KhmerVoiceSpec]:
        return list(VERIFIED_EDGE_KHMER_VOICES)

    def synthesize(
        self,
        request: TTSRequest,
        output_dir: Path,
        file_stem: str,
    ) -> TTSRawAudio:
        spec = self.verify_khmer_support(request.voice_id)
        output_dir.mkdir(parents=True, exist_ok=True)
        raw_mp3 = output_dir / f"{file_stem}_raw.mp3"

        import edge_tts

        rate_arg = _format_edge_rate(request.speed_rate) if abs(request.speed_rate - 1.0) > 0.01 else "+0%"
        pitch_arg = _format_edge_pitch(request.pitch_hz) if request.pitch_hz != 0 else "+0Hz"

        async def _run() -> None:
            comm = edge_tts.Communicate(
                text=request.text,
                voice=spec.voice_id,
                rate=rate_arg,
                pitch=pitch_arg,
            )
            await comm.save(str(raw_mp3))

        asyncio.run(_run())
        if not raw_mp3.is_file() or raw_mp3.stat().st_size == 0:
            raise RuntimeError("Edge TTS returned an empty audio file.")

        return TTSRawAudio(
            file_path=str(raw_mp3),
            provider_id="edge_tts",
            voice_id=spec.voice_id,
            applied_pitch_natively=True,
            applied_speed_natively=abs(request.speed_rate - 1.0) > 0.01,
            applied_volume_natively=False,  # Volume applied cleanly in FFmpeg WAV pass
        )


class GeminiKhmerTTSProvider(TTSProvider):
    """Gemini TTS provider (no native pitch parameter; FFmpeg handles tempo & volume)."""

    def __init__(
        self,
        config: TTSProviderConfig,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        super().__init__(config)
        self._http_client = http_client

    @property
    def capabilities(self) -> TTSProviderCapabilities:
        return TTSProviderCapabilities(
            provider_id="gemini_tts",
            display_name="Gemini TTS",
            supports_khmer=True,
            supports_speed=False,
            supports_pitch=False,
            supports_volume=False,
            max_workers=2,
            max_concurrent_requests=2,
        )

    def list_khmer_voices(self) -> list[KhmerVoiceSpec]:
        return list(VERIFIED_GEMINI_KHMER_VOICES)

    def synthesize(
        self,
        request: TTSRequest,
        output_dir: Path,
        file_stem: str,
    ) -> TTSRawAudio:
        spec = self.verify_khmer_support(request.voice_id)
        if not self._config.api_key:
            raise RuntimeError("Gemini TTS requires a Gemini API key in Settings.")
        output_dir.mkdir(parents=True, exist_ok=True)
        raw_wav = output_dir / f"{file_stem}_raw.wav"
        _synthesize_gemini_tts(
            text=request.text,
            voice_id=spec.voice_id,
            output_wav_path=str(raw_wav),
            api_key=self._config.api_key,
            tts_model=DEFAULT_GEMINI_TTS_MODEL,
            http_client=self._http_client,
        )
        return TTSRawAudio(
            file_path=str(raw_wav),
            provider_id="gemini_tts",
            voice_id=spec.voice_id,
            applied_pitch_natively=False,
            applied_speed_natively=False,
            applied_volume_natively=False,
        )


TTSProviderFactory = Callable[..., TTSProvider]

TTS_PROVIDER_REGISTRY: dict[str, TTSProviderFactory] = {
    "edge_tts": EdgeKhmerTTSProvider,
    "gemini_tts": GeminiKhmerTTSProvider,
}


def register_tts_provider(provider_id: str, factory: TTSProviderFactory) -> None:
    """Register a custom TTSProvider implementation cleanly."""
    TTS_PROVIDER_REGISTRY[resolve_tts_provider_id(provider_id)] = factory


def create_tts_provider(
    config: TTSProviderConfig,
    *,
    http_client: httpx.Client | None = None,
) -> TTSProvider:
    """Instantiate a verified Khmer TTS provider from `TTS_PROVIDER_REGISTRY`."""
    key = resolve_tts_provider_id(config.provider_id)
    factory = TTS_PROVIDER_REGISTRY.get(key)
    if factory is None:
        raise UnsupportedKhmerVoiceError(
            f"Unsupported TTS provider '{config.provider_id}'. "
            f"Available providers: {sorted(TTS_PROVIDER_REGISTRY.keys())}"
        )
    if http_client is not None:
        try:
            return factory(config, http_client=http_client)
        except TypeError:
            return factory(config)
    return factory(config)
