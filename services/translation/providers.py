"""Concrete translation provider backends (Gemini, OpenAI-compatible, Ollama) and factory."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from typing import Any

import httpx

from core.translator import (
    DEFAULT_GEMINI_MODEL,
    FALLBACK_GEMINI_MODELS,
    GEMINI_API_BASE_URL,
    TranslationError,
    _build_gemini_payload,
    _extract_gemini_error_message,
    _extract_response_text,
    _parse_batch_translations,
    _parse_retry_after,
)
from services.translation.base import (
    ProviderConfig,
    TranslationChunkRequest,
    TranslationChunkResponse,
    TranslationProvider,
)
from services.translation.glossary import format_glossary_prompt_block, match_glossary_for_text

_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"


def build_chunk_user_prompt(request: TranslationChunkRequest) -> str:
    """Format context (previous 1-2 sentences), matched glossary, and 1:1 segment JSON."""
    chunk = request.chunk
    items = [
        {
            "id": seg.index,
            "duration_sec": round(max(0.1, seg.end_seconds - seg.start_seconds), 2),
            "text": seg.original_text.strip(),
        }
        for seg in chunk.segments
    ]

    combined_source = "\n".join(seg.original_text for seg in chunk.segments)
    matched_glossary = match_glossary_for_text(request.glossary_entries, combined_source)
    # Also include entries explicitly matched in context_before so character consistency carries across cuts
    if chunk.context_before and request.glossary_entries:
        ctx_hits = match_glossary_for_text(
            request.glossary_entries, "\n".join(chunk.context_before)
        )
        seen = {(g.category, g.source_term) for g in matched_glossary}
        for g in ctx_hits:
            if (g.category, g.source_term) not in seen:
                matched_glossary.append(g)
                seen.add((g.category, g.source_term))

    sections: list[str] = [
        f"Source language: {request.source_language}",
        f"Target language: {request.target_language or 'Khmer (km)'}",
    ]

    glossary_block = format_glossary_prompt_block(matched_glossary)
    if glossary_block:
        sections.append(glossary_block)

    if chunk.context_before:
        ctx_lines = "\n".join(f"- {line}" for line in chunk.context_before)
        sections.append(
            "Previous context (for tone, gender/pronouns, and story continuity ONLY — DO NOT translate or include in output):\n"
            + ctx_lines
        )

    sections.append(
        f"Translate all {len(items)} numbered segments below into natural, conversational spoken Khmer.\n"
        "Preserve the story's meaning and dialogue tone. Avoid stiff literal translation.\n"
        "Keep exact numbering (`id`). Never merge, omit, or drop any segment.\n"
        'Return ONLY a JSON array of objects with exact keys `"id"` (integer) and `"khmer"` (string).\n\n'
        f"Segments:\n{json.dumps(items, ensure_ascii=False, indent=2)}"
    )
    return "\n\n".join(sections)


class GeminiTranslationProvider(TranslationProvider):
    """Google Gemini API provider supporting JSON schema responses and Flash fallbacks."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        super().__init__(config)
        if not config.api_key:
            raise TranslationError(
                "Gemini API key is missing. Enter your API key in Settings.",
                retryable=False,
            )
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=config.timeout_seconds)
        self._active_model = config.model or DEFAULT_GEMINI_MODEL
        self._model_lock = threading.Lock()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _call_once(self, model: str, system_prompt: str, user_prompt: str, request: TranslationChunkRequest):
        base = self._config.base_url or GEMINI_API_BASE_URL
        url = f"{base}/{model}:generateContent"
        payload = _build_gemini_payload(system_prompt=system_prompt, user_prompt=user_prompt)
        payload["generationConfig"]["temperature"] = self._config.temperature
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._config.api_key,
        }
        try:
            response = self._client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise TranslationError(f"Gemini API timed out: {exc}", retryable=True) from exc
        except httpx.RequestError as exc:
            raise TranslationError(f"Network error calling Gemini API: {exc}", retryable=True) from exc

        if response.status_code >= 400:
            msg = _extract_gemini_error_message(response)
            retryable = response.status_code in _RETRYABLE_STATUS_CODES
            err = TranslationError(msg, retryable=retryable, status_code=response.status_code)
            setattr(err, "retry_after", _parse_retry_after(response) if retryable else None)
            raise err

        try:
            data = response.json()
        except ValueError as exc:
            raise TranslationError(f"Invalid JSON envelope from Gemini API: {exc}", retryable=True) from exc

        raw_text = _extract_response_text(data)
        return _parse_batch_translations(raw_text, request.chunk.segments), raw_text

    def translate_chunk(self, request: TranslationChunkRequest) -> TranslationChunkResponse:
        with self._model_lock:
            model = request.model_override or self._active_model

        user_prompt = build_chunk_user_prompt(request)
        try:
            mapping, raw = self._call_once(model, request.system_prompt, user_prompt, request)
            return TranslationChunkResponse(translations=mapping, model_used=model, raw_text=raw)
        except TranslationError as exc:
            if exc.status_code not in (429, 503):
                raise
            # Try secondary Flash models cleanly when primary is overloaded.
            for fb in [m for m in FALLBACK_GEMINI_MODELS if m != model]:
                try:
                    mapping, raw = self._call_once(fb, request.system_prompt, user_prompt, request)
                    with self._model_lock:
                        self._active_model = fb
                    return TranslationChunkResponse(translations=mapping, model_used=fb, raw_text=raw)
                except TranslationError as fb_exc:
                    if fb_exc.status_code in (400, 401, 403):
                        raise fb_exc
            raise


class OpenAICompatibleTranslationProvider(TranslationProvider):
    """OpenAI `/v1/chat/completions`-compatible provider (OpenAI, DeepSeek, Groq, vLLM, etc.)."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        http_client: httpx.Client | None = None,
        require_api_key: bool = True,
    ) -> None:
        super().__init__(config)
        if require_api_key and not config.api_key:
            raise TranslationError(
                f"API key is missing for provider '{config.provider_id}'.",
                retryable=False,
            )
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=config.timeout_seconds)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _endpoint(self) -> str:
        base = self._config.base_url or DEFAULT_OPENAI_BASE_URL
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def translate_chunk(self, request: TranslationChunkRequest) -> TranslationChunkResponse:
        model = request.model_override or self._config.model or "gpt-4o-mini"
        user_prompt = build_chunk_user_prompt(request)
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._config.api_key:
            headers["Authorization"] = f"Bearer {self._config.api_key}"

        payload: dict[str, Any] = {
            "model": model,
            "temperature": self._config.temperature,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        try:
            response = self._client.post(self._endpoint(), headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise TranslationError(
                f"{self.provider_id} request timed out: {exc}", retryable=True
            ) from exc
        except httpx.RequestError as exc:
            raise TranslationError(
                f"Network error calling {self.provider_id}: {exc}", retryable=True
            ) from exc

        if response.status_code >= 400:
            retryable = response.status_code in _RETRYABLE_STATUS_CODES
            err = TranslationError(
                _extract_gemini_error_message(response),
                retryable=retryable,
                status_code=response.status_code,
            )
            setattr(err, "retry_after", _parse_retry_after(response) if retryable else None)
            raise err

        try:
            data = response.json()
            choices = data.get("choices") or []
            raw_text = str(choices[0]["message"]["content"]).strip()
        except Exception as exc:
            raise TranslationError(
                f"Invalid chat completion response from {self.provider_id}: {exc}",
                retryable=True,
            ) from exc

        mapping = _parse_batch_translations(raw_text, request.chunk.segments)
        return TranslationChunkResponse(translations=mapping, model_used=model, raw_text=raw_text)


class OllamaTranslationProvider(OpenAICompatibleTranslationProvider):
    """Local Ollama provider using OpenAI-compatible `/v1/chat/completions` without API key."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not config.base_url:
            config.base_url = DEFAULT_OLLAMA_BASE_URL
        if not config.model:
            config.model = "qwen2.5:7b"
        super().__init__(config, http_client=http_client, require_api_key=False)


ProviderFactory = Callable[..., TranslationProvider]

PROVIDER_REGISTRY: dict[str, ProviderFactory] = {
    "gemini": GeminiTranslationProvider,
    "openai_compatible": OpenAICompatibleTranslationProvider,
    "ollama": OllamaTranslationProvider,
}


def register_translation_provider(provider_id: str, factory: ProviderFactory) -> None:
    """Register a custom TranslationProvider implementation under `provider_id`."""
    PROVIDER_REGISTRY[provider_id.strip().lower()] = factory


def create_translation_provider(
    config: ProviderConfig,
    *,
    http_client: httpx.Client | None = None,
) -> TranslationProvider:
    """Instantiate a configured TranslationProvider from `PROVIDER_REGISTRY`."""
    key = (config.provider_id or "gemini").strip().lower()
    factory = PROVIDER_REGISTRY.get(key)
    if factory is None:
        raise TranslationError(
            f"Unsupported translation provider '{config.provider_id}'. "
            f"Available: {sorted(PROVIDER_REGISTRY.keys())}",
            retryable=False,
        )
    if http_client is not None:
        try:
            return factory(config, http_client=http_client)
        except TypeError:
            return factory(config)
    return factory(config)
