"""Translation cache keyed by provider, model, language pair, glossary, context, and text."""

from __future__ import annotations

import hashlib
import threading
from typing import Protocol


class TranslationCacheBackend(Protocol):
    """Minimal persistence contract implemented by ProjectRepository or memory stores."""

    def get_cached_translation(self, cache_key: str) -> str | None: ...

    def put_cached_translations(
        self,
        items: list[tuple[str, str, str, str, str, str, str, str]],
    ) -> None: ...

    def count_cached_translations(self) -> int: ...

    def clear_translation_cache(self) -> int: ...


def build_cache_key(
    *,
    provider_id: str,
    model: str,
    source_language: str,
    target_language: str,
    source_text: str,
    glossary_hash: str = "",
    context_text: str = "",
    prompt_hash: str = "",
) -> str:
    """Create a deterministic SHA-256 hex digest for caching one translated segment."""
    canonical = "\x1f".join(
        [
            provider_id.strip().lower(),
            model.strip(),
            source_language.strip().lower(),
            target_language.strip().lower(),
            glossary_hash.strip(),
            prompt_hash.strip(),
            context_text.strip(),
            source_text.strip(),
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class InMemoryCacheBackend:
    """Thread-safe in-memory cache store used when no SQLite repository is attached."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: dict[str, str] = {}

    def get_cached_translation(self, cache_key: str) -> str | None:
        with self._lock:
            return self._items.get(cache_key)

    def put_cached_translations(
        self,
        items: list[tuple[str, str, str, str, str, str, str, str]],
    ) -> None:
        with self._lock:
            for item in items:
                self._items[item[0]] = item[6]

    def count_cached_translations(self) -> int:
        with self._lock:
            return len(self._items)

    def clear_translation_cache(self) -> int:
        with self._lock:
            n = len(self._items)
            self._items.clear()
            return n


class TranslationCache:
    """High-level translation cache wrapper backed by SQLite or memory."""

    def __init__(self, backend: TranslationCacheBackend | None = None) -> None:
        self._backend: TranslationCacheBackend = (
            backend if backend is not None else InMemoryCacheBackend()
        )
        self._lock = threading.Lock()

    def get(
        self,
        *,
        provider_id: str,
        model: str,
        source_language: str,
        target_language: str,
        source_text: str,
        glossary_hash: str = "",
        context_text: str = "",
        prompt_hash: str = "",
    ) -> str | None:
        key = build_cache_key(
            provider_id=provider_id,
            model=model,
            source_language=source_language,
            target_language=target_language,
            source_text=source_text,
            glossary_hash=glossary_hash,
            context_text=context_text,
            prompt_hash=prompt_hash,
        )
        with self._lock:
            return self._backend.get_cached_translation(key)

    def put_many(
        self,
        entries: list[dict[str, str]],
    ) -> None:
        if not entries:
            return
        payload: list[tuple[str, str, str, str, str, str, str, str]] = []
        for entry in entries:
            key = build_cache_key(
                provider_id=entry["provider_id"],
                model=entry["model"],
                source_language=entry["source_language"],
                target_language=entry["target_language"],
                source_text=entry["source_text"],
                glossary_hash=entry.get("glossary_hash", ""),
                context_text=entry.get("context_text", ""),
                prompt_hash=entry.get("prompt_hash", ""),
            )
            payload.append(
                (
                    key,
                    entry["provider_id"],
                    entry["model"],
                    entry["source_language"],
                    entry["target_language"],
                    entry["source_text"],
                    entry["translated_text"],
                    entry.get("glossary_hash", ""),
                )
            )
        with self._lock:
            self._backend.put_cached_translations(payload)

    def count(self) -> int:
        with self._lock:
            return self._backend.count_cached_translations()

    def clear(self) -> int:
        with self._lock:
            return self._backend.clear_translation_cache()
