"""Provider-independent Chinese-to-Khmer translation engine with chunking, cache, and rate limiting."""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path

import httpx

from core.models import Segment, SegmentStatus
from core.translator import (
    TranslationError,
    TranslationResult,
    _sleep_with_cancel,
    load_translation_prompt,
)
from services.translation.base import (
    ProviderConfig,
    TranslationChunk,
    TranslationChunkRequest,
    TranslationChunkResponse,
    TranslationProvider,
)
from services.translation.cache import TranslationCache
from services.translation.chunking import chunk_segments_sentence_aware
from services.translation.glossary import GlossaryEntry, compute_glossary_hash
from services.translation.providers import create_translation_provider
from services.translation.rate_limiter import SlidingWindowRateLimiter


@dataclass(slots=True)
class EngineTranslationSummary:
    """Detailed execution telemetry alongside TranslationResult."""

    result: TranslationResult
    provider_id: str
    model_used: str
    total_chunks: int
    cache_hits: int
    api_calls: int


class TranslationEngine:
    """Coordinates chunking, glossary consistency, context, cache, rate limiting, and retries."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        provider: TranslationProvider | None = None,
        cache: TranslationCache | None = None,
        rate_limiter: SlidingWindowRateLimiter | None = None,
        glossary: list[GlossaryEntry] | None = None,
        prompt_path: Path | str | None = None,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._config = config
        self._owns_provider = provider is None
        self._provider = provider or create_translation_provider(
            config, http_client=http_client
        )
        self._cache = cache if cache is not None else TranslationCache()
        limits = self._provider.limits
        self._rate_limiter = rate_limiter or SlidingWindowRateLimiter(
            requests_per_minute=limits.default_rpm,
            sleep_fn=sleep_fn,
        )
        self._glossary = list(glossary or [])
        self._prompt_path = prompt_path
        self._sleep_fn = sleep_fn

    def close(self) -> None:
        if self._owns_provider:
            self._provider.close()

    def translate(
        self,
        segments: list[Segment],
        *,
        source_language: str = "Chinese",
        target_language: str = "Khmer (km)",
        on_batch_updated: Callable[[list[Segment]], None] | None = None,
        on_progress: Callable[[int, str], None] | None = None,
        on_log: Callable[[str, str], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> EngineTranslationSummary:
        """Translate all segments cleanly while respecting provider limits and preserving order/timestamps."""
        if not segments:
            empty = TranslationResult(segments=[], translated_count=0, failed_count=0, errors=[])
            return EngineTranslationSummary(
                result=empty,
                provider_id=self._provider.provider_id,
                model_used=self._config.model,
                total_chunks=0,
                cache_hits=0,
                api_calls=0,
            )

        system_prompt = load_translation_prompt(self._prompt_path)
        prompt_hash = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:16]
        glossary_hash = compute_glossary_hash(self._glossary)
        limits = self._provider.limits

        chunks = chunk_segments_sentence_aware(
            segments,
            target_chars=limits.recommended_chunk_chars,
            max_chars=limits.max_chars_per_request,
            max_tokens=limits.max_tokens_per_request,
            context_sentences=self._config.context_sentences,
        )
        total_chunks = len(chunks)

        if on_log is not None:
            on_log(
                "INFO",
                (
                    f"Starting Khmer translation via '{self._provider.provider_id}' "
                    f"(model='{self._config.model}', {len(segments)} segment(s), "
                    f"{total_chunks} chunk(s), max_chars={limits.max_chars_per_request}, "
                    f"concurrency={limits.max_concurrent_requests}, "
                    f"cache={'on' if self._config.cache_enabled else 'off'})."
                ),
            )

        callback_lock = threading.Lock()
        stats_lock = threading.Lock()
        abort_event = threading.Event()

        resolved_by_pos: dict[int, Segment] = {}
        pos_by_index = {id(seg): i for i, seg in enumerate(segments)}
        cache_hits = 0
        api_calls = 0
        completed_chunks = 0
        errors: list[str] = []
        last_model_used = self._config.model

        def _is_aborted() -> bool:
            return abort_event.is_set() or bool(is_cancelled and is_cancelled())

        def _emit_batch(batch: list[Segment]) -> None:
            if on_batch_updated is not None and batch:
                with callback_lock:
                    on_batch_updated(batch)

        def _emit_log(lvl: str, msg: str) -> None:
            if on_log is not None:
                with callback_lock:
                    on_log(lvl, msg)

        def _mark_chunk_done(chunk_idx: int) -> None:
            nonlocal completed_chunks
            completed_chunks += 1
            if on_progress is not None:
                pct = int((completed_chunks / total_chunks) * 100)
                with callback_lock:
                    on_progress(pct, f"Translated chunk {completed_chunks}/{total_chunks}")

        def _process_chunk(chunk: TranslationChunk) -> list[Segment]:
            nonlocal cache_hits, api_calls, last_model_used

            if _is_aborted():
                return []

            ctx_key_text = "\n".join(chunk.context_before)
            cached_map: dict[int, str] = {}
            uncached_segs: list[Segment] = []

            for seg in chunk.segments:
                src = seg.original_text.strip()
                if not src:
                    cached_map[seg.index] = ""
                    continue
                if self._config.cache_enabled:
                    hit = self._cache.get(
                        provider_id=self._provider.provider_id,
                        model=self._config.model,
                        source_language=source_language,
                        target_language=target_language,
                        source_text=src,
                        glossary_hash=glossary_hash,
                        context_text=ctx_key_text,
                        prompt_hash=prompt_hash,
                    )
                    if hit is not None:
                        cached_map[seg.index] = hit
                        with stats_lock:
                            cache_hits += 1
                        continue
                uncached_segs.append(seg)

            # Fast path: every segment in this chunk came cleanly from cache or is blank.
            if not uncached_segs:
                ready = [
                    replace(
                        seg,
                        khmer_text=cached_map.get(seg.index, ""),
                        status=SegmentStatus.TRANSLATED,
                    )
                    for seg in chunk.segments
                ]
                _emit_batch(ready)
                with stats_lock:
                    _mark_chunk_done(chunk.chunk_index)
                return ready

            sub_chunk = TranslationChunk(
                chunk_index=chunk.chunk_index,
                segments=uncached_segs,
                context_before=chunk.context_before,
                char_count=sum(len(s.original_text.strip()) for s in uncached_segs),
                estimated_tokens=chunk.estimated_tokens,
            )
            request = TranslationChunkRequest(
                chunk=sub_chunk,
                source_language=source_language,
                target_language=target_language,
                system_prompt=system_prompt,
                glossary_entries=self._glossary,
            )

            max_attempts = max(1, int(self._config.max_retries) + 1)
            response: TranslationChunkResponse | None = None
            last_error: TranslationError | None = None
            id_range = f"#{chunk.segments[0].index}-#{chunk.segments[-1].index}"

            for attempt in range(1, max_attempts + 1):
                if _is_aborted():
                    break
                if not self._rate_limiter.acquire(is_cancelled=_is_aborted):
                    break
                try:
                    with stats_lock:
                        api_calls += 1
                    response = self._provider.translate_chunk(request)
                    break
                except Exception as exc:
                    last_error = (
                        exc
                        if isinstance(exc, TranslationError)
                        else TranslationError(str(exc), retryable=True)
                    )
                    if not last_error.retryable or attempt >= max_attempts:
                        break
                    retry_after = getattr(last_error, "retry_after", None)
                    delay = (
                        float(retry_after)
                        if retry_after is not None
                        else self._config.retry_base_delay_seconds * (2 ** (attempt - 1))
                    )
                    _emit_log(
                        "WARN",
                        (
                            f"Chunk {chunk.chunk_index}/{total_chunks} ({id_range}) "
                            f"attempt {attempt}/{max_attempts} failed: {last_error}. "
                            f"Retrying in {delay:.1f}s..."
                        ),
                    )
                    if _sleep_with_cancel(delay, _is_aborted, self._sleep_fn):
                        break

            if _is_aborted():
                return []

            if response is not None:
                if response.model_used:
                    with stats_lock:
                        last_model_used = response.model_used

                cache_batch: list[dict[str, str]] = []
                merged_map = dict(cached_map)
                for seg in uncached_segs:
                    translated_line = response.translations.get(seg.index, "").strip()
                    merged_map[seg.index] = translated_line
                    if self._config.cache_enabled and translated_line:
                        cache_batch.append(
                            {
                                "provider_id": self._provider.provider_id,
                                "model": self._config.model,
                                "source_language": source_language,
                                "target_language": target_language,
                                "source_text": seg.original_text.strip(),
                                "translated_text": translated_line,
                                "glossary_hash": glossary_hash,
                                "context_text": ctx_key_text,
                                "prompt_hash": prompt_hash,
                            }
                        )
                if cache_batch:
                    self._cache.put_many(cache_batch)

                ready = [
                    replace(
                        seg,
                        khmer_text=merged_map.get(seg.index, ""),
                        status=SegmentStatus.TRANSLATED,
                    )
                    for seg in chunk.segments
                ]
                _emit_batch(ready)
                with stats_lock:
                    _mark_chunk_done(chunk.chunk_index)
                return ready

            err_msg = str(last_error or "Unknown translation error.")
            full_err = f"Chunk {chunk.chunk_index}/{total_chunks} ({id_range}) failed: {err_msg}"
            _emit_log("ERROR", full_err)
            with stats_lock:
                errors.append(full_err)
                if last_error is not None and not last_error.retryable:
                    abort_event.set()
                _mark_chunk_done(chunk.chunk_index)

            failed_batch: list[Segment] = []
            for seg in chunk.segments:
                if seg.index in cached_map:
                    failed_batch.append(
                        replace(
                            seg,
                            khmer_text=cached_map[seg.index],
                            status=SegmentStatus.TRANSLATED,
                        )
                    )
                else:
                    failed_batch.append(replace(seg, status=SegmentStatus.ERROR))
            _emit_batch(failed_batch)
            return failed_batch

        max_workers = max(1, min(limits.max_concurrent_requests, total_chunks))
        try:
            if max_workers == 1:
                for chunk in chunks:
                    if _is_aborted():
                        break
                    done_segs = _process_chunk(chunk)
                    for seg_orig, seg_done in zip(chunk.segments, done_segs):
                        resolved_by_pos[pos_by_index[id(seg_orig)]] = seg_done
            else:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    future_map: dict[Future[list[Segment]], TranslationChunk] = {
                        pool.submit(_process_chunk, chunk): chunk for chunk in chunks
                    }
                    for fut in as_completed(future_map):
                        chunk = future_map[fut]
                        done_segs = fut.result()
                        for seg_orig, seg_done in zip(chunk.segments, done_segs):
                            resolved_by_pos[pos_by_index[id(seg_orig)]] = seg_done
        finally:
            if self._owns_provider:
                self._provider.close()

        # Reconstruct exact original segment sequence (and mark unrun segments if aborted fatally).
        ordered_segments: list[Segment] = []
        for idx, orig in enumerate(segments):
            if idx in resolved_by_pos:
                ordered_segments.append(resolved_by_pos[idx])
            elif abort_event.is_set():
                ordered_segments.append(replace(orig, status=SegmentStatus.ERROR))
            else:
                ordered_segments.append(orig)

        translated_count = sum(
            1 for s in ordered_segments if s.status == SegmentStatus.TRANSLATED
        )
        failed_count = sum(1 for s in ordered_segments if s.status == SegmentStatus.ERROR)

        if on_log is not None:
            on_log(
                "INFO",
                (
                    f"Translation finished: {translated_count} translated, {failed_count} failed, "
                    f"{cache_hits} cache hit(s), {api_calls} API call(s)."
                ),
            )

        res = TranslationResult(
            segments=ordered_segments,
            translated_count=translated_count,
            failed_count=failed_count,
            errors=errors,
        )
        return EngineTranslationSummary(
            result=res,
            provider_id=self._provider.provider_id,
            model_used=last_model_used,
            total_chunks=total_chunks,
            cache_hits=cache_hits,
            api_calls=api_calls,
        )
