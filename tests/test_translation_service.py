"""Tests for provider-independent Chinese-to-Khmer translation architecture."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import httpx
import pytest

from core.models import Segment, SegmentStatus
from database.repository import ProjectRepository
from services.translation import (
    GLOSSARY_CATEGORIES,
    GlossaryEntry,
    ProviderConfig,
    ProviderLimits,
    SlidingWindowRateLimiter,
    TranslationCache,
    TranslationChunkRequest,
    TranslationChunkResponse,
    TranslationEngine,
    TranslationProvider,
    chunk_segments_sentence_aware,
    compute_glossary_hash,
    create_translation_provider,
    export_glossary_json,
    format_glossary_prompt_block,
    import_glossary_json,
    match_glossary_for_text,
    register_translation_provider,
)


def test_provider_limits_clamping_and_factory() -> None:
    # Providers must respect their distinct char/token/concurrency limits
    ollama_cfg = ProviderConfig(
        provider_id="ollama",
        model="qwen2.5:7b",
        default_chunk_chars=500,
        max_chunk_chars=800,
        concurrent_requests=3,
    )
    eff_ollama = ollama_cfg.effective_limits()
    assert eff_ollama.max_chars_per_request == 600
    assert eff_ollama.max_tokens_per_request == 2048
    assert eff_ollama.max_concurrent_requests == 1

    # OpenAI-compatible provider sends proper Bearer + chat completions request
    seen_urls: list[str] = []

    def openai_handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        assert request.headers["Authorization"] == "Bearer sk-test"
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "gpt-4o-mini"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                [{"id": 1, "khmer": "សួស្តី!"}], ensure_ascii=False
                            )
                        }
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(openai_handler)) as client:
        provider = create_translation_provider(
            ProviderConfig(
                provider_id="openai_compatible",
                model="gpt-4o-mini",
                api_key="sk-test",
                base_url="https://mock.openai.local/v1",
            ),
            http_client=client,
        )
        chunks = chunk_segments_sentence_aware(
            [Segment(index=1, start_seconds=0.0, end_seconds=2.0, original_text="你好！")],
            target_chars=500,
            max_chars=800,
        )
        resp = provider.translate_chunk(
            TranslationChunkRequest(
                chunk=chunks[0],
                source_language="Chinese",
                target_language="Khmer (km)",
                system_prompt="Prompt",
            )
        )
    assert resp.translations == {1: "សួស្តី!"}
    assert seen_urls == ["https://mock.openai.local/v1/chat/completions"]

    # Custom provider registration works cleanly
    class DummyCustomProvider(TranslationProvider):
        @property
        def limits(self) -> ProviderLimits:
            return ProviderLimits(300, 1024, 200, 2, 30)

        def translate_chunk(self, request: TranslationChunkRequest) -> TranslationChunkResponse:
            return TranslationChunkResponse(
                translations={s.index: f"KM:{s.original_text}" for s in request.chunk.segments}
            )

    register_translation_provider("custom_dummy", DummyCustomProvider)
    custom = create_translation_provider(ProviderConfig(provider_id="custom_dummy", model="m1"))
    assert custom.limits.max_chars_per_request == 300


def test_sentence_aware_chunking_chars_tokens_and_context() -> None:
    # Build segments spanning > 500 chars with explicit sentence-ending punctuation
    segs = [
        Segment(
            index=i,
            start_seconds=float(i - 1) * 3.0,
            end_seconds=float(i) * 3.0 - 0.2,
            original_text=("这是第" + str(i) + "句很长的中文台词，大家一定要小心行事" + ("！" if i % 2 == 0 else "，"))
            + ("林风立刻带着大家前往青云宗大殿汇合" + ("。" if i % 2 == 0 else "。")),
        )
        for i in range(1, 25)
    ]

    chunks = chunk_segments_sentence_aware(
        segs,
        target_chars=500,
        max_chars=800,
        max_tokens=4096,
        context_sentences=2,
    )
    assert len(chunks) >= 2
    assert sum(len(c.segments) for c in chunks) == len(segs)
    assert [s.index for c in chunks for s in c.segments] == [s.index for s in segs]

    for idx, ch in enumerate(chunks):
        assert ch.char_count <= 800
        assert ch.estimated_tokens <= 4096
        if idx == 0:
            assert ch.context_before == []
        else:
            # Carries previous 2 sentences as read-only context
            assert len(ch.context_before) == 2
            prev_last = chunks[idx - 1].segments[-1].original_text.strip()
            assert ch.context_before[-1] == prev_last


def test_glossary_categories_matching_hashing_and_sqlite_crud(tmp_path: Path) -> None:
    assert [k for k, _ in GLOSSARY_CATEGORIES] == [
        "character",
        "location",
        "title",
        "family",
        "terminology",
    ]

    repo = ProjectRepository(db_path=tmp_path / "glossary.db", workspaces_root=tmp_path / "ws")
    proj = repo.create_project("Wuxia Ep 1", source_type="video", source_path="ep1.mp4")

    entries = [
        GlossaryEntry(category="Character Name", source_term="林风", target_term="លីន ហ្វឹង", project_id=proj.id),
        GlossaryEntry(category="Location", source_term="青云宗", target_term="និកាយឈីងយុន", project_id=proj.id),
        GlossaryEntry(category="Title", source_term="长老", target_term="ព្រឹទ្ធាចារ្យ", project_id=proj.id),
        GlossaryEntry(category="Family Relationship", source_term="师兄", target_term="សិស្សច្បង", project_id=proj.id),
        GlossaryEntry(category="Special Terminology", source_term="灵力", target_term="ថាមពលវិញ្ញាណ", project_id=proj.id),
    ]
    saved = [repo.upsert_glossary_entry(e) for e in entries]
    loaded = repo.list_glossary_entries(project_id=proj.id)
    assert len(loaded) == 5

    hits = match_glossary_for_text(loaded, "林风对师兄说：长老在青云宗等我们。")
    assert {h.source_term for h in hits} == {"林风", "师兄", "长老", "青云宗"}
    block = format_glossary_prompt_block(hits)
    assert "[Character Name]" in block
    assert "លីន ហ្វឹង" in block
    assert "[Family Relationship]" in block

    h1 = compute_glossary_hash(loaded)
    modified = [GlossaryEntry(category="character", source_term="林风", target_term="លីន ហ្វុង")]
    h2 = compute_glossary_hash(modified)
    assert h1 != h2

    json_file = tmp_path / "glossary.json"
    export_glossary_json(loaded, json_file)
    reimported = import_glossary_json(json_file, project_id=proj.id)
    assert len(reimported) == 5

    repo.delete_glossary_entry(saved[0].id)
    assert len(repo.list_glossary_entries(project_id=proj.id)) == 4


def test_engine_concurrent_rate_limit_retries_and_sqlite_cache(tmp_path: Path) -> None:
    prompt_file = tmp_path / "translate.txt"
    prompt_file.write_text("Translate Chinese to natural spoken Khmer.", encoding="utf-8")

    repo = ProjectRepository(db_path=tmp_path / "cache.db", workspaces_root=tmp_path / "ws")
    glossary = [
        GlossaryEntry(category="character", source_term="林风", target_term="លីន ហ្វឹង"),
        GlossaryEntry(category="title", source_term="长老", target_term="ព្រឹទ្ធាចារ្យ"),
    ]

    # 6 segments sized so chunking creates multiple chunks (~250 chars each -> 3 chunks)
    filler = "林风赶快前往大殿向长老汇报情况，千万不要耽误时间。"  # 23 chars
    segments = [
        Segment(
            index=i,
            start_seconds=float(i - 1) * 2.0,
            end_seconds=float(i) * 2.0 - 0.1,
            original_text=f"第{i}段：{filler * 10}。",
            status=SegmentStatus.TRANSCRIBED,
        )
        for i in range(1, 7)
    ]

    lock = threading.Lock()
    call_log: list[tuple[list[int], bool, bool]] = []
    flaky_once = {"triggered": False}

    class FakeProvider(TranslationProvider):
        def translate_chunk(self, request: TranslationChunkRequest) -> TranslationChunkResponse:
            from services.translation.providers import build_chunk_user_prompt

            prompt_text = build_chunk_user_prompt(request)
            ids = [s.index for s in request.chunk.segments]
            has_glossary = "លីន ហ្វឹង" in prompt_text
            has_context = "Previous context" in prompt_text

            with lock:
                call_log.append((ids, has_glossary, has_context))
                if not flaky_once["triggered"]:
                    flaky_once["triggered"] = True
                    from core.translator import TranslationError

                    raise TranslationError("HTTP 503 temporary overload", retryable=True, status_code=503)

            return TranslationChunkResponse(
                translations={s.index: f"ខែ្មរ#{s.index}" for s in request.chunk.segments},
                model_used=self.config.model,
            )

    cfg = ProviderConfig(
        provider_id="gemini",
        model="gemini-3.8-flash",
        api_key="test-key",
        default_chunk_chars=500,
        max_chunk_chars=800,
        concurrent_requests=3,
        context_sentences=2,
        max_retries=3,
        timeout_seconds=90.0,
        rate_limit_rpm=60,
        cache_enabled=True,
    )
    cache = TranslationCache(repo)
    limiter = SlidingWindowRateLimiter(requests_per_minute=120, sleep_fn=lambda _s: None)
    engine = TranslationEngine(
        config=cfg,
        provider=FakeProvider(cfg),
        cache=cache,
        rate_limiter=limiter,
        glossary=glossary,
        prompt_path=prompt_file,
        sleep_fn=lambda _s: None,
    )

    summary1 = engine.translate(segments, source_language="Chinese")
    assert summary1.result.translated_count == 6
    assert summary1.result.failed_count == 0
    assert summary1.cache_hits == 0
    assert summary1.total_chunks == 3
    # 3 chunks + 1 transient retry = 4 API calls
    assert summary1.api_calls == 4
    # Preserved segment IDs, order, source text, and timestamps
    assert [s.index for s in summary1.result.segments] == [1, 2, 3, 4, 5, 6]
    assert [s.start_seconds for s in summary1.result.segments] == [s.start_seconds for s in segments]
    assert summary1.result.segments[0].original_text == segments[0].original_text
    assert [s.khmer_text for s in summary1.result.segments] == [f"ខែ្មរ#{i}" for i in range(1, 7)]
    assert all(has_g for _, has_g, _ in call_log)
    assert any(has_c for _, _, has_c in call_log)
    assert cache.count() == 6

    # Second identical run hits SQLite cache for 100% of segments (0 API calls)
    summary2 = engine.translate(segments, source_language="Chinese")
    assert summary2.cache_hits == 6
    assert summary2.api_calls == 0
    assert [s.khmer_text for s in summary2.result.segments] == [f"ខែ្មរ#{i}" for i in range(1, 7)]

    # Changing a glossary entry invalidates matching cache cleanly
    updated_engine = TranslationEngine(
        config=cfg,
        provider=FakeProvider(cfg),
        cache=cache,
        rate_limiter=limiter,
        glossary=[GlossaryEntry(category="character", source_term="林风", target_term="លីន ហ្វុង")],
        prompt_path=prompt_file,
        sleep_fn=lambda _s: None,
    )
    summary3 = updated_engine.translate(segments, source_language="Chinese")
    assert summary3.cache_hits == 0
    assert summary3.api_calls == 3

    cleared = repo.clear_translation_cache()
    assert cleared == 12  # 6 from original glossary + 6 from updated glossary
    assert cache.count() == 0
