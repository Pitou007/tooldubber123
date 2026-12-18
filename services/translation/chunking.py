"""Sentence-aware segment chunking with character/token budgets and context extraction."""

from __future__ import annotations

import re

from core.models import Segment
from services.translation.base import TranslationChunk

_SENTENCE_END_RE = re.compile(r"[。！？；.!?\n…]+$")
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")


def estimate_tokens(text: str) -> int:
    """Conservatively estimate LLM tokens for mixed Chinese/English subtitle text."""
    if not text:
        return 0
    cjk_chars = len(_CJK_RE.findall(text))
    other_chars = max(0, len(text) - cjk_chars)
    # CJK tokens typically consume ~1.3-1.6 tokens/char across BPE vocabularies; add JSON overhead.
    return max(1, int(cjk_chars * 1.5 + other_chars * 0.4 + 12))


def is_sentence_boundary(text: str) -> bool:
    """Return True if a transcript segment ends on sentence-terminal punctuation."""
    stripped = (text or "").strip()
    if not stripped:
        return True
    return bool(_SENTENCE_END_RE.search(stripped))


def chunk_segments_sentence_aware(
    segments: list[Segment],
    *,
    target_chars: int = 500,
    max_chars: int = 800,
    max_tokens: int = 4096,
    context_sentences: int = 2,
) -> list[TranslationChunk]:
    """Group ordered segments into sentence-aware chunks respecting char & token ceilings.

    - Never merges, drops, or alters segment IDs or timestamps.
    - Prefers closing chunks on sentence-ending punctuation once `target_chars` is reached.
    - Strictly enforces `max_chars` and `max_tokens` (except when a single atomic segment
      alone exceeds `max_chars`, in which case it runs isolated in its own chunk so its ID stays 1:1).
    - Attaches the previous 1-2 non-empty sentences immediately preceding each chunk as context.
    """
    if not segments:
        return []

    target = max(50, int(target_chars))
    hard_max = max(target, int(max_chars))
    token_budget = max(256, int(max_tokens))
    ctx_n = max(0, min(2, int(context_sentences)))

    chunks: list[TranslationChunk] = []
    current_batch: list[Segment] = []
    current_chars = 0
    current_tokens = 120  # System/prompt fixed overhead budget
    prior_sentences: list[str] = []

    def _flush() -> None:
        nonlocal current_batch, current_chars, current_tokens
        if not current_batch:
            return
        ctx_snapshot = prior_sentences[-ctx_n:] if ctx_n > 0 else []
        chunks.append(
            TranslationChunk(
                chunk_index=len(chunks) + 1,
                segments=list(current_batch),
                context_before=list(ctx_snapshot),
                char_count=current_chars,
                estimated_tokens=current_tokens,
            )
        )
        for seg in current_batch:
            txt = seg.original_text.strip()
            if txt:
                prior_sentences.append(txt)
        current_batch = []
        current_chars = 0
        current_tokens = 120

    for seg in segments:
        seg_text = seg.original_text.strip()
        seg_chars = len(seg_text)
        seg_tokens = estimate_tokens(seg_text) + 16  # JSON {"id": ..., "duration_sec": ...}

        would_exceed_chars = current_batch and (current_chars + seg_chars > hard_max)
        would_exceed_tokens = current_batch and (current_tokens + seg_tokens > token_budget)

        if would_exceed_chars or would_exceed_tokens:
            _flush()

        current_batch.append(seg)
        current_chars += seg_chars
        current_tokens += seg_tokens

        # Once we reach target_chars, flush on a natural sentence boundary;
        # otherwise keep accumulating until hard_max / token_budget.
        if current_chars >= target and is_sentence_boundary(seg_text):
            _flush()

    _flush()
    return chunks
