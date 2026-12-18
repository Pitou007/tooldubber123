"""Provider-independent Chinese-to-Khmer translation architecture."""

from services.translation.base import (
    PROVIDER_LABELS,
    PROVIDER_LIMITS,
    ProviderConfig,
    ProviderLimits,
    TranslationChunk,
    TranslationChunkRequest,
    TranslationChunkResponse,
    TranslationProvider,
    get_provider_limits,
)
from services.translation.cache import TranslationCache, build_cache_key
from services.translation.chunking import (
    chunk_segments_sentence_aware,
    estimate_tokens,
    is_sentence_boundary,
)
from services.translation.engine import EngineTranslationSummary, TranslationEngine
from services.translation.glossary import (
    GLOSSARY_CATEGORIES,
    GlossaryEntry,
    category_label,
    compute_glossary_hash,
    export_glossary_json,
    format_glossary_prompt_block,
    import_glossary_json,
    match_glossary_for_text,
    normalize_category,
)
from services.translation.providers import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OPENAI_BASE_URL,
    PROVIDER_REGISTRY,
    GeminiTranslationProvider,
    OllamaTranslationProvider,
    OpenAICompatibleTranslationProvider,
    create_translation_provider,
    register_translation_provider,
)
from services.translation.rate_limiter import SlidingWindowRateLimiter

__all__ = [
    "DEFAULT_OLLAMA_BASE_URL",
    "DEFAULT_OPENAI_BASE_URL",
    "EngineTranslationSummary",
    "GLOSSARY_CATEGORIES",
    "GeminiTranslationProvider",
    "GlossaryEntry",
    "OllamaTranslationProvider",
    "OpenAICompatibleTranslationProvider",
    "PROVIDER_LABELS",
    "PROVIDER_LIMITS",
    "PROVIDER_REGISTRY",
    "ProviderConfig",
    "ProviderLimits",
    "SlidingWindowRateLimiter",
    "TranslationCache",
    "TranslationChunk",
    "TranslationChunkRequest",
    "TranslationChunkResponse",
    "TranslationEngine",
    "TranslationProvider",
    "build_cache_key",
    "category_label",
    "chunk_segments_sentence_aware",
    "compute_glossary_hash",
    "create_translation_provider",
    "estimate_tokens",
    "export_glossary_json",
    "format_glossary_prompt_block",
    "get_provider_limits",
    "import_glossary_json",
    "is_sentence_boundary",
    "match_glossary_for_text",
    "normalize_category",
    "register_translation_provider",
]
