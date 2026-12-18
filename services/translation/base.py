"""Provider-independent translation interfaces and provider limit configuration."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from core.models import Segment
from services.translation.glossary import GlossaryEntry


@dataclass(frozen=True, slots=True)
class ProviderLimits:
    """Hard per-request character, token, concurrency, and rate limits for a provider."""

    max_chars_per_request: int
    max_tokens_per_request: int
    recommended_chunk_chars: int
    max_concurrent_requests: int
    default_rpm: int


PROVIDER_LIMITS: dict[str, ProviderLimits] = {
    "gemini": ProviderLimits(
        max_chars_per_request=800,
        max_tokens_per_request=4096,
        recommended_chunk_chars=500,
        max_concurrent_requests=3,
        default_rpm=60,
    ),
    "openai_compatible": ProviderLimits(
        max_chars_per_request=800,
        max_tokens_per_request=4096,
        recommended_chunk_chars=500,
        max_concurrent_requests=3,
        default_rpm=60,
    ),
    "ollama": ProviderLimits(
        max_chars_per_request=600,
        max_tokens_per_request=2048,
        recommended_chunk_chars=400,
        max_concurrent_requests=1,
        default_rpm=120,
    ),
}

PROVIDER_LABELS: dict[str, str] = {
    "gemini": "Gemini API",
    "openai_compatible": "OpenAI-Compatible API",
    "ollama": "Ollama (Local LLM)",
}


def get_provider_limits(provider_id: str) -> ProviderLimits:
    """Return conservative limits for `provider_id`, never assuming identical limits."""
    key = (provider_id or "").strip().lower()
    if key in PROVIDER_LIMITS:
        return PROVIDER_LIMITS[key]
    return ProviderLimits(
        max_chars_per_request=600,
        max_tokens_per_request=2048,
        recommended_chunk_chars=400,
        max_concurrent_requests=2,
        default_rpm=30,
    )


@dataclass(slots=True)
class ProviderConfig:
    """User-configurable translation provider settings clamped to provider limits."""

    provider_id: str = "gemini"
    model: str = "gemini-3.8-flash"
    api_key: str = ""
    base_url: str = ""
    default_chunk_chars: int = 500
    max_chunk_chars: int = 800
    max_tokens_per_request: int | None = None
    concurrent_requests: int = 3
    context_sentences: int = 2
    max_retries: int = 3
    retry_base_delay_seconds: float = 1.5
    timeout_seconds: float = 90.0
    rate_limit_rpm: int = 60
    cache_enabled: bool = True
    temperature: float = 0.3

    def __post_init__(self) -> None:
        self.provider_id = (self.provider_id or "gemini").strip().lower()
        self.model = self.model.strip()
        self.api_key = self.api_key.strip()
        self.base_url = self.base_url.strip().rstrip("/")
        self.default_chunk_chars = max(50, int(self.default_chunk_chars))
        self.max_chunk_chars = max(self.default_chunk_chars, int(self.max_chunk_chars))
        self.concurrent_requests = max(1, int(self.concurrent_requests))
        self.context_sentences = max(0, min(2, int(self.context_sentences)))
        self.max_retries = max(0, int(self.max_retries))
        self.retry_base_delay_seconds = max(0.1, float(self.retry_base_delay_seconds))
        self.timeout_seconds = max(5.0, float(self.timeout_seconds))
        self.rate_limit_rpm = max(1, int(self.rate_limit_rpm))

    def effective_limits(self, provider_limits: ProviderLimits | None = None) -> ProviderLimits:
        """Clamp user chunk/token/concurrency limits to the active provider's safe bounds."""
        pl = provider_limits or get_provider_limits(self.provider_id)
        max_chars = min(self.max_chunk_chars, pl.max_chars_per_request)
        target_chars = min(self.default_chunk_chars, max_chars)
        max_tokens = (
            min(int(self.max_tokens_per_request), pl.max_tokens_per_request)
            if self.max_tokens_per_request is not None
            else pl.max_tokens_per_request
        )
        max_conc = min(self.concurrent_requests, pl.max_concurrent_requests)
        return ProviderLimits(
            max_chars_per_request=max(50, max_chars),
            max_tokens_per_request=max(256, max_tokens),
            recommended_chunk_chars=max(50, target_chars),
            max_concurrent_requests=max(1, max_conc),
            default_rpm=min(self.rate_limit_rpm, pl.default_rpm),
        )


@dataclass(slots=True)
class TranslationChunk:
    """Sentence-aware group of segments with preceding context lines."""

    chunk_index: int
    segments: list[Segment]
    context_before: list[str] = field(default_factory=list)
    char_count: int = 0
    estimated_tokens: int = 0


@dataclass(slots=True)
class TranslationChunkRequest:
    """Provider-agnostic request for translating one chunk."""

    chunk: TranslationChunk
    source_language: str
    target_language: str
    system_prompt: str
    glossary_entries: list[GlossaryEntry] = field(default_factory=list)
    model_override: str = ""


@dataclass(slots=True)
class TranslationChunkResponse:
    """Normalized 1-to-1 `{segment_id: khmer_text}` mapping returned by a provider."""

    translations: dict[int, str]
    model_used: str = ""
    raw_text: str = ""


class TranslationProvider(ABC):
    """Abstract interface implemented by every translation backend."""

    def __init__(self, config: ProviderConfig) -> None:
        self._config = config

    @property
    def provider_id(self) -> str:
        return self._config.provider_id

    @property
    def config(self) -> ProviderConfig:
        return self._config

    @property
    def limits(self) -> ProviderLimits:
        """Override in subclasses to declare custom provider character/token ceilings."""
        return self._config.effective_limits(get_provider_limits(self.provider_id))

    @abstractmethod
    def translate_chunk(self, request: TranslationChunkRequest) -> TranslationChunkResponse:
        """Translate every segment in `request.chunk` 1-to-1 into target language."""

    def close(self) -> None:
        """Release any underlying HTTP connections or resources."""
        return None
