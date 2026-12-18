"""Structured exceptions for Hakz Tool."""

from __future__ import annotations


class HakzToolError(RuntimeError):
    """Base exception for domain and infrastructure errors in Hakz Tool."""


class ConfigurationError(HakzToolError):
    """Raised when required application or job configuration is missing or invalid."""


class DependencyError(HakzToolError):
    """Raised when an external dependency (FFmpeg/FFprobe/CUDA) is unavailable."""


class MediaProcessingError(HakzToolError):
    """Raised when audio extraction, transcription, TTS, or FFmpeg rendering fails."""


class AuthorizationError(HakzToolError):
    """Raised when content download/extraction lacks permission or hits DRM/paywalls."""
