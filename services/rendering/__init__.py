"""Final MP4 rendering service: NVENC detection, libx264 fallback, & output validation."""

from services.rendering.encoder import (
    NVENCConfig,
    build_video_encoder_args,
    detect_nvenc_support,
    is_nvenc_runtime_error,
)
from services.rendering.renderer import (
    NARRATION_MODES,
    SUBTITLE_EXPORT_MODES,
    FinalRenderResult,
    RenderJobConfig,
    render_final_mp4,
)
from services.rendering.validator import RenderValidationReport, validate_rendered_mp4

__all__ = [
    "FinalRenderResult",
    "NARRATION_MODES",
    "NVENCConfig",
    "RenderJobConfig",
    "RenderValidationReport",
    "SUBTITLE_EXPORT_MODES",
    "build_video_encoder_args",
    "detect_nvenc_support",
    "is_nvenc_runtime_error",
    "render_final_mp4",
    "validate_rendered_mp4",
]
