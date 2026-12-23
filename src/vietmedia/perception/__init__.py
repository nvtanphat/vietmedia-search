"""Video perception, shot segmentation, OCR, and ASR adapters."""

from .media import (
    VideoSegment,
    compute_frame_deltas,
    detect_audio_stream,
    detect_shot_boundaries,
    probe_media_metadata,
    select_adaptive_keyframes,
)
from .ocr_asr import (
    VietnameseASRAdapter,
    VietnameseOCRAdapter,
    compute_ocr_cache_fingerprint,
    format_ocr_context,
)

__all__ = [
    "VideoSegment",
    "VietnameseASRAdapter",
    "VietnameseOCRAdapter",
    "compute_frame_deltas",
    "compute_ocr_cache_fingerprint",
    "detect_audio_stream",
    "detect_shot_boundaries",
    "format_ocr_context",
    "probe_media_metadata",
    "select_adaptive_keyframes",
]
