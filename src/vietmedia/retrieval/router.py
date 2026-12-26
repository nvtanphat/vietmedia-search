"""Selective multimodal query router activating only relevant retrieval branches."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?%?")
_ACOUSTIC_CUES = (
    "tiếng ",
    "âm thanh",
    "nhạc",
    "giai điệu",
    "còi",
    "sủa",
    "mưa",
    "sấm",
    "vỗ tay",
    "cười",
    "khóc",
    "bước chân",
)
_SPEECH_CUES = ("nói", "phát biểu", "phỏng vấn", "lời thoại", "transcript", "giải thích", "thuyết minh", "nghe thấy")
_TEXT_IMAGE_CUES = ("bảng", "biểu đồ", "infographic", "giá", "số liệu", "phần trăm", "doanh thu", "tỷ lệ", "chữ")
_VIDEO_MOMENT_CUES = ("đoạn", "cảnh", "lúc", "đang", "sau khi", "trước khi", "khoảnh khắc", "video", "clip")


@dataclass(frozen=True)
class QueryRoutePlan:
    """Selective multimodal routing plan specifying active branches and rank-space weights."""

    intent: str
    branches: tuple[str, ...]
    branch_weights: dict[str, float]
    reason: str


def _has_any(text: str, cues: tuple[str, ...]) -> bool:
    return any(cue in text for cue in cues)


def _route_image_query(q: str) -> QueryRoutePlan:
    if q:
        return QueryRoutePlan(
            "image_to_media", ("visual_vi", "ocr_bm25"), {"visual_vi": 1.3, "ocr_bm25": 0.7}, "image+text_query"
        )
    return QueryRoutePlan("image_to_media", ("visual_vi",), {"visual_vi": 1.0}, "image_only_query")


def _route_text_query(q: str, target_kind: str | None) -> QueryRoutePlan:
    if target_kind == "audio" or _has_any(q, _ACOUSTIC_CUES):
        return QueryRoutePlan(
            "acoustic_search",
            ("audio_clap", "asr_bm25"),
            {"audio_clap": 1.2, "asr_bm25": 0.8},
            "audio_target_or_sound_cue",
        )
    if _has_any(q, _SPEECH_CUES):
        return QueryRoutePlan(
            "speech_search", ("asr_bm25", "visual_vi"), {"asr_bm25": 1.2, "visual_vi": 0.8}, "speech_content_cue"
        )
    if target_kind == "video" or _has_any(q, _VIDEO_MOMENT_CUES):
        return QueryRoutePlan(
            "video_moment",
            ("visual_vi", "asr_bm25", "ocr_bm25"),
            {"visual_vi": 1.2, "asr_bm25": 0.8, "ocr_bm25": 0.6},
            "video_target_or_temporal_cue",
        )
    if _NUM_RE.search(q) or _has_any(q, _TEXT_IMAGE_CUES):
        return QueryRoutePlan(
            "text_heavy_image",
            ("ocr_bm25", "visual_vi"),
            {"ocr_bm25": 1.2, "visual_vi": 1.0},
            "numeric_or_infographic_cue",
        )
    return QueryRoutePlan(
        "general_visual", ("visual_vi", "ocr_bm25"), {"visual_vi": 1.1, "ocr_bm25": 0.6}, "default_visual_hybrid"
    )


def route_multimodal_query(
    query_vi: str,
    *,
    has_query_image: bool = False,
    target_kind: str | None = None,
) -> QueryRoutePlan:
    """Route a Vietnamese multimodal query to the minimal sufficient set of retrieval branches."""
    q = unicodedata.normalize("NFC", str(query_vi or "")).lower().strip()
    return _route_image_query(q) if has_query_image else _route_text_query(q, target_kind)
