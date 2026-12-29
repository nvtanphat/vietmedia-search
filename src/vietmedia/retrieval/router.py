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
_NEGATION_CUES = ("không có ", "không phải ", "chưa có ", "chẳng có ", "without ", "no ")


@dataclass(frozen=True)
class QueryRoutePlan:
    """Selective multimodal routing plan specifying active branches and rank-space weights."""

    intent: str
    branches: tuple[str, ...]
    branch_weights: dict[str, float]
    reason: str
    negated: bool = False
    uncertainty_note: str | None = None
    wants_temporal: bool = False


def _has_any(text: str, cues: tuple[str, ...]) -> bool:
    return any(cue in text for cue in cues)


def _route_image_query(q: str) -> QueryRoutePlan:
    if q:
        return QueryRoutePlan(
            "image_to_media", ("visual_vi", "ocr_bm25"), {"visual_vi": 1.3, "ocr_bm25": 0.7}, "image+text_query"
        )
    return QueryRoutePlan("image_to_media", ("visual_vi",), {"visual_vi": 1.0}, "image_only_query")


def _active_text_cues(q: str, target_kind: str | None) -> tuple[bool, bool, bool, bool, bool]:
    return (
        target_kind == "audio" or _has_any(q, _ACOUSTIC_CUES),
        _has_any(q, _SPEECH_CUES),
        target_kind == "video" or _has_any(q, _VIDEO_MOMENT_CUES),
        bool(_NUM_RE.search(q)) or _has_any(q, _TEXT_IMAGE_CUES),
        _has_any(q, _NEGATION_CUES),
    )


def _merge_weight(weights: dict[str, float], branch: str, val: float) -> None:
    weights[branch] = max(weights.get(branch, 0.0), val)


def _route_mixed_weights(
    has_ac: bool, has_sp: bool, has_vid: bool, has_txt: bool, target_kind: str | None
) -> dict[str, float]:
    w: dict[str, float] = {}
    if has_ac:
        _merge_weight(w, "audio_clap", 1.2)
        _merge_weight(w, "asr_bm25", 0.8)
    if has_sp:
        _merge_weight(w, "asr_bm25", 1.2)
        _merge_weight(w, "visual_vi", 0.8)
    if has_vid:
        _merge_weight(w, "visual_vi", 1.2)
        _merge_weight(w, "asr_bm25", 0.8)
        _merge_weight(w, "ocr_bm25", 0.6)
    if has_txt:
        _merge_weight(w, "ocr_bm25", 1.2)
        _merge_weight(w, "visual_vi", 1.0)
    if not w:
        w = {"visual_vi": 1.1, "ocr_bm25": 0.6}
    if target_kind == "audio":
        w.pop("visual_vi", None)
    return w


def _pick_route_intent(has_ac: bool, has_sp: bool, has_vid: bool, has_txt: bool) -> tuple[str, str]:
    if has_ac:
        return "acoustic_search", "audio_target_or_sound_cue"
    if has_sp:
        return "speech_search", "speech_content_cue"
    if has_vid:
        return "video_moment", "video_target_or_temporal_cue"
    if has_txt:
        return "text_heavy_image", "numeric_or_infographic_cue"
    return "general_visual", "default_visual_hybrid"


def _route_text_query(q: str, target_kind: str | None) -> QueryRoutePlan:
    has_ac, has_sp, has_vid, has_txt, is_neg = _active_text_cues(q, target_kind)
    intent, reason = _pick_route_intent(has_ac, has_sp, has_vid, has_txt)
    weights = _route_mixed_weights(has_ac, has_sp, has_vid, has_txt, target_kind)
    branches = tuple(sorted(weights, key=lambda b: (-weights[b], b)))
    note: str | None = None
    if is_neg and "audio_clap" in weights:
        note = "clap_similarity_does_not_verify_negation"
    elif "audio_clap" in weights:
        note = "clap_similarity_is_unverified_acoustic_match"
    return QueryRoutePlan(
        intent, branches, weights, reason, negated=is_neg, uncertainty_note=note, wants_temporal=has_vid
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
