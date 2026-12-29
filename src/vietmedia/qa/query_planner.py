"""Lightweight deterministic Vietnamese query planner for Multimodal RAG."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from src.vietmedia.retrieval.hybrid import tokenize_vi

_NUM_UNIT_RE = re.compile(
    r"\d+(?:[.,]\d+)?%?(?:\s*(?:tỷ|triệu|nghìn|ngàn|usd|vnd|đồng|nzd|eur|%|năm|tháng|ngày|km|m|kg|g|giờ|phút|giây|°c))?",
    re.IGNORECASE,
)
_DATE_RE = re.compile(r"\b(?:\d{1,2}/\d{1,2}(?:/\d{2,4})?|(?:19|20)\d{2})\b")
_QUOTED_RE = re.compile(r'["“”\']([^"“”\']{2,60})["“”\']')
_ENTITY_PHRASE_RE = re.compile(r"\b(?:[A-ZĐÀ-Ỹ][a-zà-ỹđ]*(?:\s+[A-ZĐÀ-Ỹ][a-zà-ỹđ]*)+)\b")
_SPLIT_FACET_RE = re.compile(r"\s+(?:và|so với|hay|cũng như|đồng thời)\s+|;", re.IGNORECASE)

_MULTI_CUES = ("so sánh", "chênh lệch", "cả hai", "hai ảnh", "các ảnh", "những ảnh", "lần lượt", "hơn hay kém")
_MULTI_ASSET_RE = re.compile(
    r"\b(?:hai|các|những|cả\s+hai|nhiều)\s+(?:ảnh|hình|video|clip|nguồn|tài\s+liệu|tài\s+nguyên)\b"
    r"|\bảnh\s+\w+\s+và\s+ảnh\s+\w+",
    re.IGNORECASE,
)
_NUMERIC_CUES = ("tổng số", "tổng cộng", "tổng chiều", "tổng lượng", "tổng", "hiệu số", "trung bình", "bao nhiêu %")
_TEMPORAL_CUES = ("khi nào", "lúc nào", "đoạn", "cảnh", "sau khi", "trước khi", "khoảnh khắc", "video", "clip")
_SPEECH_CUES = ("nói gì", "phát biểu", "phỏng vấn", "lời thoại", "transcript", "nghe thấy", "thuyết minh")
_ACOUSTIC_CUES = ("tiếng ", "âm thanh", "nhạc", "giai điệu", "còi", "sủa", "mưa", "sấm", "vỗ tay")
_OCR_CUES = ("bảng", "biểu đồ", "infographic", "giá", "số liệu", "chữ", "tỷ lệ", "phần trăm", "chỉ số")
_STOP_VI = frozenset(
    {
        "là",
        "gì",
        "của",
        "trong",
        "và",
        "các",
        "những",
        "có",
        "được",
        "cho",
        "về",
        "theo",
        "từ",
        "đến",
        "ở",
        "tại",
        "nào",
        "bao",
        "nhiêu",
        "một",
        "hai",
        "ba",
        "này",
        "đó",
        "hình",
        "ảnh",
        "với",
        "trên",
        "dưới",
        "khi",
        "lần",
        "lượt",
    }
)


@dataclass(frozen=True, slots=True)
class QueryPlan:
    """Structured Vietnamese retrieval plan anchored on the unmodified original query."""

    original_query: str
    intent: str
    modalities: tuple[str, ...]
    entities: tuple[str, ...]
    numeric_terms: tuple[str, ...]
    date_terms: tuple[str, ...]
    temporal_constraints: tuple[str, ...]
    facets: tuple[str, ...]
    expected_min_sources: int
    is_complex: bool
    expanded_queries: tuple[str, ...]
    require_multi_asset: bool = False
    require_cross_modal: bool = False


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", str(text or "")).split())


def _contains_any(q_low: str, cues: tuple[str, ...]) -> bool:
    return any(c in q_low for c in cues)


def _classify_intent(q_low: str, has_multi_date: bool, has_conjunction: bool) -> str:
    has_audio = _contains_any(q_low, _SPEECH_CUES) or _contains_any(q_low, _ACOUSTIC_CUES)
    if has_audio and _contains_any(q_low, _OCR_CUES):
        return "cross_modal_multihop"
    if has_multi_date:
        return "multi_image_comparison"
    rules = (
        (_ACOUSTIC_CUES, "acoustic_event"),
        (_SPEECH_CUES, "speech_question"),
        (_MULTI_CUES, "multi_image_comparison"),
        (_NUMERIC_CUES, "numeric_aggregation"),
        (_TEMPORAL_CUES, "temporal_event"),
        (_OCR_CUES, "ocr_specific"),
    )
    matched = next((label for cues, label in rules if _contains_any(q_low, cues)), None)
    return matched or ("ocr_specific" if has_conjunction else "single_source_factual")


def _modalities_for_intent(intent: str, has_digits: bool) -> tuple[str, ...]:
    table = {
        "acoustic_event": ("audio_clap", "asr_bm25"),
        "speech_question": ("asr_bm25", "visual_vi"),
        "temporal_event": ("visual_vi", "asr_bm25", "ocr_bm25"),
        "cross_modal_multihop": ("ocr_bm25", "asr_bm25", "visual_vi"),
        "multi_image_comparison": ("ocr_bm25", "visual_vi"),
        "numeric_aggregation": ("ocr_bm25", "visual_vi"),
        "ocr_specific": ("ocr_bm25", "visual_vi"),
    }
    if intent in table:
        return table[intent]
    return ("ocr_bm25", "visual_vi") if has_digits else ("ocr_bm25", "visual_vi")


def _extract_entities(orig: str) -> tuple[str, ...]:
    found: list[str] = []
    for m in _QUOTED_RE.findall(orig):
        val = m.strip()
        if val and val not in found:
            found.append(val)
    for m in _ENTITY_PHRASE_RE.findall(orig):
        val = m.strip()
        if val and val not in found and len(val) >= 4:
            found.append(val)
    return tuple(found[:8])


def _build_expanded_queries(orig: str, parts: list[str]) -> tuple[str, ...]:
    expanded = [orig]
    if len(parts) < 2:
        return tuple(expanded)
    orig_low = orig.lower()
    for p in parts[:3]:
        if p.lower() != orig_low and p not in expanded:
            expanded.append(p)
    return tuple(expanded)


def _extract_facets(orig: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    parts = [p.strip(" ,;?.") for p in _SPLIT_FACET_RE.split(orig) if len(p.strip(" ,;?.")) >= 6]
    facets: list[str] = []
    for part in parts[:4]:
        toks = [t for t in tokenize_vi(part) if len(t) >= 2 and t not in _STOP_VI]
        if toks:
            facets.append(" ".join(toks[:10]))
    return tuple(facets), _build_expanded_queries(orig, parts)


def plan_vietnamese_query(question_vi: str) -> QueryPlan:
    """Build a deterministic, GT-free Vietnamese retrieval plan anchored on original_query."""
    orig = _norm(question_vi)
    q_low = orig.lower()
    date_terms = tuple(dict.fromkeys(_DATE_RE.findall(orig)))
    num_terms = tuple(dict.fromkeys(m.strip() for m in _NUM_UNIT_RE.findall(orig) if m.strip()))
    facets, expanded = _extract_facets(orig)
    intent = _classify_intent(q_low, len(date_terms) >= 2, len(facets) >= 2)
    is_multi = intent in {"multi_image_comparison", "numeric_aggregation", "cross_modal_multihop"} or (
        len(date_terms) >= 2
    )
    temporal_cues = tuple(c for c in ("trước khi", "sau khi", "đầu", "cuối", "giữa", "lúc") if c in q_low)
    return QueryPlan(
        original_query=orig,
        intent=intent,
        modalities=_modalities_for_intent(intent, bool(num_terms)),
        entities=_extract_entities(orig),
        numeric_terms=num_terms[:10],
        date_terms=date_terms[:6],
        temporal_constraints=temporal_cues,
        facets=facets,
        expected_min_sources=2 if is_multi else 1,
        is_complex=is_multi or len(expanded) > 1 or intent in {"temporal_event", "cross_modal_multihop"},
        expanded_queries=expanded,
        require_multi_asset=bool(_MULTI_ASSET_RE.search(orig)),
        require_cross_modal=(intent == "cross_modal_multihop"),
    )


STRICT_MULTI_CUES: tuple[str, ...] = (
    "so sánh",
    "chênh lệch",
    "cả hai",
    "hai ảnh",
    "các ảnh",
    "những ảnh",
    "lần lượt",
    "hơn hay kém",
    "giữa ",
    "tổng số",
    "tổng mức",
)


def is_strict_multi_query(plan: QueryPlan) -> bool:
    """Strict multi-source detector matching the validated stage3c selector (ignores plan.is_complex)."""
    q_low = plan.original_query.lower()
    return plan.expected_min_sources >= 2 or any(c in q_low for c in STRICT_MULTI_CUES)
