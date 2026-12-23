"""GT-free Multimodal RAG retrieval fusion and adaptive evidence selection."""

from __future__ import annotations

import unicodedata
from typing import Any

import numpy as np

from src.vietmedia.retrieval.hybrid import VietnameseBM25Index, rrf_fuse_rankings, tokenize_vi

from .selective import (
    SUFFICIENT_LABELS,
    VERIFICATION_LABELS,
    SelectiveAnswerPolicy,
    build_answer_verification_prompt,
    build_sufficiency_prompt,
    compute_ece_and_brier,
    compute_risk_coverage,
    fit_conformal_risk_threshold,
    parse_sufficiency_label,
    parse_verification_label,
)

__all__ = [
    "SUFFICIENT_LABELS",
    "VERIFICATION_LABELS",
    "SelectiveAnswerPolicy",
    "build_answer_verification_prompt",
    "build_ocr_bm25_index",
    "build_selective_signal",
    "build_sufficiency_prompt",
    "compute_ece_and_brier",
    "compute_ocr_token_overlap",
    "compute_risk_coverage",
    "fit_conformal_risk_threshold",
    "hybrid_retrieve_rrf",
    "is_multi_image_query_cue",
    "parse_sufficiency_label",
    "parse_verification_label",
    "select_evidence_adaptive",
]

_MULTI_IMAGE_CUES = (
    "so sánh",
    "các ảnh",
    "những ảnh",
    "cả hai",
    "hai ảnh",
    "ba ảnh",
    "mỗi",
    "tổng cộng",
    "chênh lệch",
    "hơn hay kém",
    "tăng hay giảm",
    "tất cả",
    "và ",
)


def _norm_vi(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", str(text or "")).lower().split())


def build_ocr_bm25_index(ocr_by_id: dict[str, str], k1: float = 1.5, b: float = 0.75) -> VietnameseBM25Index:
    """Build an inverted Okapi BM25 index over pre-extracted cached OCR text (zero query-time OCR)."""
    doc_ids = sorted(ocr_by_id.keys())
    return VietnameseBM25Index(doc_ids, [ocr_by_id[d] for d in doc_ids], k1=k1, b=b)


def hybrid_retrieve_rrf(
    query_vi: str,
    visual_ranked_ids: list[str],
    bm25_index: VietnameseBM25Index | None = None,
    *,
    rrf_k: int = 60,
    top_n: int = 10,
    bm25_top_k: int = 20,
    visual_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[tuple[str, float]]:
    """Fuse visual ranking and cached OCR-BM25 ranking via weighted Reciprocal Rank Fusion."""
    if bm25_index is None or bm25_weight <= 0.0:
        return [(d, round(visual_weight / (rrf_k + r), 6)) for r, d in enumerate(visual_ranked_ids[:top_n], start=1)]
    bm25_ids = [d for d, _ in bm25_index.search(query_vi, top_k=bm25_top_k)]
    if abs(visual_weight - 1.0) < 1e-9 and abs(bm25_weight - 1.0) < 1e-9:
        return rrf_fuse_rankings([visual_ranked_ids, bm25_ids], k=rrf_k, top_n=top_n)
    fused: dict[str, float] = {}
    for rank, doc_id in enumerate(visual_ranked_ids, start=1):
        fused[doc_id] = fused.get(doc_id, 0.0) + visual_weight / (rrf_k + rank)
    for rank, doc_id in enumerate(bm25_ids, start=1):
        fused[doc_id] = fused.get(doc_id, 0.0) + bm25_weight / (rrf_k + rank)
    return [(d, round(s, 6)) for d, s in sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:top_n]]


def compute_ocr_token_overlap(query_vi: str, ocr_text: str) -> float:
    """Fraction of unique Vietnamese query content tokens present in candidate OCR text."""
    q_toks = {t for t in tokenize_vi(query_vi) if len(t) >= 2}
    if not q_toks:
        return 0.0
    doc_toks = set(tokenize_vi(ocr_text))
    return round(sum(1 for t in q_toks if t in doc_toks) / len(q_toks), 4)


def build_selective_signal(
    *,
    question_vi: str,
    ocr_snippets: list[str],
    retrieval_signals: dict[str, Any],
    source_count: int,
    mean_logprob: float | None,
    sufficiency_label: str = "unknown",
    verification_label: str = "unknown",
) -> dict[str, Any]:
    """Single canonical selective-answering signal builder shared by production & evaluation."""
    ocr_ov = max((compute_ocr_token_overlap(question_vi, o) for o in ocr_snippets), default=0.0)
    agree = round(0.5 * float(sufficiency_label == "sufficient") + 0.5 * float(verification_label == "supported"), 4)
    return {
        "top1_visual": round(float(retrieval_signals.get("top1_visual", 0.0)), 4),
        "visual_margin": round(float(retrieval_signals.get("visual_margin", 0.0)), 4),
        "bm25_top1": round(float(retrieval_signals.get("bm25_top1", 0.0)), 4),
        "ocr_overlap": ocr_ov,
        "mean_logprob": mean_logprob,
        "evidence_agreement": agree,
        "source_coverage": round(min(1.0, max(0, source_count) / 2.0), 4),
        "sufficiency_label": sufficiency_label,
        "verification_label": verification_label,
    }


def is_multi_image_query_cue(query_vi: str) -> bool:
    """GT-free lexical heuristic detecting comparative / multi-source Vietnamese questions."""
    q = _norm_vi(query_vi)
    return any(c in q for c in _MULTI_IMAGE_CUES)


def select_evidence_adaptive(
    candidate_ids: list[str],
    candidate_scores: list[float],
    *,
    query_vi: str,
    embeddings_by_id: dict[str, np.ndarray] | None = None,
    ocr_by_id: dict[str, str] | None = None,
    min_images: int = 1,
    max_images: int = 4,
    score_ratio_threshold: float = 0.85,
    redundancy_cosine_threshold: float = 0.96,
    max_ocr_tokens: int = 600,
    total_pixel_budget: int = 1_200_000,
    per_image_min_pixels: int = 200_704,
) -> dict[str, Any]:
    """GT-free adaptive evidence selector respecting image count, pixel, token, and redundancy caps."""
    if not candidate_ids:
        return {
            "selected_ids": [],
            "selected_scores": [],
            "dropped_redundant": [],
            "ocr_tokens_used": 0,
            "effective_k_cap": 0,
        }
    pixel_cap = max(1, total_pixel_budget // max(per_image_min_pixels, 1))
    effective_max = min(max_images, pixel_cap, len(candidate_ids))
    target_min = max(1, min(min_images, effective_max))
    if is_multi_image_query_cue(query_vi):
        target_min = max(target_min, min(2, effective_max))

    top_score = float(candidate_scores[0]) if candidate_scores else 0.0
    selected_ids: list[str] = []
    selected_scores: list[float] = []
    dropped_redundant: list[str] = []
    ocr_tokens_used = 0
    for cid, sc in zip(candidate_ids, candidate_scores, strict=True):
        if len(selected_ids) >= effective_max:
            break
        fsc = float(sc)
        if len(selected_ids) >= target_min and top_score > 0.0 and fsc < top_score * score_ratio_threshold:
            break
        if embeddings_by_id is not None and cid in embeddings_by_id and selected_ids:
            v_cur = embeddings_by_id[cid]
            max_sim = max(
                float(np.dot(v_cur, embeddings_by_id[sid])) for sid in selected_ids if sid in embeddings_by_id
            )
            if max_sim >= redundancy_cosine_threshold and len(selected_ids) >= target_min:
                dropped_redundant.append(cid)
                continue
        if ocr_by_id is not None and cid in ocr_by_id:
            tok_n = len(tokenize_vi(ocr_by_id[cid]))
            if selected_ids and ocr_tokens_used + tok_n > max_ocr_tokens and len(selected_ids) >= target_min:
                break
            ocr_tokens_used += tok_n
        selected_ids.append(cid)
        selected_scores.append(round(fsc, 6))
    return {
        "selected_ids": selected_ids,
        "selected_scores": selected_scores,
        "dropped_redundant": dropped_redundant,
        "ocr_tokens_used": ocr_tokens_used,
        "effective_k_cap": effective_max,
    }
