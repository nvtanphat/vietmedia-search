"""V3 grounded multimodal QA helpers: dynamic pixel weights, selective citations, audio-visual context."""

from __future__ import annotations

import unicodedata

from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.retrieval.hybrid import tokenize_vi


def _norm_tokens(text: str) -> set[str]:
    nfc = unicodedata.normalize("NFC", str(text or "")).lower()
    return {t for t in tokenize_vi(nfc) if len(t) >= 2}


def _evidence_text_blob(item: EvidenceItem) -> str:
    parts = [item.ocr_text or "", item.asr_text or "", " ".join(item.audio_events)]
    return " ".join(p for p in parts if p.strip())


def _token_overlap_ratio(query_toks: set[str], target_toks: set[str]) -> float:
    if not query_toks or not target_toks:
        return 0.0
    hits = sum(1 for tok in query_toks if tok in target_toks)
    return hits / len(query_toks)


def _item_allocation_weight(idx: int, item: EvidenceItem, q_toks: set[str], base: float) -> float:
    overlap = _token_overlap_ratio(q_toks, _norm_tokens(_evidence_text_blob(item)))
    region_boost = 0.2 if item.media_type in ("image_region", "video_shot", "video_keyframe") else 0.0
    return round(max(0.15, 0.5 * base + 0.5 * overlap + region_boost), 4)


def compute_question_aware_allocation_weights(
    question_vi: str,
    evidence: list[EvidenceItem],
    retrieval_scores: list[float] | None = None,
) -> list[float]:
    """Compute positive allocation weights for Qwen3-VL dynamic pixel budgeting."""
    if not evidence:
        return []
    q_toks = _norm_tokens(question_vi)
    use_scores = bool(retrieval_scores and len(retrieval_scores) == len(evidence))
    max_sc = max([max(0.0, float(s)) for s in (retrieval_scores or [])] + [1e-6])
    weights: list[float] = []
    for idx, item in enumerate(evidence):
        raw_sc = max(0.0, float(retrieval_scores[idx])) / max_sc if use_scores and retrieval_scores else 0.0
        base = raw_sc if use_scores else (1.0 / (idx + 1) ** 0.5)
        weights.append(_item_allocation_weight(idx, item, q_toks, base))
    return weights


def _score_citation_item(
    idx: int, item: EvidenceItem, ans_toks: set[str], q_toks: set[str]
) -> tuple[float, int, str] | None:
    e_toks = _norm_tokens(_evidence_text_blob(item))
    if not e_toks:
        return None
    total = 0.7 * _token_overlap_ratio(ans_toks, e_toks) + 0.3 * _token_overlap_ratio(q_toks, e_toks)
    return (total, -idx, item.evidence_id) if total > 0.0 else None


def select_grounded_citations(
    answer_vi: str,
    question_vi: str,
    supplied_evidence: list[EvidenceItem],
    *,
    max_citations: int = 3,
) -> list[str]:
    """Select genuinely supported evidence IDs instead of dumping all supplied images as citations."""
    if not supplied_evidence or max_citations <= 0:
        return []
    ans_toks = _norm_tokens(answer_vi)
    q_toks = _norm_tokens(question_vi)
    scored = [
        res
        for idx, item in enumerate(supplied_evidence)
        if (res := _score_citation_item(idx, item, ans_toks, q_toks)) is not None
    ]
    if not scored:
        # Purely visual case without matching text spans: cite ONLY primary retrieved item, never all 4.
        return [supplied_evidence[0].evidence_id]
    scored.sort(reverse=True)
    return [eid for _sc, _nidx, eid in scored[:max_citations]]


def format_evidence_line(item: EvidenceItem) -> str:
    """Format one EvidenceItem into a compact Vietnamese multimodal prompt line."""
    parts = [f"- {item.evidence_id} (source_image_id={item.source_image_id}, type={item.media_type})"]
    if item.timestamp_ms is not None:
        end_part = f"..{item.end_timestamp_ms}ms" if item.end_timestamp_ms is not None else "ms"
        parts.append(f"t={item.timestamp_ms}{end_part}")
    if item.bbox is not None:
        coords = ",".join(f"{v:.2f}" for v in item.bbox)
        parts.append(f"bbox=[{coords}]")
    if item.ocr_text:
        parts.append(f"OCR: {item.ocr_text[:400]}")
    if item.asr_text:
        parts.append(f"ASR: {item.asr_text[:400]}")
    if item.audio_events:
        parts.append(f"Audio: {', '.join(item.audio_events[:6])}")
    return " | ".join(parts)


def build_multimodal_qa_context(evidence: list[EvidenceItem]) -> str:
    """Build structured multimodal context block combining visual refs, timestamps, OCR, ASR, and audio events."""
    if not evidence:
        return "(không có bằng chứng)"
    return "\n".join(format_evidence_line(item) for item in evidence)
