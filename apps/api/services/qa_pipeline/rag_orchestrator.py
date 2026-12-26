"""Canonical production RAG orchestrator bridging FastAPI services and src/vietmedia/qa."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import Artifact, Segment
from src.vietmedia.qa.adaptive_rag import assess_evidence_sufficiency, evaluate_claim_grounding
from src.vietmedia.qa.context_selector import CandidateEvidence, select_budgeted_evidence
from src.vietmedia.qa.query_planner import QueryPlan, plan_vietnamese_query
from src.vietmedia.retrieval.reranker_types import RerankerCandidate, rerank_modality_aware


def _fetch_segment_texts(db: Session, seg_ids: list[str]) -> dict[str, dict[str, list[str]]]:
    out: dict[str, dict[str, list[str]]] = {}
    if not seg_ids:
        return out
    rows = db.execute(
        select(Artifact.segment_id, Artifact.modality, Artifact.text_content).where(
            Artifact.segment_id.in_(seg_ids),
            Artifact.text_content.is_not(None),
        )
    ).all()
    for sid, mod, txt in rows:
        clean = (txt or "").strip()
        if not clean:
            continue
        bucket = out.setdefault(sid, {"ocr": [], "asr": [], "audio_event": [], "caption": []})
        target_key = "asr" if mod in ("asr", "transcript") else mod
        if target_key in bucket:
            bucket[target_key].append(clean)
    return out


def _as_bbox4(raw: Any) -> tuple[float, float, float, float] | None:
    if isinstance(raw, list) and len(raw) == 4:
        return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
    return None


def _seg_attrs(seg: Segment | None, hit: dict[str, Any]) -> dict[str, Any]:
    if seg is None:
        return {
            "asset_version_id": None,
            "parent_evidence_id": None,
            "unit_key": None,
            "start_ms": hit.get("start_ms"),
            "end_ms": hit.get("end_ms"),
            "bbox": _as_bbox4(hit.get("bbox")),
        }
    return {
        "asset_version_id": seg.asset_version_id,
        "parent_evidence_id": seg.parent_segment_id,
        "unit_key": seg.unit_key,
        "start_ms": seg.start_ms,
        "end_ms": seg.end_ms,
        "bbox": _as_bbox4(seg.bbox_json),
    }


def _text_fields(tx: dict[str, list[str]], hit: dict[str, Any]) -> dict[str, Any]:
    snippet = str(hit.get("snippet") or "")
    ocr_list = tx.get("ocr") or ([snippet] if snippet else [])
    return {
        "ocr_text": " ".join(ocr_list),
        "asr_text": " ".join(tx.get("asr") or ()),
        "audio_events": tuple(tx.get("audio_event") or ()),
        "caption": " ".join(tx.get("caption") or ()),
    }


def _base_cand_fields(idx: int, hit: dict[str, Any], workspace_id: str, generation: str) -> dict[str, Any]:
    mod = str(hit.get("matched_modality") or hit.get("kind") or "image")
    return {
        "evidence_id": f"cand_{idx}",
        "workspace_id": workspace_id,
        "modality": mod,
        "generation": generation,
        "provenance": mod,
        "base_score": float(hit.get("ranking_score") or hit.get("score") or 0.0),
    }


def _build_single_candidate(
    idx: int,
    hit: dict[str, Any],
    workspace_id: str,
    generation: str,
    seg_rows: dict[str, Segment],
    texts_by_seg: dict[str, dict[str, list[str]]],
) -> CandidateEvidence | None:
    aid = str(hit.get("asset_id") or "")
    if not aid:
        return None
    sid = str(hit.get("segment_id") or "") or None
    seg = seg_rows.get(sid) if sid else None
    tx = texts_by_seg.get(sid, {}) if sid else {}
    return CandidateEvidence(
        asset_id=aid,
        segment_id=sid,
        **_base_cand_fields(idx, hit, workspace_id, generation),
        **_text_fields(tx, hit),
        **_seg_attrs(seg, hit),
    )


def hydrate_candidate_evidence(
    db: Session,
    workspace_id: str,
    generation: str,
    hits: list[dict[str, Any]],
) -> list[CandidateEvidence]:
    """Hydrate authorized search hits into typed CandidateEvidence without silent substitution."""
    seg_ids = [str(h["segment_id"]) for h in hits if h.get("segment_id")]
    seg_rows = {s.id: s for s in db.scalars(select(Segment).where(Segment.id.in_(seg_ids)))} if seg_ids else {}
    texts_by_seg = _fetch_segment_texts(db, seg_ids)
    built = [
        _build_single_candidate(i, h, workspace_id, generation, seg_rows, texts_by_seg) for i, h in enumerate(hits)
    ]
    return [c for c in built if c is not None]


def _to_reranker_candidate(cand: CandidateEvidence, rank: int) -> RerankerCandidate:
    return RerankerCandidate(
        evidence_id=cand.evidence_id,
        asset_id=cand.asset_id,
        modality=cand.modality,
        ocr_text=cand.ocr_text,
        asr_text=cand.asr_text,
        audio_events=cand.audio_events,
        caption=cand.caption,
        timestamp_ms=cand.start_ms,
        end_timestamp_ms=cand.end_ms,
        bbox=cand.bbox,
        base_score=cand.base_score,
        base_rank=rank,
    )


def _resolve_reranker_adapter(runtime: Any, rk_cfg: Any) -> Any:
    if rk_cfg is None or not rk_cfg.enabled or not hasattr(runtime, "reranker"):
        return None
    try:
        return runtime.reranker()
    except Exception:
        return None


def _build_rag_meta(
    plan: QueryPlan,
    pool_size: int,
    selected_count: int,
    rk_meta: dict[str, Any],
    fb_reason: str | None,
    suff: Any,
    dropped_low: int,
) -> dict[str, Any]:
    return {
        "intent": plan.intent,
        "expected_min_sources": plan.expected_min_sources,
        "candidate_pool_size": pool_size,
        "selected_count": selected_count,
        "rerank_used": bool(rk_meta.get("rerank_used")),
        "rerank_fallback_reason": fb_reason,
        "rerank_latency_ms": float(rk_meta.get("latency_ms") or 0.0),
        "sufficiency_status": suff.status,
        "sufficiency_reason": suff.reason,
        "dropped_low_score": dropped_low,
    }


def _resolve_rerank_weights(runtime: Any) -> tuple[Any, float, float]:
    rk_cfg = runtime.runtime_policy.reranker if runtime.runtime_policy is not None else None
    if rk_cfg is None:
        return None, 0.75, 0.25
    return _resolve_reranker_adapter(runtime, rk_cfg), rk_cfg.weight, rk_cfg.base_weight


def rerank_and_select_hits(
    db: Session,
    runtime: Any,
    *,
    workspace_id: str,
    question_vi: str,
    hits: list[dict[str, Any]],
    max_images: int,
    use_rerank_pruning: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run query planning, optional Qwen3-VL-Reranker-2B scoring, and budgeted coverage selection."""
    plan = plan_vietnamese_query(question_vi)
    cands = hydrate_candidate_evidence(db, workspace_id, runtime.active_generation, hits)
    adapter, w_rk, w_base = _resolve_rerank_weights(runtime)
    rcands = [_to_reranker_candidate(c, i + 1) for i, c in enumerate(cands)]
    ranked_rows, fb_reason, rk_meta = rerank_modality_aware(
        plan.original_query, rcands, adapter, rerank_weight=w_rk, base_weight=w_base
    )
    by_ev = {c.evidence_id: c for c in cands}
    enriched = [replace(by_ev[rc.evidence_id], rerank_score=rsc, fused_score=fsc) for rc, fsc, rsc in ranked_rows]
    sel = select_budgeted_evidence(
        plan,
        enriched,
        max_images=max_images,
        use_rerank_pruning=use_rerank_pruning and bool(rk_meta.get("rerank_used")),
    )
    suff = assess_evidence_sufficiency(plan, sel)
    by_asset = {str(h["asset_id"]): h for h in hits if h.get("asset_id")}
    chosen_hits = [by_asset[c.asset_id] for c in sel.selected if c.asset_id in by_asset]
    return chosen_hits, _build_rag_meta(
        plan, len(hits), len(chosen_hits), rk_meta, fb_reason, suff, len(sel.dropped_low_score)
    )


def audit_response_grounding(answer_vi: str, cited_ids: list[str], evidence_items: list[Any]) -> dict[str, Any]:
    """Convert runtime EvidenceItems into CandidateEvidence and emit separated grounding metrics."""
    cands = [
        CandidateEvidence(
            evidence_id=e.evidence_id,
            asset_id=e.source_image_id,
            modality=e.media_type,
            ocr_text=e.ocr_text or "",
            asr_text=e.asr_text or "",
            audio_events=tuple(e.audio_events or ()),
            start_ms=e.timestamp_ms,
            end_ms=e.end_timestamp_ms,
        )
        for e in evidence_items
    ]
    rep = evaluate_claim_grounding(answer_vi, cited_ids, cands)
    return {
        "citation_id_valid": rep.citation_id_valid,
        "citation_relevance": rep.citation_relevance,
        "citation_completeness": rep.citation_completeness,
        "lexical_claim_support": rep.lexical_claim_support,
        "semantic_claim_support_status": rep.semantic_claim_support_status,
        "temporal_grounding_valid": rep.temporal_grounding_valid,
    }
