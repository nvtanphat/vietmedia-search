"""Canonical production RAG orchestrator bridging FastAPI services and src/vietmedia/qa."""

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import AssetVersion, Segment
from apps.api.services.qa_pipeline.media_loaders import (
    crop_region_if_present,
    load_segment_multimodal_texts,
    sample_video_segment_frames,
)
from src.vietmedia.qa.adaptive_rag import assess_evidence_sufficiency, evaluate_claim_grounding
from src.vietmedia.qa.context_selector import (
    CandidateEvidence,
    select_budgeted_evidence,
    select_strict_multimodal_evidence,
)
from src.vietmedia.qa.query_planner import QueryPlan, plan_vietnamese_query
from src.vietmedia.retrieval.reranker_types import RerankerCandidate


def _as_bbox4(raw: Any) -> tuple[float, float, float, float] | None:
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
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
    h_s, h_e = hit.get("start_ms"), hit.get("end_ms")
    s_ms = int(h_s) if (h_s is not None and (seg.start_ms is None or int(h_s) >= seg.start_ms)) else seg.start_ms
    e_ms = int(h_e) if (h_e is not None and (seg.end_ms is None or int(h_e) <= seg.end_ms)) else seg.end_ms
    return {
        "asset_version_id": seg.asset_version_id,
        "parent_evidence_id": seg.parent_segment_id,
        "unit_key": seg.unit_key,
        "start_ms": s_ms,
        "end_ms": e_ms,
        "bbox": _as_bbox4(seg.bbox_json) or _as_bbox4(hit.get("bbox")),
    }


def _resolve_modality_and_text(
    db: Session, seg: Segment | None, hit: dict[str, Any]
) -> tuple[str, str, str, tuple[str, ...]]:
    ocr_txt, asr_txt, audio_labels = load_segment_multimodal_texts(db, seg)
    snippet = str(hit.get("snippet") or "")
    raw_kind = str(hit.get("kind") or "").lower()
    raw_mod = str(hit.get("matched_modality") or "")
    mod = raw_kind if raw_kind in ("video", "audio") else (raw_mod or raw_kind or "image")
    return mod, (ocr_txt or snippet), (asr_txt or ""), audio_labels


def _build_single_candidate(
    idx: int,
    hit: dict[str, Any],
    workspace_id: str,
    generation: str,
    db: Session,
    seg_rows: dict[str, Segment],
) -> CandidateEvidence | None:
    aid = str(hit.get("asset_id") or "")
    if not aid:
        return None
    sid = str(hit.get("segment_id") or "") or None
    seg = seg_rows.get(sid) if sid else None
    mod, ocr_txt, asr_txt, audio_labels = _resolve_modality_and_text(db, seg, hit)
    return CandidateEvidence(
        evidence_id=f"cand_{idx}",
        workspace_id=workspace_id,
        asset_id=aid,
        segment_id=sid,
        modality=mod,
        generation=generation,
        provenance=mod,
        base_score=float(hit.get("ranking_score") or hit.get("score") or 0.0),
        ocr_text=ocr_txt,
        asr_text=asr_txt,
        audio_events=audio_labels,
        **_seg_attrs(seg, hit),
    )


def hydrate_candidate_evidence(
    db: Session, workspace_id: str, generation: str, hits: list[dict[str, Any]]
) -> list[CandidateEvidence]:
    """Hydrate authorized search hits into typed CandidateEvidence sharing canonical artifact loading."""
    seg_ids = [str(h["segment_id"]) for h in hits if h.get("segment_id")]
    seg_rows = {s.id: s for s in db.scalars(select(Segment).where(Segment.id.in_(seg_ids)))} if seg_ids else {}
    built = [_build_single_candidate(i, h, workspace_id, generation, db, seg_rows) for i, h in enumerate(hits)]
    return [c for c in built if c is not None]


def _is_audio_candidate(ver: AssetVersion, modality: str) -> bool:
    return (ver.mime or "").startswith("audio/") or modality.startswith("audio")


def _is_video_candidate(ver: AssetVersion, modality: str) -> bool:
    return (ver.mime or "").startswith("video/") or modality.startswith("video")


def _load_visual_for_candidate(
    db: Session, store: Any, cand: CandidateEvidence, tmp_dir: Path, max_frames: int
) -> tuple[Any, tuple[Any, ...], tuple[int, ...]]:
    if store is None or cand.asset_version_id is None:
        return None, (), ()
    ver = db.get(AssetVersion, cand.asset_version_id)
    if ver is None or _is_audio_candidate(ver, cand.modality):
        return None, (), ()
    local_path = tmp_dir / f"{cand.evidence_id}{Path(ver.blob_key).suffix or '.jpg'}"
    store.download_to_file(ver.blob_key, local_path)
    if _is_video_candidate(ver, cand.modality):
        sampled = sample_video_segment_frames(local_path, cand.start_ms, cand.end_ms, num_frames=max_frames)
        return None, tuple(f for f, _ts in sampled), tuple(ts for _f, ts in sampled)
    from PIL import Image

    bbox_list = list(cand.bbox) if cand.bbox is not None else None
    return crop_region_if_present(Image.open(local_path).convert("RGB"), bbox_list), (), ()


def _to_reranker_candidate(
    db: Session, store: Any, cand: CandidateEvidence, rank: int, tmp_dir: Path | None, max_frames: int
) -> RerankerCandidate:
    img, frames, frame_ts = (
        _load_visual_for_candidate(db, store, cand, tmp_dir, max_frames) if tmp_dir is not None else (None, (), ())
    )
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
        image=img,
        video_frames=frames,
        frame_timestamps_ms=frame_ts,
    )


def _build_rag_meta(
    plan: QueryPlan,
    pool_size: int,
    selected_count: int,
    rk_meta: dict[str, Any],
    fb: str | None,
    suff: Any,
    dropped: int,
    rerank_top1: float | None = None,
) -> dict[str, Any]:
    return {
        "intent": plan.intent,
        "expected_min_sources": plan.expected_min_sources,
        "candidate_pool_size": pool_size,
        "selected_count": selected_count,
        "rerank_used": bool(rk_meta.get("rerank_used")),
        "rerank_top1": round(float(rerank_top1), 6) if rerank_top1 is not None else None,
        "rerank_fallback_reason": fb,
        "rerank_latency_ms": float(rk_meta.get("latency_ms") or 0.0),
        "sufficiency_status": suff.status,
        "sufficiency_reason": suff.reason,
        "dropped_low_score": dropped,
    }


def _rerank_policy_opts(runtime: Any) -> tuple[int, float, float]:
    rk_cfg = runtime.runtime_policy.reranker if runtime.runtime_policy is not None else None
    if rk_cfg is None:
        return 4, 0.75, 0.25
    return int(rk_cfg.max_frames), float(rk_cfg.weight), float(rk_cfg.base_weight)


def _index_first_by_asset(hits: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_asset: dict[str, dict[str, Any]] = {}
    for h in hits:
        aid = str(h.get("asset_id") or "")
        if aid and aid not in by_asset:
            by_asset[aid] = h
    return by_asset


def _pick_winning_hits(selected: list[CandidateEvidence], hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_seg = {(str(h["asset_id"]), str(h.get("segment_id") or "")): h for h in hits if h.get("asset_id")}
    by_asset = _index_first_by_asset(hits)
    out: list[dict[str, Any]] = []
    for c in selected:
        matched = by_seg.get((c.asset_id, c.segment_id or "")) or by_asset.get(c.asset_id)
        if matched is not None:
            out.append(matched)
    return out


def _select_from_ranked_rows(
    plan: QueryPlan,
    cands: list[CandidateEvidence],
    ranked_rows: list[tuple[RerankerCandidate, float, float | None]],
    rk_meta: dict[str, Any],
    *,
    hits: list[dict[str, Any]],
    max_images: int,
    use_rerank_pruning: bool,
    selection_mode: str = "budgeted",
) -> tuple[list[dict[str, Any]], Any, int, float | None]:
    by_ev = {c.evidence_id: c for c in cands}
    enriched = [replace(by_ev[rc.evidence_id], rerank_score=rsc, fused_score=fsc) for rc, fsc, rsc in ranked_rows]
    top_rk = next((float(e.rerank_score) for e in enriched if e.rerank_score is not None), None)
    if selection_mode == "strict_m3_s_prune" and bool(rk_meta.get("rerank_used")):
        sel = select_strict_multimodal_evidence(plan, enriched, max_images=max_images)
    else:
        sel = select_budgeted_evidence(
            plan,
            enriched,
            max_images=max_images,
            use_rerank_pruning=use_rerank_pruning and bool(rk_meta.get("rerank_used")),
        )
    suff = assess_evidence_sufficiency(plan, sel)
    return _pick_winning_hits(sel.selected, hits), suff, len(sel.dropped_low_score), top_rk


def rerank_and_select_hits(
    db: Session,
    runtime: Any,
    *,
    workspace_id: str,
    question_vi: str,
    hits: list[dict[str, Any]],
    max_images: int,
    store: Any = None,
    use_rerank_pruning: bool = True,
    selection_mode: str = "budgeted",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run query planning, fail-closed Qwen3-VL-Reranker-2B via runtime, and budgeted selection."""
    plan = plan_vietnamese_query(question_vi)
    cands = hydrate_candidate_evidence(db, workspace_id, runtime.active_generation, hits)
    max_frames, w_rk, w_base = _rerank_policy_opts(runtime)
    with tempfile.TemporaryDirectory(prefix="vms_rk_") as td:
        tmp_dir = Path(td) if store is not None else None
        rcands = [_to_reranker_candidate(db, store, c, i + 1, tmp_dir, max_frames) for i, c in enumerate(cands)]
        ranked_rows, fb_reason, rk_meta = runtime.rerank_candidates(
            query_vi=plan.original_query, candidates=rcands, rerank_weight=w_rk, base_weight=w_base
        )
    chosen_hits, suff, dropped, top_rk = _select_from_ranked_rows(
        plan,
        cands,
        ranked_rows,
        rk_meta,
        hits=hits,
        max_images=max_images,
        use_rerank_pruning=use_rerank_pruning,
        selection_mode=selection_mode,
    )
    meta = _build_rag_meta(plan, len(hits), len(chosen_hits), rk_meta, fb_reason, suff, dropped, top_rk)
    return chosen_hits, meta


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
