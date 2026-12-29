"""Canonical production RAG orchestrator bridging FastAPI services and src/vietmedia/qa."""

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from apps.api.db import Segment
from apps.api.services.qa_pipeline.candidate_media import load_visual_for_candidate
from apps.api.services.qa_pipeline.media_loaders import (
    load_segment_multimodal_texts,
    resolve_hit_or_seg_bounds,
)
from apps.api.services.qa_pipeline.payloads import build_rag_meta
from apps.api.services.search_pipeline.provenance import expand_contributing_hits, resolve_segments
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
    s_ms, e_ms, bbox = resolve_hit_or_seg_bounds(seg, hit)
    return {
        "asset_version_id": seg.asset_version_id,
        "parent_evidence_id": seg.parent_segment_id,
        "unit_key": seg.unit_key,
        "start_ms": s_ms,
        "end_ms": e_ms,
        "bbox": _as_bbox4(bbox),
    }


def _pick_snippet_text(
    ocr_txt: str | None, asr_txt: str | None, raw_mod: str, snippet: str, snippet_source: str | None = None
) -> tuple[str, str]:
    src = (snippet_source or "").strip().lower()
    if not src:
        low = raw_mod.strip().lower()
        src = low if low in ("ocr", "asr", "transcript") else ""
    ocr_fb = snippet if src == "ocr" else ""
    asr_fb = snippet if src in ("asr", "transcript") else ""
    return ocr_txt or ocr_fb, asr_txt or asr_fb


def _resolve_modality_and_text(
    db: Session, seg: Segment | None, hit: dict[str, Any]
) -> tuple[str, str, str, tuple[str, ...]]:
    s_ms, e_ms = resolve_hit_or_seg_bounds(seg, hit)[:2] if seg else (hit.get("start_ms"), hit.get("end_ms"))
    ocr_txt, asr_txt, audio_labels = load_segment_multimodal_texts(db, seg, start_ms=s_ms, end_ms=e_ms)
    raw_kind, raw_mod = str(hit.get("kind") or "").lower(), str(hit.get("matched_modality") or "")
    mod = raw_kind if raw_kind in ("video", "audio") else (raw_mod or raw_kind or "image")
    f_ocr, f_asr = _pick_snippet_text(
        ocr_txt, asr_txt, raw_mod, str(hit.get("snippet") or ""), hit.get("snippet_source")
    )
    return mod, f_ocr, f_asr, audio_labels


def _candidate_provenance(hit: dict[str, Any]) -> dict[str, Any]:
    br_rank = hit.get("branch_rank") or hit.get("rank")
    return {
        "source_hash": str(hit.get("source_hash") or ""),
        "producer_version": str(hit.get("producer_version") or ""),
        "branch_rank": int(br_rank) if br_rank is not None else None,
        "score_type": str(hit.get("score_type") or "raw"),
        "contributing_segments": tuple(dict(c) for c in (hit.get("contributing_segments") or ())),
        "base_score": float(hit.get("ranking_score") or hit.get("score") or 0.0),
    }


def _has_visual_media(seg: Segment | None, hit: dict[str, Any]) -> bool:
    seg_kind = seg.kind.lower() if seg is not None else ""
    raw_kind = str(hit.get("kind") or "").lower()
    if raw_kind == "audio" or seg_kind == "audio_chunk":
        return False
    return seg_kind in {"image", "keyframe", "shot", "region", "clip"} or raw_kind == "image"


def _build_single_candidate(
    idx: int,
    hit: dict[str, Any],
    workspace_id: str,
    generation: str,
    db: Session,
    seg_rows: dict[tuple[str, str], Segment],
) -> CandidateEvidence | None:
    aid = str(hit.get("asset_id") or "")
    if not aid:
        return None
    sid = str(hit.get("segment_id") or "") or None
    seg = seg_rows.get((aid, sid)) if sid else None
    if sid and seg is None:
        if hit.get("_is_contributing"):
            return None
        raise ValueError("stale_evidence")
    mod, ocr_txt, asr_txt, audio_labels = _resolve_modality_and_text(db, seg, hit)
    return CandidateEvidence(
        evidence_id=f"cand_{idx}",
        workspace_id=workspace_id,
        asset_id=aid,
        segment_id=sid,
        modality=mod,
        generation=generation,
        provenance=mod,
        ocr_text=ocr_txt,
        asr_text=asr_txt,
        audio_events=audio_labels,
        has_visual_media=_has_visual_media(seg, hit),
        **_candidate_provenance(hit),
        **_seg_attrs(seg, hit),
    )


def hydrate_expanded_candidates(
    db: Session, workspace_id: str, generation: str, hits: list[dict[str, Any]]
) -> tuple[list[CandidateEvidence], list[dict[str, Any]]]:
    """Expand contributing_segments and hydrate each authorized segment as an independent CandidateEvidence."""
    expanded = expand_contributing_hits(hits)
    seg_rows = {key: s for key, (_, s) in resolve_segments(db, workspace_id, generation, expanded).items()}
    cands: list[CandidateEvidence] = []
    aligned_hits: list[dict[str, Any]] = []
    for i, h in enumerate(expanded):
        if (cand := _build_single_candidate(i, h, workspace_id, generation, db, seg_rows)) is not None:
            cands.append(cand)
            aligned_hits.append(h)
    return cands, aligned_hits


def hydrate_candidate_evidence(
    db: Session, workspace_id: str, generation: str, hits: list[dict[str, Any]]
) -> list[CandidateEvidence]:
    """Hydrate authorized search hits (including distinct contributing segments) into CandidateEvidence."""
    return hydrate_expanded_candidates(db, workspace_id, generation, hits)[0]


def _to_reranker_candidate(
    db: Session,
    store: Any,
    cand: CandidateEvidence,
    rank: int,
    tmp_dir: Path | None,
    max_frames: int,
    dl_cache: dict[str, Path] | None = None,
) -> RerankerCandidate:
    img, frames, frame_ts = (
        load_visual_for_candidate(db, store, cand, tmp_dir, max_frames, dl_cache)
        if tmp_dir is not None
        else (None, (), ())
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
        base_rank=int(cand.branch_rank or rank),
        score_type=cand.score_type,
        image=img,
        video_frames=frames,
        frame_timestamps_ms=frame_ts,
    )


def _rerank_policy_opts(runtime: Any) -> tuple[int, float, float]:
    rk_cfg = runtime.runtime_policy.reranker if runtime.runtime_policy is not None else None
    if rk_cfg is None:
        return 4, 0.75, 0.25
    return int(rk_cfg.max_frames), float(rk_cfg.weight), float(rk_cfg.base_weight)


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
    by_id = {c.evidence_id: h for c, h in zip(cands, hits, strict=True)}
    return [by_id[c.evidence_id] for c in sel.selected], suff, len(sel.dropped_low_score), top_rk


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
    cands, aligned_hits = hydrate_expanded_candidates(db, workspace_id, runtime.active_generation, hits)
    max_frames, w_rk, w_base = _rerank_policy_opts(runtime)
    with tempfile.TemporaryDirectory(prefix="vms_rk_") as td:
        tmp_dir = Path(td) if store is not None else None
        dl_cache: dict[str, Path] = {}
        rcands = [
            _to_reranker_candidate(db, store, c, i + 1, tmp_dir, max_frames, dl_cache) for i, c in enumerate(cands)
        ]
        ranked_rows, fb_reason, rk_meta = runtime.rerank_candidates(
            query_vi=plan.original_query, candidates=rcands, rerank_weight=w_rk, base_weight=w_base
        )
    chosen_hits, suff, dropped, top_rk = _select_from_ranked_rows(
        plan,
        cands,
        ranked_rows,
        rk_meta,
        hits=aligned_hits,
        max_images=max_images,
        use_rerank_pruning=use_rerank_pruning,
        selection_mode=selection_mode,
    )
    meta = build_rag_meta(plan, len(cands), len(chosen_hits), rk_meta, fb_reason, suff, dropped, top_rk)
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
