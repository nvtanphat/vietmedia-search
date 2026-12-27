"""Lexical Vietnamese BM25 branch and winning-segment-preserving RRF fusion."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import Artifact, Asset, AssetVersion, Segment
from src.vietmedia.qa import build_ocr_bm25_index
from src.vietmedia.retrieval import (
    VietnameseBM25Index,
    deduplicate_hits_by_parent_asset,
    fuse_multimodal_rankings,
)

LEXICAL_MODALITIES = ("ocr", "asr", "transcript", "caption")
VALID_TARGET_KINDS = ("image", "video", "audio")


def _load_lexical_rows(
    db: Session, workspace_id: str, generation: str, target_kind: str | None, lexical_only_ocr: bool
) -> tuple[list[tuple[Asset, Segment]], dict[str, list[tuple[str, str]]]]:
    q_assets = (
        select(Asset, Segment)
        .join(AssetVersion, AssetVersion.asset_id == Asset.id)
        .join(Segment, Segment.asset_version_id == AssetVersion.id)
        .where(
            Asset.workspace_id == workspace_id,
            Asset.deleted_at.is_(None),
            Asset.status == "READY",
            Segment.generation == generation,
        )
    )
    if target_kind in VALID_TARGET_KINDS:
        q_assets = q_assets.where(Asset.kind == target_kind)
    rows = list(db.execute(q_assets).all())
    seg_ids = [seg.id for _asset, seg in rows]
    artifacts_by_seg: dict[str, list[tuple[str, str]]] = defaultdict(list)
    if seg_ids:
        modalities = ("ocr",) if lexical_only_ocr else LEXICAL_MODALITIES
        art_rows = db.execute(
            select(Artifact.segment_id, Artifact.modality, Artifact.text_content).where(
                Artifact.segment_id.in_(seg_ids), Artifact.modality.in_(modalities), Artifact.text_content.is_not(None)
            )
        ).all()
        for sid, mod, txt in art_rows:
            if txt and txt.strip():
                artifacts_by_seg[sid].append((mod, txt.strip()))
    return rows, artifacts_by_seg


def _rank_ocr_only(
    rows: list[tuple[Asset, Segment]],
    artifacts_by_seg: dict[str, list[tuple[str, str]]],
    query_vi: str,
    bm25_top_k_cfg: int,
    top_k: int,
) -> tuple[list[tuple[str, float]], dict[str, str], dict[str, dict[str, str]], set[str]]:
    seg_to_asset: dict[str, str] = {}
    seg_meta: dict[str, dict[str, str]] = {}
    sources_used: set[str] = set()
    ocr_by_seg: dict[str, str] = {}
    for asset, seg in rows:
        ocr_texts = [txt for mod, txt in artifacts_by_seg.get(seg.id, []) if mod == "ocr"]
        if ocr_texts:
            sources_used.add("ocr")
        joined = " ".join(ocr_texts).strip()
        ocr_by_seg[seg.id] = joined
        seg_to_asset[seg.id] = asset.id
        seg_meta[seg.id] = {"matched_modality": "ocr", "snippet": joined[:240]}
    ranked = (
        build_ocr_bm25_index(ocr_by_seg).search(query_vi, top_k=min(100, max(bm25_top_k_cfg, top_k)))
        if ocr_by_seg
        else []
    )
    return ranked, seg_to_asset, seg_meta, sources_used


def run_lexical_branch(
    db: Session,
    *,
    workspace_id: str,
    generation: str,
    query_vi: str,
    target_kind: str | None,
    top_k: int,
    bm25_top_k_cfg: int,
    lexical_only_ocr: bool,
) -> tuple[list[tuple[str, float]], dict[str, str], dict[str, dict[str, str]], set[str]]:
    """Run batched Vietnamese BM25 over clean OCR (eval parity) or all lexical metadata."""
    rows, artifacts_by_seg = _load_lexical_rows(db, workspace_id, generation, target_kind, lexical_only_ocr)
    if lexical_only_ocr:
        return _rank_ocr_only(rows, artifacts_by_seg, query_vi, bm25_top_k_cfg, top_k)
    seg_to_asset: dict[str, str] = {}
    seg_meta: dict[str, dict[str, str]] = {}
    sources_used: set[str] = set()
    doc_ids, texts = [], []
    for asset, seg in rows:
        arts = artifacts_by_seg.get(seg.id, [])
        sources_used.update(mod for mod, _txt in arts)
        if asset.filename:
            sources_used.add("filename")
        if combined := " ".join([asset.filename, *[txt for _mod, txt in arts]]).strip():
            doc_ids.append(seg.id)
            texts.append(combined)
            seg_to_asset[seg.id] = asset.id
            top_mod = arts[0][0] if arts else "filename"
            snippet = arts[0][1][:240] if arts else asset.filename
            seg_meta[seg.id] = {"matched_modality": top_mod, "snippet": snippet}
    ranked = (
        VietnameseBM25Index(doc_ids, texts).search(query_vi, top_k=min(100, max(bm25_top_k_cfg, top_k * 5)))
        if doc_ids
        else []
    )
    return ranked, seg_to_asset, seg_meta, sources_used


def _resolve_mod_and_snippet(has_dense: bool, has_clap: bool, lm: dict[str, str] | None) -> tuple[str, str]:
    if lm is not None:
        prefix = "hybrid:" if has_dense else ("hybrid:audio_clap+" if has_clap else "")
        return f"{prefix}{lm['matched_modality']}", lm.get("snippet") or ""
    if has_clap:
        return "audio_clap", ""
    return ("visual_vi", "") if has_dense else ("bm25", "")


def _hit_entry(
    seg_id: str,
    score: float,
    seg_to_asset: dict[str, str],
    dense_by_seg: dict[str, dict[str, Any]],
    lex_meta: dict[str, dict[str, str]],
    clap_by_seg: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    mod, snippet = _resolve_mod_and_snippet(seg_id in dense_by_seg, seg_id in (clap_by_seg or {}), lex_meta.get(seg_id))
    return {
        "asset_id": seg_to_asset.get(seg_id, ""),
        "segment_id": seg_id,
        "score": float(score),
        "matched_modality": mod,
        "snippet": snippet or None,
    }


def _collect_dense_index(
    dense_hits: list[dict[str, Any]], seg_to_asset: dict[str, str]
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    dense_seg_ids: list[str] = []
    dense_by_seg: dict[str, dict[str, Any]] = {}
    for h in dense_hits:
        sid, aid = h["payload"].get("segment_id"), h["payload"].get("asset_id")
        if sid:
            dense_seg_ids.append(sid)
            dense_by_seg.setdefault(sid, h)
            if aid:
                seg_to_asset[sid] = aid
    return dense_seg_ids, dense_by_seg


def _single_branch_hits(
    dense_ids: list[str],
    dense_map: dict[str, dict[str, Any]],
    clap_ids: list[str],
    clap_map: dict[str, dict[str, Any]],
    ranked_lex: list[tuple[str, float]],
    seg_to_asset: dict[str, str],
    lex_meta: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    if dense_ids:
        return [_hit_entry(sid, float(dense_map[sid]["score"]), seg_to_asset, dense_map, {}) for sid in dense_ids]
    if clap_ids:
        return [
            _hit_entry(sid, float(clap_map[sid]["score"]), seg_to_asset, {}, lex_meta, clap_map) for sid in clap_ids
        ]
    return [_hit_entry(sid, sc, seg_to_asset, {}, lex_meta) for sid, sc in ranked_lex]


def _collect_branches(
    d_ids: list[str], c_ids: list[str], bm25: list[tuple[str, float]], asr: list[tuple[str, float]]
) -> dict[str, list[str]]:
    pairs = (
        ("visual_vi", d_ids),
        ("audio_clap", c_ids),
        ("ocr_bm25", [s for s, _ in bm25]),
        ("asr_bm25", [s for s, _ in asr]),
    )
    return {k: v for k, v in pairs if v}


def fuse_rankings(
    dense_hits: list[dict[str, Any]],
    bm25_ranked: list[tuple[str, float]],
    seg_to_asset: dict[str, str],
    lex_meta: dict[str, dict[str, str]],
    *,
    rrf_k: int,
    top_k: int,
    clap_hits: list[dict[str, Any]] | None = None,
    asr_ranked: list[tuple[str, float]] | None = None,
    branch_weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Fuse visual, CLAP (512-d), OCR, and ASR rankings strictly in rank space preserving winning segment."""
    d_ids, d_map = _collect_dense_index(dense_hits, seg_to_asset)
    c_ids, c_map = _collect_dense_index(clap_hits or [], seg_to_asset)
    asr_list = asr_ranked or []
    branches = _collect_branches(d_ids, c_ids, bm25_ranked, asr_list)
    if len(branches) >= 2:
        method = "weighted_rrf" if branch_weights else "rrf"
        fused = fuse_multimodal_rankings(
            branches, method=method, branch_weights=branch_weights, rrf_k=rrf_k, top_k=min(100, top_k * 5)
        )
        hits = [_hit_entry(sid, sc, seg_to_asset, d_map, lex_meta, c_map) for sid, sc in fused]
    else:
        hits = _single_branch_hits(d_ids, d_map, c_ids, c_map, bm25_ranked or asr_list, seg_to_asset, lex_meta)
    return deduplicate_hits_by_parent_asset(hits, top_k=top_k)


def summarize_visual_signals(dense_hits: list[dict[str, Any]]) -> dict[str, float]:
    """Compute top-1 visual score and margin for selective-answering signal extraction."""
    top1 = round(float(dense_hits[0]["score"]), 4) if dense_hits else 0.0
    margin = round(float(dense_hits[0]["score"]) - float(dense_hits[1]["score"]), 4) if len(dense_hits) > 1 else 0.0
    return {"top1_visual": top1, "visual_margin": margin}


def build_search_response(
    run_id: str,
    generation: str,
    routed: str,
    degraded: bool,
    degraded_reason: str | None,
    lexical_sources: set[str],
    results: list[dict[str, Any]],
    dense_hits: list[dict[str, Any]],
    bm25_ranked: list[tuple[str, float]],
    total_ms: float,
    retrieval_ms: float,
) -> dict[str, Any]:
    """Assemble final search API response payload."""
    bm25_top1 = round(float(bm25_ranked[0][1]), 4) if bm25_ranked else 0.0
    return {
        "search_run_id": run_id,
        "index_generation": generation,
        "routed_intent": routed,
        "degraded": degraded,
        "degraded_reason": degraded_reason,
        "lexical_sources": sorted(lexical_sources),
        "results": results,
        "retrieval_signals": {**summarize_visual_signals(dense_hits), "bm25_top1": bm25_top1},
        "latency_ms": {"total": round(total_ms, 2), "retrieval": round(retrieval_ms, 2), "rerank": 0.0},
    }
