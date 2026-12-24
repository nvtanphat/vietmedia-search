"""Lexical Vietnamese BM25 branch and RRF fusion helpers for search."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import Artifact, Asset, AssetVersion, Segment
from src.vietmedia.qa import build_ocr_bm25_index
from src.vietmedia.retrieval import VietnameseBM25Index, deduplicate_by_parent_asset, rrf_fuse_rankings

LEXICAL_MODALITIES = ("ocr", "caption", "transcript")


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
    if target_kind in ("image", "video"):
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
) -> tuple[list[tuple[str, float]], dict[str, str], set[str]]:
    seg_to_asset: dict[str, str] = {}
    sources_used: set[str] = set()
    ocr_by_seg: dict[str, str] = {}
    for asset, seg in rows:
        ocr_texts = [txt for mod, txt in artifacts_by_seg.get(seg.id, []) if mod == "ocr"]
        if ocr_texts:
            sources_used.add("ocr")
        ocr_by_seg[seg.id] = " ".join(ocr_texts).strip()
        seg_to_asset[seg.id] = asset.id
    ranked = (
        build_ocr_bm25_index(ocr_by_seg).search(query_vi, top_k=min(100, max(bm25_top_k_cfg, top_k)))
        if ocr_by_seg
        else []
    )
    return ranked, seg_to_asset, sources_used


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
) -> tuple[list[tuple[str, float]], dict[str, str], set[str]]:
    """Run batched Vietnamese BM25 over clean OCR (eval parity) or all lexical metadata."""
    rows, artifacts_by_seg = _load_lexical_rows(db, workspace_id, generation, target_kind, lexical_only_ocr)
    if lexical_only_ocr:
        return _rank_ocr_only(rows, artifacts_by_seg, query_vi, bm25_top_k_cfg, top_k)
    seg_to_asset: dict[str, str] = {}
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
    ranked = (
        VietnameseBM25Index(doc_ids, texts).search(query_vi, top_k=min(100, max(bm25_top_k_cfg, top_k * 5)))
        if doc_ids
        else []
    )
    return ranked, seg_to_asset, sources_used


def fuse_rankings(
    dense_hits: list[dict[str, Any]],
    bm25_ranked: list[tuple[str, float]],
    seg_to_asset: dict[str, str],
    *,
    rrf_k: int,
    top_k: int,
) -> list[tuple[str, float]]:
    """Fuse dense and lexical rankings via RRF and deduplicate by parent asset."""
    dense_seg_ids: list[str] = []
    for h in dense_hits:
        sid, aid = h["payload"].get("segment_id"), h["payload"].get("asset_id")
        if sid:
            dense_seg_ids.append(sid)
            if aid:
                seg_to_asset[sid] = aid
    if dense_seg_ids and bm25_ranked:
        fused = rrf_fuse_rankings([dense_seg_ids, [sid for sid, _ in bm25_ranked]], k=rrf_k, top_n=min(100, top_k * 5))
        return deduplicate_by_parent_asset(fused, seg_to_asset, top_k=top_k)
    if dense_seg_ids:
        scored = [(h["payload"]["segment_id"], float(h["score"])) for h in dense_hits]
        return deduplicate_by_parent_asset(scored, seg_to_asset, top_k=top_k)
    return deduplicate_by_parent_asset(bm25_ranked, seg_to_asset, top_k=top_k) if bm25_ranked else []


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
