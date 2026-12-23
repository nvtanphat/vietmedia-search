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

    active_modalities = ("ocr",) if lexical_only_ocr else LEXICAL_MODALITIES
    artifacts_by_seg: dict[str, list[tuple[str, str]]] = defaultdict(list)
    if seg_ids:
        art_rows = db.execute(
            select(Artifact.segment_id, Artifact.modality, Artifact.text_content).where(
                Artifact.segment_id.in_(seg_ids),
                Artifact.modality.in_(active_modalities),
                Artifact.text_content.is_not(None),
            )
        ).all()
        for sid, mod, txt in art_rows:
            if txt and txt.strip():
                artifacts_by_seg[sid].append((mod, txt.strip()))

    seg_to_asset: dict[str, str] = {}
    sources_used: set[str] = set()
    if lexical_only_ocr:
        ocr_by_seg: dict[str, str] = {}
        for asset, seg in rows:
            ocr_texts = [txt for mod, txt in artifacts_by_seg.get(seg.id, []) if mod == "ocr"]
            if ocr_texts:
                sources_used.add("ocr")
            ocr_by_seg[seg.id] = " ".join(ocr_texts).strip()
            seg_to_asset[seg.id] = asset.id
        if not ocr_by_seg:
            return [], seg_to_asset, sources_used
        ranked = build_ocr_bm25_index(ocr_by_seg).search(query_vi, top_k=min(100, max(bm25_top_k_cfg, top_k)))
        return ranked, seg_to_asset, sources_used

    doc_ids: list[str] = []
    texts: list[str] = []
    for asset, seg in rows:
        extras = [txt for _mod, txt in artifacts_by_seg.get(seg.id, [])]
        sources_used.update(mod for mod, _txt in artifacts_by_seg.get(seg.id, []))
        if asset.filename:
            sources_used.add("filename")
        combined = " ".join([asset.filename, *extras]).strip()
        if combined:
            doc_ids.append(seg.id)
            texts.append(combined)
            seg_to_asset[seg.id] = asset.id
    if not doc_ids:
        return [], seg_to_asset, sources_used
    ranked = VietnameseBM25Index(doc_ids, texts).search(query_vi, top_k=min(100, max(bm25_top_k_cfg, top_k * 5)))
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
    dense_seg_ids = [h["payload"]["segment_id"] for h in dense_hits if h["payload"].get("segment_id")]
    for h in dense_hits:
        sid, aid = h["payload"].get("segment_id"), h["payload"].get("asset_id")
        if sid and aid:
            seg_to_asset[sid] = aid
    if dense_seg_ids and bm25_ranked:
        fused_segs = rrf_fuse_rankings(
            [dense_seg_ids, [sid for sid, _ in bm25_ranked]], k=rrf_k, top_n=min(100, top_k * 5)
        )
        return deduplicate_by_parent_asset(fused_segs, seg_to_asset, top_k=top_k)
    if dense_seg_ids:
        scored = [(h["payload"]["segment_id"], float(h["score"])) for h in dense_hits if h["payload"].get("segment_id")]
        return deduplicate_by_parent_asset(scored, seg_to_asset, top_k=top_k)
    if bm25_ranked:
        return deduplicate_by_parent_asset(bm25_ranked, seg_to_asset, top_k=top_k)
    return []
