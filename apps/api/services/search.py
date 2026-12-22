"""Hybrid retrieval orchestrator reusing VietnameseBM25Index, RRF, and parent dedup."""
from __future__ import annotations

import hashlib
import logging
import time
from collections import defaultdict
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import Artifact, Asset, AssetVersion, EmbeddingRef, SearchRun, Segment
from apps.api.storage import ObjectStore, QdrantStore
from src.vietmedia.qa import build_ocr_bm25_index
from src.vietmedia.retrieval import (
    VietnameseBM25Index,
    deduplicate_by_parent_asset,
    route_query,
    rrf_fuse_rankings,
)

logger = logging.getLogger(__name__)
_LEXICAL_MODALITIES = ("ocr", "caption", "transcript")


def _search_dense_authorized(
    db: Session,
    qdrant: QdrantStore,
    runtime: Any,
    *,
    workspace_id: str,
    query_vi: str,
    limit: int,
    target_kind: str | None = None,
) -> tuple[list[dict[str, Any]], bool, bool, str | None]:
    """Run dense SigLIP-2 Qdrant search and filter against authoritative EmbeddingRef rows."""
    generation = runtime.active_generation
    qvec, cache_hit = runtime.encode_query_text(query_vi)
    degraded = False
    degraded_reason: str | None = None
    try:
        dense_hits = qdrant.search_vectors(
            generation=generation,
            workspace_id=workspace_id,
            query_vector=qvec,
            embedding_dim=runtime.embedding_dim,
            limit=limit,
            target_kind=target_kind,
        )
    except Exception as exc:
        logger.warning("qdrant_search_failed workspace=%s gen=%s err=%s", workspace_id, generation, exc)
        degraded = True
        degraded_reason = "qdrant_unavailable"
        dense_hits = []
    if dense_hits:
        hit_seg_ids = {h["payload"]["segment_id"] for h in dense_hits if h.get("payload", {}).get("segment_id")}
        auth_points: dict[str, str] = {}
        if hit_seg_ids:
            ref_rows = db.execute(
                select(EmbeddingRef.segment_id, EmbeddingRef.point_id).where(
                    EmbeddingRef.segment_id.in_(hit_seg_ids),
                    EmbeddingRef.generation == generation,
                    EmbeddingRef.vector_name == QdrantStore.VECTOR_NAME,
                )
            ).all()
            auth_points = {sid: pid for sid, pid in ref_rows}
        dense_hits = [
            h
            for h in dense_hits
            if (sid := h.get("payload", {}).get("segment_id"))
            and sid in auth_points
            and h.get("point_id") == auth_points[sid]
        ]
    return dense_hits, cache_hit, degraded, degraded_reason


def _summarize_visual_signals(dense_hits: list[dict[str, Any]]) -> dict[str, float]:
    top1 = round(float(dense_hits[0]["score"]), 4) if dense_hits else 0.0
    margin = (
        round(float(dense_hits[0]["score"]) - float(dense_hits[1]["score"]), 4)
        if len(dense_hits) > 1
        else 0.0
    )
    return {"top1_visual": top1, "visual_margin": margin}


def compute_visual_retrieval_signals(
    db: Session,
    qdrant: QdrantStore,
    runtime: Any,
    *,
    workspace_id: str,
    query_vi: str,
    target_kind: str | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    """Compute real SigLIP-2 top1_visual and visual_margin for selective answering when mode='bm25'."""
    dense_hits, _cache_hit, degraded, degraded_reason = _search_dense_authorized(
        db,
        qdrant,
        runtime,
        workspace_id=workspace_id,
        query_vi=query_vi,
        limit=limit,
        target_kind=target_kind,
    )
    return {
        **_summarize_visual_signals(dense_hits),
        "visual_signal_available": not degraded and bool(dense_hits),
        "degraded_reason": degraded_reason,
    }


def execute_search(
    db: Session,
    store: ObjectStore,
    qdrant: QdrantStore,
    runtime: Any,
    *,
    workspace_id: str,
    query_vi: str,
    target_kind: str | None = None,
    top_k: int = 10,
    mode: str = "hybrid",
    lexical_only_ocr: bool = False,
) -> dict[str, Any]:
    """Run tenant-isolated hybrid (dense Qdrant + Vietnamese BM25) search with PG ACL recheck."""
    t0 = time.perf_counter()
    generation = runtime.active_generation
    rp = getattr(runtime, "runtime_policy", None)
    ret_cfg = (rp.retrieval if rp is not None else {}) or {}
    rrf_k = int(ret_cfg.get("rrf_k", 60))
    bm25_top_k_cfg = int(ret_cfg.get("bm25_top_k", max(20, top_k * 5)))
    routed = route_query(query_vi, has_query_image=False)

    # 1. Dense branch (SigLIP-2 locked adapter -> Qdrant named vector)
    t_ret0 = time.perf_counter()
    dense_hits: list[dict[str, Any]] = []
    cache_hit = False
    degraded = False
    degraded_reason: str | None = None
    if mode in ("dense", "hybrid"):
        dense_hits, cache_hit, degraded, degraded_reason = _search_dense_authorized(
            db,
            qdrant,
            runtime,
            workspace_id=workspace_id,
            query_vi=query_vi,
            limit=min(100, top_k * 5),
            target_kind=target_kind,
        )

    # 2. Lexical branch (Vietnamese BM25 with single batched Artifact query — no N+1)
    bm25_ranked: list[tuple[str, float]] = []
    seg_to_asset: dict[str, str] = {}
    lexical_sources_used: set[str] = set()
    if mode in ("bm25", "hybrid"):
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

        active_modalities = ("ocr",) if lexical_only_ocr else _LEXICAL_MODALITIES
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

        if lexical_only_ocr:
            # Strict eval/prod parity: build BM25 over clean OCR text only (no filename/UUID/caption/transcript)
            # and keep every READY segment in the corpus so IDF denominators match offline evaluation.
            ocr_by_seg: dict[str, str] = {}
            for asset, seg in rows:
                ocr_texts = [txt for mod, txt in artifacts_by_seg.get(seg.id, []) if mod == "ocr"]
                if ocr_texts:
                    lexical_sources_used.add("ocr")
                ocr_by_seg[seg.id] = " ".join(ocr_texts).strip()
                seg_to_asset[seg.id] = asset.id
            if ocr_by_seg:
                bm25 = build_ocr_bm25_index(ocr_by_seg)
                bm25_ranked = bm25.search(query_vi, top_k=min(100, max(bm25_top_k_cfg, top_k)))
        else:
            doc_ids: list[str] = []
            texts: list[str] = []
            for asset, seg in rows:
                extra_texts = []
                for mod, txt in artifacts_by_seg.get(seg.id, []):
                    extra_texts.append(txt)
                    lexical_sources_used.add(mod)
                if asset.filename:
                    lexical_sources_used.add("filename")
                combined = " ".join([asset.filename, *extra_texts]).strip()
                if combined:
                    doc_ids.append(seg.id)
                    texts.append(combined)
                    seg_to_asset[seg.id] = asset.id
            if doc_ids:
                bm25 = VietnameseBM25Index(doc_ids, texts)
                bm25_ranked = bm25.search(query_vi, top_k=min(100, max(bm25_top_k_cfg, top_k * 5)))

    # 3. Fusion + parent-asset deduplication
    dense_seg_ids = [h["payload"]["segment_id"] for h in dense_hits if h["payload"].get("segment_id")]
    for h in dense_hits:
        sid = h["payload"].get("segment_id")
        aid = h["payload"].get("asset_id")
        if sid and aid:
            seg_to_asset[sid] = aid

    rankings: list[list[str]] = []
    if dense_seg_ids:
        rankings.append(dense_seg_ids)
    if bm25_ranked:
        rankings.append([sid for sid, _ in bm25_ranked])

    if not rankings:
        fused: list[tuple[str, float]] = []
    elif len(rankings) == 1:
        if dense_hits and dense_seg_ids == rankings[0]:
            fused = deduplicate_by_parent_asset(
                [(h["payload"]["segment_id"], float(h["score"])) for h in dense_hits if h["payload"].get("segment_id")],
                seg_to_asset,
                top_k=top_k,
            )
        else:
            fused = deduplicate_by_parent_asset(bm25_ranked, seg_to_asset, top_k=top_k)
    else:
        fused_segs = rrf_fuse_rankings(rankings, k=rrf_k, top_n=min(100, top_k * 5))
        fused = deduplicate_by_parent_asset(fused_segs, seg_to_asset, top_k=top_k)

    # 4. Authoritative PostgreSQL ACL/status recheck before returning results (batched, no N+1)
    results: list[dict[str, Any]] = []
    dense_best_seg: dict[str, str] = {}
    for h in dense_hits:
        aid = h["payload"].get("asset_id")
        sid = h["payload"].get("segment_id")
        if aid and sid and aid not in dense_best_seg:
            dense_best_seg[aid] = sid

    candidate_asset_ids = [aid for aid, _ in fused]
    assets_by_id: dict[str, Asset] = {}
    segs_by_id: dict[str, Segment] = {}
    fallback_seg_by_asset: dict[str, Segment] = {}
    if candidate_asset_ids:
        assets_by_id = {
            a.id: a
            for a in db.scalars(
                select(Asset).where(
                    Asset.id.in_(candidate_asset_ids),
                    Asset.workspace_id == workspace_id,
                    Asset.deleted_at.is_(None),
                    Asset.status == "READY",
                )
            )
        }
        best_seg_ids = [dense_best_seg[aid] for aid in assets_by_id if aid in dense_best_seg]
        if best_seg_ids:
            segs_by_id = {s.id: s for s in db.scalars(select(Segment).where(Segment.id.in_(best_seg_ids)))}
        missing_seg_assets = [aid for aid in assets_by_id if dense_best_seg.get(aid) not in segs_by_id]
        if missing_seg_assets:
            ver_rows = db.execute(
                select(AssetVersion.asset_id, Segment)
                .join(Segment, Segment.asset_version_id == AssetVersion.id)
                .where(AssetVersion.asset_id.in_(missing_seg_assets), Segment.generation == generation)
                .order_by(AssetVersion.created_at.desc())
            ).all()
            for aid, seg_row in ver_rows:
                fallback_seg_by_asset.setdefault(aid, seg_row)

    for asset_id, score in fused:
        asset = assets_by_id.get(asset_id)
        if asset is None:
            continue
        best_seg_id = dense_best_seg.get(asset_id)
        seg = segs_by_id.get(best_seg_id) if best_seg_id else None
        if seg is None:
            seg = fallback_seg_by_asset.get(asset_id)
        thumb_url = None
        if seg and seg.thumbnail_key:
            try:
                thumb_url = store.presign_get(seg.thumbnail_key)
            except Exception:
                thumb_url = None
        indexing_mode = "whole_clip" if asset.kind == "video" else "image"
        results.append(
            {
                "asset_id": asset.id,
                "segment_id": seg.id if seg else None,
                "filename": asset.filename,
                "kind": asset.kind,
                "indexing_mode": indexing_mode,
                "start_ms": seg.start_ms if seg else None,
                "end_ms": seg.end_ms if seg else None,
                "rank": len(results) + 1,
                "ranking_score": round(float(score), 6),
                "thumbnail_url": thumb_url,
                "evidence": [{"type": "visual", "segment_id": seg.id, "indexing_mode": indexing_mode}] if seg else [],
            }
        )

    retrieval_ms = (time.perf_counter() - t_ret0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0
    qhash = hashlib.sha256(query_vi.strip().lower().encode("utf-8")).hexdigest()
    run = SearchRun(
        workspace_id=workspace_id,
        generation=generation,
        query_hash=qhash,
        config_hash=runtime.lock_spec.config_hash(),
        result_ids_json=[r["asset_id"] for r in results],
        latency_ms=round(total_ms, 2),
        cache_hit=cache_hit,
    )
    db.add(run)
    db.commit()
    return {
        "search_run_id": run.id,
        "index_generation": generation,
        "routed_intent": routed,
        "degraded": degraded,
        "degraded_reason": degraded_reason,
        "lexical_sources": sorted(lexical_sources_used),
        "results": results,
        "retrieval_signals": {
            **_summarize_visual_signals(dense_hits),
            "bm25_top1": round(float(bm25_ranked[0][1]), 4) if bm25_ranked else 0.0,
        },
        "latency_ms": {"total": round(total_ms, 2), "retrieval": round(retrieval_ms, 2), "rerank": 0.0},
    }
