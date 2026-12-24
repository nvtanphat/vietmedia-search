"""Hybrid retrieval orchestrator reusing VietnameseBM25Index, RRF, and parent dedup."""

from __future__ import annotations

import hashlib
import logging
import time
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import Asset, AssetVersion, EmbeddingRef, SearchRun, Segment
from apps.api.services.search_lexical import build_search_response, fuse_rankings, run_lexical_branch
from apps.api.storage import ObjectStore, QdrantStore
from src.vietmedia.config import RetrievalPolicyConfig
from src.vietmedia.retrieval import route_query
from src.vietmedia.serving.runtime import RuntimeProtocol

logger = logging.getLogger(__name__)


def _filter_authorized_dense_hits(
    db: Session, dense_hits: list[dict[str, Any]], generation: str
) -> list[dict[str, Any]]:
    hit_seg_ids = {h["payload"]["segment_id"] for h in dense_hits if h.get("payload", {}).get("segment_id")}
    if not hit_seg_ids:
        return []
    ref_rows = db.execute(
        select(EmbeddingRef.segment_id, EmbeddingRef.point_id).where(
            EmbeddingRef.segment_id.in_(hit_seg_ids),
            EmbeddingRef.generation == generation,
            EmbeddingRef.vector_name == QdrantStore.VECTOR_NAME,
        )
    ).all()
    auth = {sid: pid for sid, pid in ref_rows}
    return [
        h
        for h in dense_hits
        if (sid := h.get("payload", {}).get("segment_id")) in auth and h.get("point_id") == auth[sid]
    ]


def _search_dense_authorized(
    db: Session,
    qdrant: QdrantStore,
    runtime: RuntimeProtocol,
    *,
    workspace_id: str,
    query_vi: str,
    limit: int,
    target_kind: str | None = None,
) -> tuple[list[dict[str, Any]], bool, bool, str | None]:
    generation = runtime.active_generation
    qvec, cache_hit = runtime.encode_query_text(query_vi)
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
        return [], cache_hit, True, "qdrant_unavailable"
    return _filter_authorized_dense_hits(db, dense_hits, generation), cache_hit, False, None


def _summarize_visual_signals(dense_hits: list[dict[str, Any]]) -> dict[str, float]:
    top1 = round(float(dense_hits[0]["score"]), 4) if dense_hits else 0.0
    margin = round(float(dense_hits[0]["score"]) - float(dense_hits[1]["score"]), 4) if len(dense_hits) > 1 else 0.0
    return {"top1_visual": top1, "visual_margin": margin}


def compute_visual_retrieval_signals(
    db: Session,
    qdrant: QdrantStore,
    runtime: RuntimeProtocol,
    *,
    workspace_id: str,
    query_vi: str,
    target_kind: str | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    """Compute real SigLIP-2 top1_visual and visual_margin for selective answering when mode='bm25'."""
    dense_hits, _cache_hit, degraded, degraded_reason = _search_dense_authorized(
        db, qdrant, runtime, workspace_id=workspace_id, query_vi=query_vi, limit=limit, target_kind=target_kind
    )
    return {
        **_summarize_visual_signals(dense_hits),
        "visual_signal_available": not degraded and bool(dense_hits),
        "degraded_reason": degraded_reason,
    }


def _resolve_segments_for_assets(
    db: Session, assets_by_id: dict[str, Asset], dense_best_seg: dict[str, str], generation: str
) -> tuple[dict[str, Segment], dict[str, Segment]]:
    best_seg_ids = [dense_best_seg[aid] for aid in assets_by_id if aid in dense_best_seg]
    segs_by_id = (
        {s.id: s for s in db.scalars(select(Segment).where(Segment.id.in_(best_seg_ids)))} if best_seg_ids else {}
    )
    missing = [aid for aid in assets_by_id if dense_best_seg.get(aid) not in segs_by_id]
    fallback_seg: dict[str, Segment] = {}
    if missing:
        ver_rows = db.execute(
            select(AssetVersion.asset_id, Segment)
            .join(Segment, Segment.asset_version_id == AssetVersion.id)
            .where(AssetVersion.asset_id.in_(missing), Segment.generation == generation)
            .order_by(AssetVersion.created_at.desc())
        ).all()
        for aid, seg_row in ver_rows:
            fallback_seg.setdefault(aid, seg_row)
    return segs_by_id, fallback_seg


def _presign_thumb(store: ObjectStore, seg: Segment | None) -> str | None:
    if not seg or not seg.thumbnail_key:
        return None
    try:
        return store.presign_get(seg.thumbnail_key)
    except Exception as exc:
        logger.warning("thumbnail_presign_failed key=%s err=%s", seg.thumbnail_key, exc)
        return None


def _build_hit_item(store: ObjectStore, asset: Asset, seg: Segment | None, rank: int, score: float) -> dict[str, Any]:
    mode = "whole_clip" if asset.kind == "video" else "image"
    return {
        "asset_id": asset.id,
        "segment_id": seg.id if seg else None,
        "filename": asset.filename,
        "kind": asset.kind,
        "indexing_mode": mode,
        "start_ms": seg.start_ms if seg else None,
        "end_ms": seg.end_ms if seg else None,
        "rank": rank,
        "ranking_score": round(float(score), 6),
        "thumbnail_url": _presign_thumb(store, seg),
        "evidence": [{"type": "visual", "segment_id": seg.id, "indexing_mode": mode}] if seg else [],
    }


def _hydrate_search_results(
    db: Session,
    store: ObjectStore,
    fused: list[tuple[str, float]],
    dense_hits: list[dict[str, Any]],
    *,
    workspace_id: str,
    generation: str,
) -> list[dict[str, Any]]:
    if not fused:
        return []
    dense_best_seg = {
        h["payload"]["asset_id"]: h["payload"]["segment_id"]
        for h in dense_hits
        if h["payload"].get("asset_id") and h["payload"].get("segment_id")
    }
    assets_by_id = {
        a.id: a
        for a in db.scalars(
            select(Asset).where(
                Asset.id.in_([aid for aid, _ in fused]),
                Asset.workspace_id == workspace_id,
                Asset.deleted_at.is_(None),
                Asset.status == "READY",
            )
        )
    }
    segs_by_id, fallback_seg = _resolve_segments_for_assets(db, assets_by_id, dense_best_seg, generation)
    results: list[dict[str, Any]] = []
    for asset_id, score in fused:
        if (asset := assets_by_id.get(asset_id)) is None:
            continue
        seg = segs_by_id.get(dense_best_seg.get(asset_id, "")) or fallback_seg.get(asset_id)
        results.append(_build_hit_item(store, asset, seg, len(results) + 1, score))
    return results


def _record_search_run(
    db: Session,
    workspace_id: str,
    generation: str,
    query_vi: str,
    config_hash: str,
    results: list[dict[str, Any]],
    total_ms: float,
    cache_hit: bool,
) -> SearchRun:
    run = SearchRun(
        workspace_id=workspace_id,
        generation=generation,
        query_hash=hashlib.sha256(query_vi.strip().lower().encode("utf-8")).hexdigest(),
        config_hash=config_hash,
        result_ids_json=[r["asset_id"] for r in results],
        latency_ms=round(total_ms, 2),
        cache_hit=cache_hit,
    )
    db.add(run)
    db.commit()
    return run


def _run_search_branches(
    db: Session,
    qdrant: QdrantStore,
    runtime: RuntimeProtocol,
    workspace_id: str,
    generation: str,
    query_vi: str,
    target_kind: str | None,
    top_k: int,
    bm25_cap: int,
    mode: str,
    lexical_only_ocr: bool,
) -> tuple[list[dict[str, Any]], bool, bool, str | None, list[tuple[str, float]], dict[str, str], set[str]]:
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
    else:
        dense_hits, cache_hit, degraded, degraded_reason = [], False, False, None
    if mode in ("bm25", "hybrid"):
        bm25_ranked, seg_to_asset, lexical_sources = run_lexical_branch(
            db,
            workspace_id=workspace_id,
            generation=generation,
            query_vi=query_vi,
            target_kind=target_kind,
            top_k=top_k,
            bm25_top_k_cfg=bm25_cap,
            lexical_only_ocr=lexical_only_ocr,
        )
    else:
        bm25_ranked, seg_to_asset, lexical_sources = [], {}, set()
    return dense_hits, cache_hit, degraded, degraded_reason, bm25_ranked, seg_to_asset, lexical_sources


def execute_search(
    db: Session,
    store: ObjectStore,
    qdrant: QdrantStore,
    runtime: RuntimeProtocol,
    *,
    workspace_id: str,
    query_vi: str,
    target_kind: str | None = None,
    top_k: int = 10,
    mode: str = "hybrid",
    lexical_only_ocr: bool = False,
) -> dict[str, Any]:
    """Run tenant-isolated hybrid (dense Qdrant + Vietnamese BM25) search with PG ACL recheck."""
    t0, generation = time.perf_counter(), runtime.active_generation
    ret_cfg = runtime.runtime_policy.retrieval if runtime.runtime_policy is not None else RetrievalPolicyConfig()
    bm25_cap = max(ret_cfg.bm25_top_k, top_k * 5) if runtime.runtime_policy is None else ret_cfg.bm25_top_k
    routed, t_ret0 = route_query(query_vi, has_query_image=False), time.perf_counter()
    dense_hits, cache_hit, degraded, degraded_reason, bm25_ranked, seg_to_asset, lexical_sources = _run_search_branches(
        db, qdrant, runtime, workspace_id, generation, query_vi, target_kind, top_k, bm25_cap, mode, lexical_only_ocr
    )
    fused = fuse_rankings(dense_hits, bm25_ranked, seg_to_asset, rrf_k=ret_cfg.rrf_k, top_k=top_k)
    results = _hydrate_search_results(db, store, fused, dense_hits, workspace_id=workspace_id, generation=generation)
    retrieval_ms, total_ms = (time.perf_counter() - t_ret0) * 1000.0, (time.perf_counter() - t0) * 1000.0
    run = _record_search_run(
        db, workspace_id, generation, query_vi, runtime.lock_spec.config_hash(), results, total_ms, cache_hit
    )
    return build_search_response(
        run.id,
        generation,
        routed,
        degraded,
        degraded_reason,
        lexical_sources,
        results,
        dense_hits,
        bm25_ranked,
        total_ms,
        retrieval_ms,
    )
