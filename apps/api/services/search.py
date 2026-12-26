"""Hybrid retrieval orchestrator reusing VietnameseBM25Index, RRF, and winning-segment dedup."""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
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


@dataclass(frozen=True)
class _BranchOutput:
    dense_hits: list[dict[str, Any]]
    cache_hit: bool
    degraded: bool
    degraded_reason: str | None
    bm25_ranked: list[tuple[str, float]]
    seg_to_asset: dict[str, str]
    lex_meta: dict[str, dict[str, str]]
    lexical_sources: set[str]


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
    top1 = round(float(dense_hits[0]["score"]), 4) if dense_hits else 0.0
    margin = round(float(dense_hits[0]["score"]) - float(dense_hits[1]["score"]), 4) if len(dense_hits) > 1 else 0.0
    return {
        "top1_visual": top1,
        "visual_margin": margin,
        "visual_signal_available": not degraded and bool(dense_hits),
        "degraded_reason": degraded_reason,
    }


def _resolve_segments_for_hits(
    db: Session, assets_by_id: dict[str, Asset], winning_seg: dict[str, str], generation: str
) -> tuple[dict[str, Segment], dict[str, Segment]]:
    seg_ids = [winning_seg[aid] for aid in assets_by_id if aid in winning_seg]
    segs_by_id = {s.id: s for s in db.scalars(select(Segment).where(Segment.id.in_(seg_ids)))} if seg_ids else {}
    missing = [aid for aid in assets_by_id if winning_seg.get(aid) not in segs_by_id]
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


def _indexing_mode(kind: str) -> str:
    return "whole_clip" if kind == "video" else ("audio" if kind == "audio" else "image")


def _segment_fields(seg: Segment | None) -> dict[str, Any]:
    if seg is None:
        return {k: None for k in ("segment_id", "segment_kind", "unit_key", "start_ms", "end_ms", "bbox")}
    return {
        "segment_id": seg.id,
        "segment_kind": seg.kind,
        "unit_key": seg.unit_key,
        "start_ms": seg.start_ms,
        "end_ms": seg.end_ms,
        "bbox": seg.bbox_json,
    }


def _build_hit_item(
    store: ObjectStore, asset: Asset, seg: Segment | None, hit: dict[str, Any], rank: int
) -> dict[str, Any]:
    mode = _indexing_mode(asset.kind)
    matched_mod = hit.get("matched_modality")
    ev = (
        [{"type": matched_mod or "visual", "segment_id": seg.id, "segment_kind": seg.kind, "indexing_mode": mode}]
        if seg
        else []
    )
    return {
        "asset_id": asset.id,
        "filename": asset.filename,
        "kind": asset.kind,
        "indexing_mode": mode,
        **_segment_fields(seg),
        "matched_modality": matched_mod,
        "snippet": hit.get("snippet"),
        "rank": rank,
        "ranking_score": round(float(hit["score"]), 6),
        "thumbnail_url": _presign_thumb(store, seg),
        "evidence": ev,
    }


def _lookup_ready_assets(db: Session, workspace_id: str, asset_ids: list[str]) -> dict[str, Asset]:
    stmt = select(Asset).where(
        Asset.id.in_(asset_ids), Asset.workspace_id == workspace_id, Asset.deleted_at.is_(None), Asset.status == "READY"
    )
    return {a.id: a for a in db.scalars(stmt)}


def _hydrate_search_results(
    db: Session, store: ObjectStore, fused_hits: list[dict[str, Any]], *, workspace_id: str, generation: str
) -> list[dict[str, Any]]:
    if not fused_hits:
        return []
    asset_ids = [str(h["asset_id"]) for h in fused_hits if h.get("asset_id")]
    winning_seg = {str(h["asset_id"]): str(h["segment_id"]) for h in fused_hits if h.get("segment_id")}
    assets_by_id = _lookup_ready_assets(db, workspace_id, asset_ids)
    segs_by_id, fallback_seg = _resolve_segments_for_hits(db, assets_by_id, winning_seg, generation)
    results: list[dict[str, Any]] = []
    for hit in fused_hits:
        asset = assets_by_id.get(str(hit.get("asset_id") or ""))
        if asset is None:
            continue
        seg = segs_by_id.get(winning_seg.get(asset.id, "")) or fallback_seg.get(asset.id)
        results.append(_build_hit_item(store, asset, seg, hit, len(results) + 1))
    return results


def _record_search_run(
    db: Session, ws_id: str, gen: str, query_vi: str, cfg_hash: str, results: list[dict[str, Any]], ms: float, hit: bool
) -> SearchRun:
    run = SearchRun(
        workspace_id=ws_id,
        generation=gen,
        query_hash=hashlib.sha256(query_vi.strip().lower().encode("utf-8")).hexdigest(),
        config_hash=cfg_hash,
        result_ids_json=[r["asset_id"] for r in results],
        latency_ms=round(ms, 2),
        cache_hit=hit,
    )
    db.add(run)
    db.commit()
    return run


def _run_branches(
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
) -> _BranchOutput:
    dense: tuple[list[dict[str, Any]], bool, bool, str | None] = ([], False, False, None)
    if mode in ("dense", "hybrid"):
        dense = _search_dense_authorized(
            db,
            qdrant,
            runtime,
            workspace_id=workspace_id,
            query_vi=query_vi,
            limit=min(100, top_k * 5),
            target_kind=target_kind,
        )
    lex: tuple[list[tuple[str, float]], dict[str, str], dict[str, dict[str, str]], set[str]] = ([], {}, {}, set())
    if mode in ("bm25", "hybrid"):
        lex = run_lexical_branch(
            db,
            workspace_id=workspace_id,
            generation=generation,
            query_vi=query_vi,
            target_kind=target_kind,
            top_k=top_k,
            bm25_top_k_cfg=bm25_cap,
            lexical_only_ocr=lexical_only_ocr,
        )
    return _BranchOutput(dense[0], dense[1], dense[2], dense[3], lex[0], lex[1], lex[2], lex[3])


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
    """Run tenant-isolated hybrid (dense Qdrant + Vietnamese BM25) search preserving winning segments."""
    t0, gen = time.perf_counter(), runtime.active_generation
    ret_cfg = runtime.runtime_policy.retrieval if runtime.runtime_policy is not None else RetrievalPolicyConfig()
    bm25_cap = max(ret_cfg.bm25_top_k, top_k * 5) if runtime.runtime_policy is None else ret_cfg.bm25_top_k
    routed, t_ret0 = route_query(query_vi, has_query_image=False), time.perf_counter()
    b = _run_branches(
        db, qdrant, runtime, workspace_id, gen, query_vi, target_kind, top_k, bm25_cap, mode, lexical_only_ocr
    )
    fused = fuse_rankings(b.dense_hits, b.bm25_ranked, b.seg_to_asset, b.lex_meta, rrf_k=ret_cfg.rrf_k, top_k=top_k)
    results = _hydrate_search_results(db, store, fused, workspace_id=workspace_id, generation=gen)
    ret_ms, tot_ms = (time.perf_counter() - t_ret0) * 1000.0, (time.perf_counter() - t0) * 1000.0
    run = _record_search_run(
        db, workspace_id, gen, query_vi, runtime.lock_spec.config_hash(), results, tot_ms, b.cache_hit
    )
    return build_search_response(
        run.id,
        gen,
        routed,
        b.degraded,
        b.degraded_reason,
        b.lexical_sources,
        results,
        b.dense_hits,
        b.bm25_ranked,
        tot_ms,
        ret_ms,
    )
