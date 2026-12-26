"""Hybrid retrieval orchestrator reusing VietnameseBM25Index, RRF, and winning-segment dedup."""

from __future__ import annotations

import base64
import hashlib
import io
import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import Asset, AssetVersion, EmbeddingRef, SearchRun, Segment
from apps.api.services.search_lexical import build_search_response, fuse_rankings
from apps.api.services.search_pipeline.query_branches import run_search_branches
from apps.api.storage import ObjectStore, QdrantStore
from src.vietmedia.config import RetrievalPolicyConfig
from src.vietmedia.perception import crop_normalized_bbox
from src.vietmedia.retrieval import compose_multimodal_query_vector, route_query
from src.vietmedia.serving.runtime import RuntimeProtocol

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _SearchQuery:
    workspace_id: str
    query_vi: str
    target_kind: str | None
    top_k: int
    mode: str
    lexical_only_ocr: bool
    query_image_b64: str | None = None
    query_bbox: list[float] | None = None
    image_weight: float = 0.65


def _filter_authorized_dense_hits(db: Session, dense_hits: list[dict[str, Any]], gen: str) -> list[dict[str, Any]]:
    hit_seg_ids = {h["payload"]["segment_id"] for h in dense_hits if h.get("payload", {}).get("segment_id")}
    if not hit_seg_ids:
        return []
    rows = db.execute(
        select(EmbeddingRef.segment_id, EmbeddingRef.point_id).where(
            EmbeddingRef.segment_id.in_(hit_seg_ids),
            EmbeddingRef.generation == gen,
            EmbeddingRef.vector_name == QdrantStore.VECTOR_NAME,
        )
    ).all()
    auth = {sid: pid for sid, pid in rows}
    return [
        h
        for h in dense_hits
        if (sid := h.get("payload", {}).get("segment_id")) in auth and h.get("point_id") == auth[sid]
    ]


def _encode_query_vector(rt: RuntimeProtocol, sq: _SearchQuery) -> tuple[np.ndarray, bool]:
    if not sq.query_image_b64:
        return rt.encode_query_text(sq.query_vi)
    from PIL import Image

    pil_img = Image.open(io.BytesIO(base64.b64decode(sq.query_image_b64.encode("ascii")))).convert("RGB")
    if sq.query_bbox is not None and len(sq.query_bbox) == 4:
        pil_img = crop_normalized_bbox(pil_img, sq.query_bbox)
    img_vec = np.asarray(rt.encode_pil_images([pil_img])[0], dtype=np.float32)  # type: ignore[attr-defined]
    if not sq.query_vi.strip():
        return compose_multimodal_query_vector(img_vec, None), False
    txt_vec, cache_hit = rt.encode_query_text(sq.query_vi)
    return compose_multimodal_query_vector(
        img_vec, txt_vec, image_weight=sq.image_weight, text_weight=1.0 - sq.image_weight
    ), cache_hit


def _search_dense_authorized(
    db: Session, qdrant: QdrantStore, rt: RuntimeProtocol, sq: _SearchQuery, limit: int
) -> tuple[list[dict[str, Any]], bool, bool, str | None]:
    gen = rt.active_generation
    qvec, cache_hit = _encode_query_vector(rt, sq)
    try:
        hits = qdrant.search_vectors(
            generation=gen,
            workspace_id=sq.workspace_id,
            query_vector=qvec,
            embedding_dim=rt.embedding_dim,
            limit=limit,
            target_kind=sq.target_kind,
        )
    except Exception as exc:
        logger.warning("qdrant_search_failed workspace=%s gen=%s err=%s", sq.workspace_id, gen, exc)
        return [], cache_hit, True, "qdrant_unavailable"
    return _filter_authorized_dense_hits(db, hits, gen), cache_hit, False, None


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
    sq = _SearchQuery(workspace_id, query_vi, target_kind, limit, "dense", False)
    hits, _cache, degraded, reason = _search_dense_authorized(db, qdrant, runtime, sq, limit=limit)
    top1 = round(float(hits[0]["score"]), 4) if hits else 0.0
    margin = round(float(hits[0]["score"]) - float(hits[1]["score"]), 4) if len(hits) > 1 else 0.0
    return {
        "top1_visual": top1,
        "visual_margin": margin,
        "visual_signal_available": not degraded and bool(hits),
        "degraded_reason": reason,
    }


def _resolve_segments_for_hits(
    db: Session, assets_by_id: dict[str, Asset], winning_seg: dict[str, str], gen: str
) -> tuple[dict[str, Segment], dict[str, Segment]]:
    seg_ids = [winning_seg[aid] for aid in assets_by_id if aid in winning_seg]
    segs_by_id = {s.id: s for s in db.scalars(select(Segment).where(Segment.id.in_(seg_ids)))} if seg_ids else {}
    missing = [aid for aid in assets_by_id if winning_seg.get(aid) not in segs_by_id]
    fallback: dict[str, Segment] = {}
    if missing:
        stmt = (
            select(AssetVersion.asset_id, Segment)
            .join(Segment, Segment.asset_version_id == AssetVersion.id)
            .where(AssetVersion.asset_id.in_(missing), Segment.generation == gen)
            .order_by(AssetVersion.created_at.desc())
        )
        for aid, seg_row in db.execute(stmt).all():
            fallback.setdefault(aid, seg_row)
    return segs_by_id, fallback


def _presign_thumb(store: ObjectStore, seg: Segment | None) -> str | None:
    if not seg or not seg.thumbnail_key:
        return None
    try:
        return store.presign_get(seg.thumbnail_key)
    except Exception as exc:
        logger.warning("thumbnail_presign_failed key=%s err=%s", seg.thumbnail_key, exc)
        return None


def _build_hit_item(
    store: ObjectStore, asset: Asset, seg: Segment | None, hit: dict[str, Any], rank: int
) -> dict[str, Any]:
    mode = "whole_clip" if asset.kind == "video" else ("audio" if asset.kind == "audio" else "image")
    matched_mod = hit.get("matched_modality")
    seg_attrs = (
        {
            "segment_id": seg.id,
            "segment_kind": seg.kind,
            "unit_key": seg.unit_key,
            "start_ms": seg.start_ms,
            "end_ms": seg.end_ms,
            "bbox": seg.bbox_json,
        }
        if seg
        else {k: None for k in ("segment_id", "segment_kind", "unit_key", "start_ms", "end_ms", "bbox")}
    )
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
        **seg_attrs,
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


def _record_search_run(
    db: Session, ws: str, gen: str, q: str, h: str, res: list[dict[str, Any]], ms: float, hit: bool
) -> SearchRun:
    run = SearchRun(
        workspace_id=ws,
        generation=gen,
        query_hash=hashlib.sha256(q.strip().lower().encode("utf-8")).hexdigest(),
        config_hash=h,
        result_ids_json=[r["asset_id"] for r in res],
        latency_ms=round(ms, 2),
        cache_hit=hit,
    )
    db.add(run)
    db.commit()
    return run


def _hydrate_search_results(
    db: Session, store: ObjectStore, fused: list[dict[str, Any]], *, workspace_id: str, generation: str
) -> list[dict[str, Any]]:
    if not fused:
        return []
    a_ids = [str(h["asset_id"]) for h in fused if h.get("asset_id")]
    win = {str(h["asset_id"]): str(h["segment_id"]) for h in fused if h.get("segment_id")}
    assets = _lookup_ready_assets(db, workspace_id, a_ids)
    segs_by_id, fallback = _resolve_segments_for_hits(db, assets, win, generation)
    out: list[dict[str, Any]] = []
    for hit in fused:
        asset = assets.get(str(hit.get("asset_id") or ""))
        if asset is None:
            continue
        seg = segs_by_id.get(win.get(asset.id, "")) or fallback.get(asset.id)
        out.append(_build_hit_item(store, asset, seg, hit, len(out) + 1))
    return out


def _execute_query_obj(
    db: Session, store: ObjectStore, qdrant: QdrantStore, rt: RuntimeProtocol, sq: _SearchQuery
) -> dict[str, Any]:
    t0, gen = time.perf_counter(), rt.active_generation
    ret_cfg = rt.runtime_policy.retrieval if rt.runtime_policy is not None else RetrievalPolicyConfig()
    bm25_cap = max(ret_cfg.bm25_top_k, sq.top_k * 5) if rt.runtime_policy is None else ret_cfg.bm25_top_k
    routed, t_ret0 = route_query(sq.query_vi, has_query_image=bool(sq.query_image_b64)), time.perf_counter()
    b = run_search_branches(db, qdrant, rt, sq, gen, bm25_cap, _search_dense_authorized)
    fused = fuse_rankings(b.dense_hits, b.bm25_ranked, b.seg_to_asset, b.lex_meta, rrf_k=ret_cfg.rrf_k, top_k=sq.top_k)
    res = _hydrate_search_results(db, store, fused, workspace_id=sq.workspace_id, generation=gen)
    ret_ms, tot_ms = (time.perf_counter() - t_ret0) * 1000.0, (time.perf_counter() - t0) * 1000.0
    run = _record_search_run(
        db, sq.workspace_id, gen, sq.query_vi or "image_query", rt.lock_spec.config_hash(), res, tot_ms, b.cache_hit
    )
    return build_search_response(
        run.id,
        gen,
        routed,
        b.degraded,
        b.degraded_reason,
        b.lexical_sources,
        res,
        b.dense_hits,
        b.bm25_ranked,
        tot_ms,
        ret_ms,
    )


def execute_search(
    db: Session,
    store: ObjectStore,
    qdrant: QdrantStore,
    runtime: RuntimeProtocol,
    *,
    workspace_id: str,
    query_vi: str,
    query_image_b64: str | None = None,
    query_bbox: list[float] | None = None,
    image_weight: float = 0.65,
    target_kind: str | None = None,
    top_k: int = 10,
    mode: str = "hybrid",
    lexical_only_ocr: bool = False,
) -> dict[str, Any]:
    """Run tenant-isolated hybrid (dense Qdrant + Vietnamese BM25 + optional I2I/region) search."""
    sq = _SearchQuery(
        workspace_id, query_vi, target_kind, top_k, mode, lexical_only_ocr, query_image_b64, query_bbox, image_weight
    )
    return _execute_query_obj(db, store, qdrant, runtime, sq)
