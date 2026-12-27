"""Segment hydration, presigned thumbnail loading, and SearchRun recording helpers."""

from __future__ import annotations

import hashlib
import logging
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import Asset, AssetVersion, SearchRun, Segment
from apps.api.services.search_lexical import build_search_response
from apps.api.storage import ObjectStore

logger = logging.getLogger(__name__)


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


def _clamp_bound(req: Any, seg_val: int | None, *, is_start: bool) -> int | None:
    if req is None:
        return seg_val
    if seg_val is not None and ((is_start and int(req) < seg_val) or (not is_start and int(req) > seg_val)):
        return seg_val
    return int(req)


def _resolve_hit_span(hit: dict[str, Any], seg: Segment | None) -> tuple[int | None, int | None]:
    return (
        _clamp_bound(hit.get("start_ms"), seg.start_ms if seg else None, is_start=True),
        _clamp_bound(hit.get("end_ms"), seg.end_ms if seg else None, is_start=False),
    )


def _build_hit_item(
    store: ObjectStore, asset: Asset, seg: Segment | None, hit: dict[str, Any], rank: int
) -> dict[str, Any]:
    mode = "whole_clip" if asset.kind == "video" else ("audio" if asset.kind == "audio" else "image")
    mod = hit.get("matched_modality")
    s_ms, e_ms = _resolve_hit_span(hit, seg)
    base = dict.fromkeys(("segment_id", "segment_kind", "unit_key", "bbox"))
    s_attrs = (
        {"segment_id": seg.id, "segment_kind": seg.kind, "unit_key": seg.unit_key, "bbox": seg.bbox_json}
        if seg
        else base
    )
    s_attrs["start_ms"], s_attrs["end_ms"] = s_ms, e_ms
    ev = (
        [{"type": mod or "visual", "segment_id": seg.id, "segment_kind": seg.kind, "indexing_mode": mode}]
        if seg
        else []
    )
    return {
        "asset_id": asset.id,
        "filename": asset.filename,
        "kind": asset.kind,
        "indexing_mode": mode,
        **s_attrs,
        "matched_modality": mod,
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


def record_search_run(
    db: Session, ws: str, gen: str, q: str, h: str, res: list[dict[str, Any]], ms: float, hit: bool
) -> SearchRun:
    """Persist SearchRun audit row."""
    q_hash = hashlib.sha256(q.strip().lower().encode("utf-8")).hexdigest()
    run = SearchRun(
        workspace_id=ws,
        generation=gen,
        query_hash=q_hash,
        config_hash=h,
        result_ids_json=[r["asset_id"] for r in res],
        latency_ms=round(ms, 2),
        cache_hit=hit,
    )
    db.add(run)
    db.commit()
    return run


def hydrate_search_results(
    db: Session, store: ObjectStore, fused: list[dict[str, Any]], *, workspace_id: str, generation: str
) -> list[dict[str, Any]]:
    """Hydrate authorized search hits into API response items preserving winning segment provenance."""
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


def finalize_search_run(
    db: Session,
    store: ObjectStore,
    rt: Any,
    sq: Any,
    gen: str,
    plan: Any,
    b: Any,
    fused: list[dict[str, Any]],
    moments: list[dict[str, Any]],
    deg: tuple[bool, str | None, set[str]],
    timings: tuple[float, float],
) -> dict[str, Any]:
    """Hydrate authorized hits, persist SearchRun audit record, and log summary."""
    res = hydrate_search_results(db, store, fused, workspace_id=sq.workspace_id, generation=gen)
    run = record_search_run(
        db, sq.workspace_id, gen, sq.query_vi or "image_query", rt.lock_spec.config_hash(), res, timings[1], b.cache_hit
    )
    out = build_search_response(
        run.id, gen, plan.intent, deg[0], deg[1], deg[2], res, b.dense_hits, b.bm25_ranked, timings[1], timings[0]
    )
    out["moments"] = moments
    logger.info(
        "search_done gen=%s intent=%s cands=%d moments=%d deg=%s ms=%.1f",
        gen,
        plan.intent,
        len(res),
        len(moments),
        out["degraded"],
        timings[1],
    )
    return out
