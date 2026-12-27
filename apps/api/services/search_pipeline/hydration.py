"""Segment hydration, presigned thumbnail loading, and SearchRun recording helpers."""

from __future__ import annotations

import hashlib
import logging
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import Asset, AssetVersion, SearchRun, Segment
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


def _build_hit_item(
    store: ObjectStore, asset: Asset, seg: Segment | None, hit: dict[str, Any], rank: int
) -> dict[str, Any]:
    mode = "whole_clip" if asset.kind == "video" else ("audio" if asset.kind == "audio" else "image")
    mod = hit.get("matched_modality")
    s_attrs = (
        {
            "segment_id": seg.id,
            "segment_kind": seg.kind,
            "unit_key": seg.unit_key,
            "start_ms": seg.start_ms,
            "end_ms": seg.end_ms,
            "bbox": seg.bbox_json,
        }
        if seg
        else dict.fromkeys(("segment_id", "segment_kind", "unit_key", "start_ms", "end_ms", "bbox"))
    )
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
