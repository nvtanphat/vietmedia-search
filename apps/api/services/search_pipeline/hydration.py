"""Segment hydration, presigned thumbnail loading, and SearchRun recording helpers."""

from __future__ import annotations

import hashlib
import logging
from typing import Any

from sqlalchemy.orm import Session

from apps.api.db import Asset, SearchRun, Segment
from apps.api.services.qa_pipeline.media_loaders import resolve_hit_or_seg_bounds
from apps.api.services.search_lexical import build_search_response
from apps.api.services.search_pipeline.multimodal import MomentResult
from apps.api.services.search_pipeline.provenance import resolve_segments
from apps.api.storage import ObjectStore

logger = logging.getLogger(__name__)


def _presign_thumb(store: ObjectStore, seg: Segment | None) -> str | None:
    if not seg or not seg.thumbnail_key:
        return None
    try:
        return store.presign_get(seg.thumbnail_key)
    except Exception as exc:
        logger.warning("thumbnail_presign_failed key=%s err=%s", seg.thumbnail_key, exc)
        return None


def _build_evidence_list(
    asset: Asset,
    seg: Segment,
    hit: dict[str, Any],
    mode: str,
    rows: dict[tuple[str, str], tuple[Asset, Segment]],
) -> list[dict[str, Any]]:
    contrib = hit.get("contributing_segments") or []
    out: list[dict[str, Any]] = []
    for item in contrib:
        cid = str(item.get("segment_id") or "")
        pair = rows.get((asset.id, cid))
        if pair is None or pair[1].asset_version_id != seg.asset_version_id:
            continue
        cseg = pair[1]
        out.append(
            {
                "type": str(item.get("modality") or "visual"),
                "segment_id": cseg.id,
                "segment_kind": cseg.kind,
                "start_ms": cseg.start_ms,
                "end_ms": cseg.end_ms,
                "indexing_mode": mode,
            }
        )
    if out:
        return out
    return [
        {
            "type": hit.get("matched_modality") or "visual",
            "segment_id": seg.id,
            "segment_kind": seg.kind,
            "start_ms": seg.start_ms,
            "end_ms": seg.end_ms,
            "indexing_mode": mode,
        }
    ]


def _build_hit_item(
    store: ObjectStore,
    asset: Asset,
    seg: Segment,
    hit: dict[str, Any],
    rank: int,
    rows: dict[tuple[str, str], tuple[Asset, Segment]],
) -> dict[str, Any]:
    mode = "whole_clip" if asset.kind == "video" else ("audio" if asset.kind == "audio" else "image")
    mod = hit.get("matched_modality")
    s_ms, e_ms, bbox = resolve_hit_or_seg_bounds(seg, hit)
    s_attrs = {
        "segment_id": seg.id,
        "segment_kind": seg.kind,
        "unit_key": seg.unit_key,
        "bbox": bbox,
        "start_ms": s_ms,
        "end_ms": e_ms,
        "asset_version_id": seg.asset_version_id,
        "generation": seg.generation,
    }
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
        "evidence": _build_evidence_list(asset, seg, hit, mode, rows),
    }


def _expand_provenance_hits(fused: list[dict[str, Any]]) -> list[dict[str, Any]]:
    expanded = list(fused)
    for hit in fused:
        aid = str(hit.get("asset_id") or "")
        for item in hit.get("contributing_segments") or ():
            if aid and (cid := str(item.get("segment_id") or "")):
                expanded.append({"asset_id": aid, "segment_id": cid})
    return expanded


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
    rows = resolve_segments(db, workspace_id, generation, _expand_provenance_hits(fused))
    out: list[dict[str, Any]] = []
    for hit in fused:
        key = (str(hit.get("asset_id") or ""), str(hit.get("segment_id") or ""))
        if key in rows:
            asset, seg = rows[key]
            out.append(_build_hit_item(store, asset, seg, hit, len(out) + 1, rows))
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
    moments: MomentResult,
    deg: tuple[bool, str | None, set[str]],
    timings: tuple[float, float],
) -> dict[str, Any]:
    """Hydrate authorized hits, persist SearchRun audit record, and log summary."""
    res = hydrate_search_results(db, store, fused, workspace_id=sq.workspace_id, generation=gen)
    run = record_search_run(
        db, sq.workspace_id, gen, sq.query_vi or "image_query", rt.lock_spec.config_hash(), res, timings[1], b.cache_hit
    )
    out = build_search_response(
        run.id,
        gen,
        plan.intent,
        *deg,
        res,
        b.dense_hits,
        b.bm25_ranked,
        timings[1],
        timings[0] - moments.rerank_ms,
        moments.rerank_ms,
        routing_uncertainty=getattr(plan, "uncertainty_note", None),
    )
    out["moments"] = moments.moments
    logger.info("search_done gen=%s intent=%s deg=%s ms=%.1f", gen, plan.intent, out["degraded"], timings[1])
    return out
