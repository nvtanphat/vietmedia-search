"""Resolve active indexed evidence against SQL before using vector or lexical hits."""

from typing import Any

from sqlalchemy import Select, select
from sqlalchemy.orm import Session

from apps.api.db import Asset, EmbeddingRef, Segment
from apps.api.services.asset_views import latest_version_id


def live_segments(workspace_id: str, generation: str) -> Select[tuple[Asset, Segment]]:
    return (
        select(Asset, Segment)
        .select_from(Asset)
        .join(Segment, Segment.asset_version_id == latest_version_id(Asset.id))
        .where(
            Asset.workspace_id == workspace_id,
            Asset.deleted_at.is_(None),
            Asset.status == "READY",
            Asset.active_generation == generation,
            Segment.generation == generation,
        )
    )


def resolve_segments(
    db: Session, workspace_id: str, generation: str, hits: list[dict[str, Any]]
) -> dict[tuple[str, str], tuple[Asset, Segment]]:
    ids = [h["segment_id"] for h in hits if h.get("segment_id")]
    stmt = live_segments(workspace_id, generation).where(Segment.id.in_(ids))
    return {(a.id, s.id): (a, s) for a, s in db.execute(stmt)}


def matches_point(point: dict[str, Any], asset: Asset, seg: Segment, point_id: str | None) -> bool:
    payload = point.get("payload") or {}
    if not point_id or point.get("point_id") != point_id or payload.get("asset_id") != asset.id:
        return False
    expected = {
        "workspace_id": asset.workspace_id,
        "asset_version_id": seg.asset_version_id,
        "generation": seg.generation,
        "kind": asset.kind,
        "segment_kind": seg.kind,
        "start_ms": seg.start_ms,
        "end_ms": seg.end_ms,
    }
    return payload.get("segment_id") == seg.id and all(payload.get(k) == v for k, v in expected.items())


def filter_authorized_hits_by_vector(
    db: Session, hits: list[dict[str, Any]], workspace_id: str, generation: str, vector_name: str
) -> list[dict[str, Any]]:
    """Check point ownership and discard stale or misattributed ANN hits before fusion."""
    ids = [(h.get("payload") or {}).get("segment_id") for h in hits]
    if not ids:
        return []
    stmt = (
        live_segments(workspace_id, generation)
        .add_columns(EmbeddingRef.point_id)
        .join(EmbeddingRef, EmbeddingRef.segment_id == Segment.id)
        .where(Segment.id.in_(ids), EmbeddingRef.generation == generation, EmbeddingRef.vector_name == vector_name)
    )
    refs = {s.id: (a, s, pid) for a, s, pid in db.execute(stmt)}
    return [h for h, sid in zip(hits, ids, strict=True) if sid in refs and matches_point(h, *refs[sid])]


EvidenceKey = tuple[str, str, int | None, int | None]


def evidence_key(hit: dict[str, Any]) -> EvidenceKey:
    """A clip can supply several disjoint moments using the same covering segment."""
    return (str(hit.get("asset_id") or ""), str(hit.get("segment_id") or ""), hit.get("start_ms"), hit.get("end_ms"))
