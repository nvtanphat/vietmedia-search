"""Outbox batch dispatch and multi-generation asset purge operations."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete, or_, select, update
from sqlalchemy.orm import Session

from apps.api.db import Artifact, Asset, AssetVersion, EmbeddingRef, Job, OutboxEvent, Segment

logger = logging.getLogger(__name__)
ACTIVE_JOB_STATES = ("PREPROCESSING", "EMBEDDING", "INDEXING")


def cancel_active_asset_jobs(db: Session, asset_id: str, *, reason: str = "asset_deleted") -> int:
    """Immediately fence out any in-flight ingest/reindex jobs for a tombstoned asset."""
    res = db.execute(
        update(Job)
        .where(
            Job.asset_id == asset_id,
            Job.job_type.in_(("ingest", "reindex")),
            Job.state.in_(("QUEUED", "FAILED_RETRYABLE", *ACTIVE_JOB_STATES)),
        )
        .values(
            state="CANCELLED",
            stage="CANCELLED",
            retryable=False,
            lease_until=None,
            last_error=reason,
            updated_at=datetime.now(UTC),
        )
        .execution_options(synchronize_session=False)
    )
    return int(res.rowcount or 0)


def dispatch_outbox_batch(
    db: Session,
    *,
    batch_size: int = 50,
    lock_seconds: int = 60,
    publisher: Any = None,
    now: datetime | None = None,
) -> int:
    """Atomically claim and publish unpublished outbox rows one by one."""
    ts = now or datetime.now(UTC)
    lock_until = ts + timedelta(seconds=lock_seconds)
    sel = (
        select(OutboxEvent.id)
        .where(
            OutboxEvent.published_at.is_(None),
            or_(OutboxEvent.locked_until.is_(None), OutboxEvent.locked_until < ts),
        )
        .order_by(OutboxEvent.created_at.asc())
        .limit(batch_size)
    )
    published = 0
    for ev_id in list(db.scalars(sel)):
        claim = db.execute(
            update(OutboxEvent)
            .where(
                OutboxEvent.id == ev_id,
                OutboxEvent.published_at.is_(None),
                or_(OutboxEvent.locked_until.is_(None), OutboxEvent.locked_until < ts),
            )
            .values(locked_until=lock_until, dispatch_attempts=OutboxEvent.dispatch_attempts + 1)
            .execution_options(synchronize_session=False)
        )
        db.commit()
        if (claim.rowcount or 0) != 1:
            continue
        ev = db.get(OutboxEvent, ev_id)
        if ev is None:
            continue
        try:
            if publisher is None:
                raise ValueError("Outbox publisher callable is required")
            publisher(ev.event_type, ev.payload)
            ev.published_at, ev.locked_until, ev.last_error = ts, None, None
            db.commit()
            published += 1
        except Exception as exc:
            ev.locked_until = None
            ev.last_error = str(exc)[:500]
            db.commit()
            logger.warning("outbox_publish_failed id=%s err=%s", ev_id, exc)
    return published


def purge_asset_data(
    db: Session,
    store: Any,
    qdrant: Any,
    *,
    workspace_id: str,
    asset_id: str,
    fallback_generation: str,
) -> dict[str, Any]:
    """Fence out active ingest jobs, purge Qdrant vectors across all generations, MinIO, and DB rows."""
    cancel_active_asset_jobs(db, asset_id, reason="asset_deleted")
    db.commit()
    ver_ids = list(db.scalars(select(AssetVersion.id).where(AssetVersion.asset_id == asset_id)))
    generations = {fallback_generation}
    seg_ids: list[str] = []
    if ver_ids:
        seg_rows = db.execute(select(Segment.id, Segment.generation).where(Segment.asset_version_id.in_(ver_ids))).all()
        seg_ids = [sid for sid, _ in seg_rows]
        generations.update(gen for _, gen in seg_rows if gen)
        if seg_ids:
            ref_gens = db.scalars(select(EmbeddingRef.generation).where(EmbeddingRef.segment_id.in_(seg_ids)))
            generations.update(g for g in ref_gens if g)
    for gen in sorted(generations):
        qdrant.delete_asset_points(generation=gen, workspace_id=workspace_id, asset_id=asset_id)
    removed = store.delete_prefix(f"workspaces/{workspace_id}/{asset_id}/")
    if seg_ids:
        db.execute(delete(EmbeddingRef).where(EmbeddingRef.segment_id.in_(seg_ids)))
        db.execute(delete(Artifact).where(Artifact.segment_id.in_(seg_ids)))
        db.execute(delete(Segment).where(Segment.id.in_(seg_ids)))
    asset = db.get(Asset, asset_id)
    if asset is not None:
        asset.status = "DELETED"
    db.commit()
    return {"objects_removed": removed, "generations_purged": sorted(generations), "segments_removed": len(seg_ids)}
