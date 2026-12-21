"""Reusable DB-backed job lifecycle, outbox dispatch, lease recovery, and full-asset purge."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import delete, or_, select, update
from sqlalchemy.orm import Session

from backend.db import (
    Artifact,
    Asset,
    AssetVersion,
    EmbeddingRef,
    Job,
    OutboxEvent,
    Segment,
)

logger = logging.getLogger(__name__)
ACTIVE_JOB_STATES = ("PREPROCESSING", "EMBEDDING", "INDEXING")


def claim_job_atomic(db: Session, job_id: str, *, lease_seconds: int, now: datetime | None = None) -> bool:
    """Atomically transition a job into PREPROCESSING if queued, retryable, or lease-expired.

    Safe across concurrent Celery workers on both PostgreSQL and SQLite.
    """
    ts = now or datetime.now(timezone.utc)
    lease_until = ts + timedelta(seconds=lease_seconds)
    stmt = (
        update(Job)
        .where(
            Job.id == job_id,
            or_(
                Job.state.in_(("QUEUED", "FAILED_RETRYABLE")),
                (Job.state.in_(ACTIVE_JOB_STATES) & (Job.lease_until.is_(None) | (Job.lease_until < ts))),
            ),
        )
        .values(
            state="PREPROCESSING",
            stage="PREPROCESSING",
            attempt=Job.attempt + 1,
            progress_pct=20,
            lease_until=lease_until,
            updated_at=ts,
        )
    )
    res = db.execute(stmt.execution_options(synchronize_session=False))
    db.commit()
    return (res.rowcount or 0) == 1


def recover_expired_job_leases(
    db: Session, *, max_attempts: int, now: datetime | None = None
) -> dict[str, int]:
    """Requeue expired in-flight jobs (or mark terminal after max_attempts) via durable outbox."""
    ts = now or datetime.now(timezone.utc)
    expired = list(
        db.scalars(
            select(Job).where(
                Job.state.in_(ACTIVE_JOB_STATES),
                Job.lease_until.is_not(None),
                Job.lease_until < ts,
            )
        )
    )
    requeued = 0
    terminated = 0
    for job in expired:
        if job.attempt >= max_attempts:
            res = db.execute(
                update(Job)
                .where(Job.id == job.id, Job.state.in_(ACTIVE_JOB_STATES), Job.lease_until < ts)
                .values(
                    state="FAILED_TERMINAL",
                    stage="FAILED_TERMINAL",
                    retryable=False,
                    lease_until=None,
                    last_error="lease_expired_max_attempts",
                    updated_at=ts,
                )
                .execution_options(synchronize_session=False)
            )
            if (res.rowcount or 0) == 1:
                terminated += 1
        else:
            res = db.execute(
                update(Job)
                .where(Job.id == job.id, Job.state.in_(ACTIVE_JOB_STATES), Job.lease_until < ts)
                .values(
                    state="FAILED_RETRYABLE",
                    stage="LEASE_EXPIRED",
                    retryable=True,
                    lease_until=None,
                    last_error="lease_expired_requeued",
                    updated_at=ts,
                )
                .execution_options(synchronize_session=False)
            )
            if (res.rowcount or 0) == 1:
                ev_type = "asset.delete" if job.job_type == "delete" else "asset.reindex"
                db.add(
                    OutboxEvent(
                        event_type=ev_type,
                        payload={
                            "job_id": job.id,
                            "workspace_id": job.workspace_id,
                            "asset_id": job.asset_id,
                            "generation": job.generation,
                        },
                    )
                )
                requeued += 1
    db.commit()
    return {"requeued": requeued, "terminated": terminated}


def dispatch_outbox_batch(
    db: Session,
    *,
    batch_size: int = 50,
    lock_seconds: int = 60,
    publisher: Any = None,
    now: datetime | None = None,
) -> int:
    """Atomically claim and publish unpublished outbox rows one by one."""
    ts = now or datetime.now(timezone.utc)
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
    candidate_ids = list(db.scalars(sel))
    published = 0
    for ev_id in candidate_ids:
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
            ev.published_at = ts
            ev.locked_until = None
            ev.last_error = None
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
    """Purge Qdrant vectors across ALL generations, MinIO prefix, and derived DB records."""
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

    prefix = f"workspaces/{workspace_id}/{asset_id}/"
    removed = store.delete_prefix(prefix)

    if seg_ids:
        db.execute(delete(EmbeddingRef).where(EmbeddingRef.segment_id.in_(seg_ids)))
        db.execute(delete(Artifact).where(Artifact.segment_id.in_(seg_ids)))
        db.execute(delete(Segment).where(Segment.id.in_(seg_ids)))

    asset = db.get(Asset, asset_id)
    if asset is not None:
        asset.status = "DELETED"
    db.commit()
    return {"objects_removed": removed, "generations_purged": sorted(generations), "segments_removed": len(seg_ids)}
