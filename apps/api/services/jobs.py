"""Reusable DB-backed job lifecycle with fencing tokens, outbox dispatch, lease recovery, and full purge."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import delete, or_, select, update
from sqlalchemy.orm import Session

from apps.api.db import (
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


class JobSupersededError(RuntimeError):
    """Raised when an in-flight worker loses its lease fence or its asset was deleted."""


def make_owner_token(job_id: str | None, fence_attempt: int | None) -> str | None:
    """Build a globally unique vector ownership token across BOTH retries and distinct reindex jobs.

    `Job.attempt` resets to 1 on every new Job row, so scoping Qdrant point IDs by attempt alone
    allows a new `reindex` job (attempt=1) to collide with a prior `ingest` job (attempt=1).
    """
    if job_id is not None and fence_attempt is not None:
        return f"{job_id}:{fence_attempt}"
    if fence_attempt is not None:
        return f"f{fence_attempt}"
    return None


def claim_job_atomic(db: Session, job_id: str, *, lease_seconds: int, now: datetime | None = None) -> int | None:
    """Atomically claim a job via UPDATE ... RETURNING and return its exact fencing token.

    Single atomic round-trip safe across concurrent workers on PostgreSQL and SQLite 3.35+.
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
        .returning(Job.attempt)
    )
    claimed_attempt = db.execute(stmt.execution_options(synchronize_session=False)).scalar_one_or_none()
    db.commit()
    return int(claimed_attempt) if claimed_attempt is not None else None


def complete_job_fenced(
    db: Session,
    job_id: str,
    *,
    fence_attempt: int,
    stage: str = "READY",
    now: datetime | None = None,
) -> bool:
    """Mark a job READY only if this worker still holds the exact fencing token and active state."""
    ts = now or datetime.now(timezone.utc)
    res = db.execute(
        update(Job)
        .where(
            Job.id == job_id,
            Job.attempt == fence_attempt,
            Job.state.in_(ACTIVE_JOB_STATES),
        )
        .values(
            state="READY",
            stage=stage,
            progress_pct=100,
            lease_until=None,
            last_error=None,
            updated_at=ts,
        )
        .execution_options(synchronize_session=False)
    )
    db.commit()
    return (res.rowcount or 0) == 1


def fail_job_fenced(
    db: Session,
    job_id: str,
    *,
    fence_attempt: int,
    error: str,
    terminal: bool,
    now: datetime | None = None,
) -> bool:
    """Record job failure ONLY if this worker still holds the active fence (never clobbers newer attempts)."""
    ts = now or datetime.now(timezone.utc)
    res = db.execute(
        update(Job)
        .where(
            Job.id == job_id,
            Job.attempt == fence_attempt,
            Job.state.in_(ACTIVE_JOB_STATES),
        )
        .values(
            state="FAILED_TERMINAL" if terminal else "FAILED_RETRYABLE",
            stage="FAILED_TERMINAL" if terminal else "FAILED_RETRYABLE",
            retryable=not terminal,
            lease_until=None,
            last_error=error[:1000],
            updated_at=ts,
        )
        .execution_options(synchronize_session=False)
    )
    db.commit()
    return (res.rowcount or 0) == 1


def cancel_active_asset_jobs(db: Session, asset_id: str, *, reason: str = "asset_deleted") -> int:
    """Immediately fence out any in-flight ingest/reindex jobs for a tombstoned asset."""
    ts = datetime.now(timezone.utc)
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
            updated_at=ts,
        )
        .execution_options(synchronize_session=False)
    )
    return int(res.rowcount or 0)


def assert_job_fence_and_asset_live(
    db: Session,
    *,
    asset_id: str,
    job_id: str | None,
    fence_attempt: int | None,
) -> None:
    """Verify the asset has not been deleted and the caller still owns the job's fencing token."""
    asset = db.scalar(select(Asset.deleted_at).where(Asset.id == asset_id))
    if asset is not None:
        raise JobSupersededError(f"Asset {asset_id} was deleted while indexing")
    exists = db.scalar(select(Asset.id).where(Asset.id == asset_id))
    if exists is None:
        raise JobSupersededError(f"Asset {asset_id} no longer exists")
    if job_id is not None and fence_attempt is not None:
        row = db.execute(select(Job.state, Job.attempt).where(Job.id == job_id)).first()
        if row is None or int(row.attempt) != fence_attempt or row.state not in ACTIVE_JOB_STATES:
            raise JobSupersededError(
                f"Job {job_id} superseded (expected attempt={fence_attempt}, got={row})"
            )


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
    """Fence out active ingest jobs, purge Qdrant vectors across ALL generations, MinIO, and DB rows."""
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
