"""Idempotent Celery tasks: atomic outbox dispatch, atomic job claiming, lease recovery, and full purge."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import delete, or_, select, update
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.db import (
    Artifact,
    Asset,
    AssetVersion,
    EmbeddingRef,
    Job,
    OutboxEvent,
    Segment,
    get_session_factory,
)
from backend.services.ai_client import build_runtime
from backend.services.indexing import preprocess_and_index_asset
from backend.storage import ObjectStore, QdrantStore
from backend.workers.celery_app import celery_app

logger = logging.getLogger(__name__)
_RUNTIME: Any = None
_ACTIVE_JOB_STATES = ("PREPROCESSING", "EMBEDDING", "INDEXING")


def _get_runtime() -> Any:
    global _RUNTIME
    if _RUNTIME is None:
        _RUNTIME = build_runtime(get_settings())
    return _RUNTIME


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
                (Job.state.in_(_ACTIVE_JOB_STATES) & (Job.lease_until.is_(None) | (Job.lease_until < ts))),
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
                Job.state.in_(_ACTIVE_JOB_STATES),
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
                .where(Job.id == job.id, Job.state.in_(_ACTIVE_JOB_STATES), Job.lease_until < ts)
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
                .where(Job.id == job.id, Job.state.in_(_ACTIVE_JOB_STATES), Job.lease_until < ts)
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
            if publisher is not None:
                publisher(ev.event_type, ev.payload)
            elif ev.event_type in ("asset.ingest", "asset.reindex"):
                ingest_asset_task.delay(ev.payload["job_id"])
            elif ev.event_type == "asset.delete":
                delete_asset_purge_task.delay(ev.payload["job_id"])
            else:
                logger.warning("Skipping unknown outbox event_type=%s", ev.event_type)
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


@celery_app.task(name="backend.workers.tasks.dispatch_outbox_task")
def dispatch_outbox_task(batch_size: int = 50) -> int:
    settings = get_settings()
    session = get_session_factory()()
    try:
        return dispatch_outbox_batch(session, batch_size=batch_size, lock_seconds=settings.outbox_lock_seconds)
    finally:
        session.close()


@celery_app.task(name="backend.workers.tasks.recover_expired_leases_task")
def recover_expired_leases_task() -> dict[str, int]:
    settings = get_settings()
    session = get_session_factory()()
    try:
        return recover_expired_job_leases(session, max_attempts=settings.job_max_attempts)
    finally:
        session.close()


@celery_app.task(
    name="backend.workers.tasks.ingest_asset_task",
    bind=True,
    autoretry_for=(OSError, RuntimeError, TimeoutError),
    retry_backoff=True,
    retry_jitter=True,
    max_retries=3,
)
def ingest_asset_task(self, job_id: str) -> dict:
    """Idempotent ingest/reindex task using atomic claim + single-owner ai-service client."""
    settings = get_settings()
    session = get_session_factory()()
    try:
        job = session.get(Job, job_id)
        if job is None:
            return {"status": "missing_job", "job_id": job_id}
        if job.state == "READY":
            return {"status": "already_ready", "job_id": job_id}
        if not claim_job_atomic(session, job_id, lease_seconds=settings.job_lease_seconds):
            return {"status": "already_claimed_or_terminal", "job_id": job_id}

        session.refresh(job)
        asset = session.get(Asset, job.asset_id)
        version = session.get(AssetVersion, job.asset_version_id) if job.asset_version_id else None
        if asset is None or version is None or asset.deleted_at is not None:
            job.state = "CANCELLED"
            job.stage = "CANCELLED"
            job.lease_until = None
            session.commit()
            return {"status": "cancelled", "job_id": job_id}

        asset.status = "PREPROCESSING"
        session.commit()

        store = ObjectStore(settings)
        qdrant = QdrantStore(settings)
        runtime = _get_runtime()
        result = preprocess_and_index_asset(
            session,
            store,
            qdrant,
            runtime,
            asset=asset,
            version=version,
            generation=job.generation,
            settings=settings,
        )
        job.state = "READY"
        job.stage = "READY"
        job.progress_pct = 100
        job.lease_until = None
        job.last_error = None
        session.commit()
        return {"status": "READY", "job_id": job_id, **result}
    except ValueError as exc:
        session.rollback()
        job = session.get(Job, job_id)
        if job is not None:
            job.state = "FAILED_TERMINAL"
            job.stage = "FAILED_TERMINAL"
            job.retryable = False
            job.lease_until = None
            job.last_error = str(exc)[:1000]
            asset = session.get(Asset, job.asset_id)
            if asset is not None:
                asset.status = "FAILED_TERMINAL"
            session.commit()
        return {"status": "FAILED_TERMINAL", "error": str(exc)}
    except Exception as exc:
        session.rollback()
        job = session.get(Job, job_id)
        if job is not None:
            terminal = self.request.retries >= self.max_retries
            job.state = "FAILED_TERMINAL" if terminal else "FAILED_RETRYABLE"
            job.retryable = not terminal
            job.lease_until = None
            job.last_error = str(exc)[:1000]
            session.commit()
        raise
    finally:
        session.close()


def purge_asset_data(
    db: Session,
    store: ObjectStore,
    qdrant: QdrantStore,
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


@celery_app.task(
    name="backend.workers.tasks.delete_asset_purge_task",
    bind=True,
    autoretry_for=(OSError, RuntimeError),
    retry_backoff=True,
    retry_jitter=True,
    max_retries=5,
)
def delete_asset_purge_task(self, job_id: str) -> dict:
    """Purge Qdrant vectors across all generations, MinIO objects, and derived rows after tombstone."""
    settings = get_settings()
    session = get_session_factory()()
    try:
        job = session.get(Job, job_id)
        if job is None:
            return {"status": "missing_job"}
        if job.state == "READY":
            return {"status": "already_deleted"}
        if not claim_job_atomic(session, job_id, lease_seconds=settings.job_lease_seconds):
            return {"status": "already_claimed_or_terminal"}
        session.refresh(job)
        summary = purge_asset_data(
            session,
            ObjectStore(settings),
            QdrantStore(settings),
            workspace_id=job.workspace_id,
            asset_id=job.asset_id,
            fallback_generation=job.generation,
        )
        job.state = "READY"
        job.stage = "DELETED"
        job.progress_pct = 100
        job.lease_until = None
        session.commit()
        return {"status": "DELETED", **summary}
    finally:
        session.close()
