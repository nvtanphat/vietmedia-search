"""Idempotent Celery tasks: outbox dispatcher, media ingest/reindex, and deletion purge."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from backend.config import get_settings
from backend.db import Asset, AssetVersion, Job, OutboxEvent, get_session_factory
from backend.services.ai_runtime import AIRuntime
from backend.services.indexing import preprocess_and_index_asset
from backend.storage import ObjectStore, QdrantStore
from backend.workers.celery_app import celery_app

logger = logging.getLogger(__name__)
_RUNTIME: AIRuntime | None = None


def _get_runtime() -> AIRuntime:
    global _RUNTIME
    if _RUNTIME is None:
        _RUNTIME = AIRuntime(get_settings())
    return _RUNTIME


@celery_app.task(name="backend.workers.tasks.dispatch_outbox_task")
def dispatch_outbox_task(batch_size: int = 50) -> int:
    """Publish durable PostgreSQL outbox events to Celery queues."""
    session = get_session_factory()()
    published = 0
    try:
        events = list(
            session.scalars(
                select(OutboxEvent)
                .where(OutboxEvent.published_at.is_(None))
                .order_by(OutboxEvent.created_at.asc())
                .limit(batch_size)
            )
        )
        now = datetime.now(timezone.utc)
        for ev in events:
            if ev.event_type in ("asset.ingest", "asset.reindex"):
                ingest_asset_task.delay(ev.payload["job_id"])
            elif ev.event_type == "asset.delete":
                delete_asset_purge_task.delay(ev.payload["job_id"])
            else:
                logger.warning("Skipping unknown outbox event_type=%s", ev.event_type)
            ev.published_at = now
            published += 1
        session.commit()
        return published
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
    """Idempotent ingest/reindex task with lease tracking and deterministic Qdrant writes."""
    settings = get_settings()
    session = get_session_factory()()
    try:
        job = session.get(Job, job_id)
        if job is None:
            return {"status": "missing_job", "job_id": job_id}
        if job.state == "READY":
            return {"status": "already_ready", "job_id": job_id}

        asset = session.get(Asset, job.asset_id)
        version = session.get(AssetVersion, job.asset_version_id) if job.asset_version_id else None
        if asset is None or version is None or asset.deleted_at is not None:
            job.state = "CANCELLED"
            job.stage = "CANCELLED"
            session.commit()
            return {"status": "cancelled", "job_id": job_id}

        job.attempt += 1
        job.state = "PREPROCESSING"
        job.stage = "PREPROCESSING"
        job.progress_pct = 25
        job.lease_until = datetime.now(timezone.utc) + timedelta(seconds=settings.job_lease_seconds)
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
        )
        job.state = "READY"
        job.stage = "READY"
        job.progress_pct = 100
        job.last_error = None
        session.commit()
        return {"status": "READY", "job_id": job_id, **result}
    except ValueError as exc:
        # Permanent validation/integrity errors are never silently retried.
        session.rollback()
        job = session.get(Job, job_id)
        if job is not None:
            job.state = "FAILED_TERMINAL"
            job.stage = "FAILED_TERMINAL"
            job.retryable = False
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
            job.last_error = str(exc)[:1000]
            session.commit()
        raise
    finally:
        session.close()


@celery_app.task(
    name="backend.workers.tasks.delete_asset_purge_task",
    bind=True,
    autoretry_for=(OSError, RuntimeError),
    retry_backoff=True,
    retry_jitter=True,
    max_retries=5,
)
def delete_asset_purge_task(self, job_id: str) -> dict:
    """Purge Qdrant vectors and MinIO prefix after PostgreSQL tombstone."""
    settings = get_settings()
    session = get_session_factory()()
    try:
        job = session.get(Job, job_id)
        if job is None:
            return {"status": "missing_job"}
        asset = session.get(Asset, job.asset_id)
        if asset is None:
            job.state = "READY"
            session.commit()
            return {"status": "already_deleted"}

        qdrant = QdrantStore(settings)
        qdrant.delete_asset_points(generation=job.generation, workspace_id=job.workspace_id, asset_id=job.asset_id)
        store = ObjectStore(settings)
        prefix = f"workspaces/{job.workspace_id}/{job.asset_id}/"
        removed = store.delete_prefix(prefix)

        asset.status = "DELETED"
        job.state = "READY"
        job.stage = "DELETED"
        job.progress_pct = 100
        session.commit()
        return {"status": "DELETED", "objects_removed": removed}
    finally:
        session.close()
