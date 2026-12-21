"""Thin Celery task wrappers delegating lifecycle logic to backend.services.jobs."""
from __future__ import annotations

import logging
from typing import Any

from backend.config import get_settings
from backend.db import Asset, AssetVersion, Job, get_session_factory
from backend.services.ai_client import build_runtime
from backend.services.indexing import preprocess_and_index_asset
from backend.services.jobs import (
    claim_job_atomic,
    dispatch_outbox_batch,
    purge_asset_data,
    recover_expired_job_leases,
)
from backend.storage import ObjectStore, QdrantStore
from backend.workers.celery_app import celery_app

logger = logging.getLogger(__name__)
_RUNTIME: Any = None


def _get_runtime() -> Any:
    global _RUNTIME
    if _RUNTIME is None:
        _RUNTIME = build_runtime(get_settings())
    return _RUNTIME


def _publish_celery_event(event_type: str, payload: dict[str, Any]) -> None:
    if event_type in ("asset.ingest", "asset.reindex"):
        ingest_asset_task.delay(payload["job_id"])
    elif event_type == "asset.delete":
        delete_asset_purge_task.delay(payload["job_id"])
    else:
        logger.warning("Skipping unknown outbox event_type=%s", event_type)


@celery_app.task(name="backend.workers.tasks.dispatch_outbox_task")
def dispatch_outbox_task(batch_size: int = 50) -> int:
    settings = get_settings()
    session = get_session_factory()()
    try:
        return dispatch_outbox_batch(
            session,
            batch_size=batch_size,
            lock_seconds=settings.outbox_lock_seconds,
            publisher=_publish_celery_event,
        )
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

        result = preprocess_and_index_asset(
            session,
            ObjectStore(settings),
            QdrantStore(settings),
            _get_runtime(),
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
