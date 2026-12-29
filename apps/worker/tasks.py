"""Thin Celery task wrappers delegating fenced lifecycle logic to apps.api.services.jobs."""

from __future__ import annotations

import logging
from typing import Any

from apps.api.config import get_settings
from apps.api.db import Asset, AssetVersion, Job, get_session_factory
from apps.api.services.indexing import preprocess_and_index_asset
from apps.api.services.jobs import (
    JobSupersededError,
    LeaseHeartbeat,
    claim_job_atomic,
    complete_job_fenced,
    dispatch_outbox_batch,
    fail_job_fenced,
    purge_asset_data,
    recover_expired_job_leases,
)
from apps.api.storage import ObjectStore, QdrantStore
from apps.worker.celery_app import celery_app
from src.vietmedia.serving.client import build_runtime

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


@celery_app.task(name="apps.worker.tasks.dispatch_outbox_task")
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


@celery_app.task(name="apps.worker.tasks.recover_expired_leases_task")
def recover_expired_leases_task() -> dict[str, int]:
    settings = get_settings()
    session = get_session_factory()()
    try:
        return recover_expired_job_leases(session, max_attempts=settings.job_max_attempts)
    finally:
        session.close()


def _mark_ingest_terminal_failure(session: Any, job_id: str, fence: int, error: str) -> dict[str, str]:
    session.rollback()
    if fail_job_fenced(session, job_id, fence_attempt=fence, error=error, terminal=True):
        job = session.get(Job, job_id)
        asset = session.get(Asset, job.asset_id) if job is not None else None
        if asset is not None and asset.deleted_at is None:
            asset.status = "FAILED_TERMINAL"
            session.commit()
    return {"status": "FAILED_TERMINAL", "error": error}


def _execute_claimed_ingest(session: Any, settings: Any, job: Job, fence: int) -> dict[str, Any]:
    session.refresh(job)
    asset = session.get(Asset, job.asset_id)
    version = session.get(AssetVersion, job.asset_version_id) if job.asset_version_id else None
    if asset is None or version is None or asset.deleted_at is not None:
        session.rollback()
        fail_job_fenced(session, job.id, fence_attempt=fence, error="asset_missing_or_deleted", terminal=True)
        return {"status": "cancelled", "job_id": job.id}
    asset.status = "PREPROCESSING"
    session.commit()
    with LeaseHeartbeat(get_session_factory(), job.id, fence, settings.job_lease_seconds):
        result = preprocess_and_index_asset(
            session,
            ObjectStore(settings),
            QdrantStore(settings),
            _get_runtime(),
            asset=asset,
            version=version,
            generation=job.generation,
            settings=settings,
            job_id=job.id,
            fence_attempt=fence,
        )
    return {"status": "READY", "job_id": job.id, **result}


@celery_app.task(
    name="apps.worker.tasks.ingest_asset_task",
    bind=True,
    autoretry_for=(OSError, RuntimeError, TimeoutError),
    retry_backoff=True,
    retry_jitter=True,
    max_retries=3,
)
def ingest_asset_task(self: Any, job_id: str) -> dict[str, Any]:
    """Idempotent ingest/reindex task using monotonic fencing tokens + tombstone compensation."""
    settings, session, fence = get_settings(), get_session_factory()(), None
    try:
        job = session.get(Job, job_id)
        if job is None:
            return {"status": "missing_job", "job_id": job_id}
        if job.state == "READY":
            return {"status": "already_ready", "job_id": job_id}
        fence = claim_job_atomic(session, job_id, lease_seconds=settings.job_lease_seconds)
        if fence is None:
            return {"status": "already_claimed_or_terminal", "job_id": job_id}
        return _execute_claimed_ingest(session, settings, job, fence)
    except JobSupersededError as exc:
        logger.info("ingest_superseded job_id=%s fence=%s reason=%s", job_id, fence, exc)
        return {"status": "superseded_or_deleted", "job_id": job_id, "reason": str(exc)}
    except ValueError as exc:
        return (
            _mark_ingest_terminal_failure(session, job_id, fence, str(exc))
            if fence is not None
            else {"status": "FAILED_TERMINAL", "error": str(exc)}
        )
    except Exception as exc:
        session.rollback()
        if fence is not None:
            fail_job_fenced(
                session, job_id, fence_attempt=fence, error=str(exc), terminal=self.request.retries >= self.max_retries
            )
        raise
    finally:
        session.close()


@celery_app.task(
    name="apps.worker.tasks.delete_asset_purge_task",
    bind=True,
    autoretry_for=(OSError, RuntimeError),
    retry_backoff=True,
    retry_jitter=True,
    max_retries=5,
)
def delete_asset_purge_task(self: Any, job_id: str) -> dict[str, Any]:
    """Purge Qdrant vectors across all generations, MinIO objects, and derived rows after tombstone."""
    settings = get_settings()
    session = get_session_factory()()
    fence: int | None = None
    try:
        job = session.get(Job, job_id)
        if job is None:
            return {"status": "missing_job"}
        if job.state == "READY":
            return {"status": "already_deleted"}
        fence = claim_job_atomic(session, job_id, lease_seconds=settings.job_lease_seconds)
        if fence is None:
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
        complete_job_fenced(session, job_id, fence_attempt=fence, stage="DELETED")
        return {"status": "DELETED", **summary}
    except Exception as exc:
        session.rollback()
        if fence is not None:
            terminal = self.request.retries >= self.max_retries
            fail_job_fenced(session, job_id, fence_attempt=fence, error=str(exc), terminal=terminal)
        raise
    finally:
        session.close()
