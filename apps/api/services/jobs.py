"""Reusable DB-backed job lifecycle with fencing tokens, outbox dispatch, lease recovery, and full purge."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from threading import Event, Thread

from sqlalchemy import or_, select, update
from sqlalchemy.orm import Session

from apps.api.db import Asset, Job, OutboxEvent
from apps.api.services.job_ops import (
    ACTIVE_JOB_STATES,
    cancel_active_asset_jobs,
    dispatch_outbox_batch,
    purge_asset_data,
)

__all__ = [
    "ACTIVE_JOB_STATES",
    "JobSupersededError",
    "LeaseHeartbeat",
    "assert_job_fence_and_asset_live",
    "cancel_active_asset_jobs",
    "claim_job_atomic",
    "complete_job_fenced",
    "dispatch_outbox_batch",
    "fail_job_fenced",
    "make_owner_token",
    "purge_asset_data",
    "recover_expired_job_leases",
    "renew_job_lease",
]


class JobSupersededError(RuntimeError):
    """Raised when an in-flight worker loses its lease fence or its asset was deleted."""


def make_owner_token(job_id: str | None, fence_attempt: int | None) -> str | None:
    """Build a globally unique vector ownership token across retries and distinct reindex jobs."""
    if job_id is not None and fence_attempt is not None:
        return f"{job_id}:{fence_attempt}"
    return f"f{fence_attempt}" if fence_attempt is not None else None


def claim_job_atomic(db: Session, job_id: str, *, lease_seconds: int, now: datetime | None = None) -> int | None:
    """Atomically claim a job via UPDATE ... RETURNING and return its exact fencing token."""
    ts = now or datetime.now(UTC)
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
            lease_until=ts + timedelta(seconds=lease_seconds),
            updated_at=ts,
        )
        .returning(Job.attempt)
    )
    claimed_attempt = db.execute(stmt.execution_options(synchronize_session=False)).scalar_one_or_none()
    db.commit()
    return int(claimed_attempt) if claimed_attempt is not None else None


def renew_job_lease(
    db: Session, job_id: str, *, fence_attempt: int, lease_seconds: int, now: datetime | None = None
) -> bool:
    """Extend lease_until only while this worker still owns the active fencing token."""
    ts = now or datetime.now(UTC)
    res = db.execute(
        update(Job)
        .where(Job.id == job_id, Job.attempt == fence_attempt, Job.state.in_(ACTIVE_JOB_STATES))
        .values(lease_until=ts + timedelta(seconds=lease_seconds), updated_at=ts)
        .execution_options(synchronize_session=False)
    )
    db.commit()
    return (res.rowcount or 0) == 1


class LeaseHeartbeat:
    """Background daemon renewing a claimed job's lease until ingestion exits."""

    def __init__(self, session_factory: Callable[[], Session], job_id: str, fence_attempt: int, lease_seconds: int):
        self._factory = session_factory
        self._job_id = job_id
        self._fence = fence_attempt
        self._lease_s = max(30, int(lease_seconds))
        self._interval_s = max(10.0, self._lease_s / 3.0)
        self._stop = Event()
        self._thread: Thread | None = None

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            sess = self._factory()
            try:
                if not renew_job_lease(sess, self._job_id, fence_attempt=self._fence, lease_seconds=self._lease_s):
                    return
            except Exception:
                sess.rollback()
            finally:
                sess.close()

    def __enter__(self) -> LeaseHeartbeat:
        self._thread = Thread(target=self._run, name=f"vms-lease-{self._job_id[:8]}", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def complete_job_fenced(
    db: Session, job_id: str, *, fence_attempt: int, stage: str = "READY", now: datetime | None = None
) -> bool:
    """Mark a job READY only if this worker still holds the exact fencing token and active state."""
    ts = now or datetime.now(UTC)
    res = db.execute(
        update(Job)
        .where(Job.id == job_id, Job.attempt == fence_attempt, Job.state.in_(ACTIVE_JOB_STATES))
        .values(state="READY", stage=stage, progress_pct=100, lease_until=None, last_error=None, updated_at=ts)
        .execution_options(synchronize_session=False)
    )
    db.commit()
    return (res.rowcount or 0) == 1


def fail_job_fenced(
    db: Session, job_id: str, *, fence_attempt: int, error: str, terminal: bool, now: datetime | None = None
) -> bool:
    """Record job failure ONLY if this worker still holds the active fence."""
    ts = now or datetime.now(UTC)
    state = "FAILED_TERMINAL" if terminal else "FAILED_RETRYABLE"
    res = db.execute(
        update(Job)
        .where(Job.id == job_id, Job.attempt == fence_attempt, Job.state.in_(ACTIVE_JOB_STATES))
        .values(
            state=state, stage=state, retryable=not terminal, lease_until=None, last_error=error[:1000], updated_at=ts
        )
        .execution_options(synchronize_session=False)
    )
    db.commit()
    return (res.rowcount or 0) == 1


def assert_job_fence_and_asset_live(
    db: Session, *, asset_id: str, job_id: str | None, fence_attempt: int | None
) -> None:
    """Verify the asset has not been deleted and the caller still owns the job's fencing token."""
    if db.scalar(select(Asset.deleted_at).where(Asset.id == asset_id)) is not None:
        raise JobSupersededError(f"Asset {asset_id} was deleted while indexing")
    if db.scalar(select(Asset.id).where(Asset.id == asset_id)) is None:
        raise JobSupersededError(f"Asset {asset_id} no longer exists")
    if job_id is not None and fence_attempt is not None:
        row = db.execute(select(Job.state, Job.attempt).where(Job.id == job_id)).first()
        if row is None or int(row.attempt) != fence_attempt or row.state not in ACTIVE_JOB_STATES:
            raise JobSupersededError(f"Job {job_id} superseded (expected attempt={fence_attempt}, got={row})")


def _update_expired_job_row(
    db: Session, job_id: str, ts: datetime, *, state: str, stage: str, retryable: bool, last_error: str
) -> int:
    res = db.execute(
        update(Job)
        .where(Job.id == job_id, Job.state.in_(ACTIVE_JOB_STATES), Job.lease_until < ts)
        .values(state=state, stage=stage, retryable=retryable, lease_until=None, last_error=last_error, updated_at=ts)
        .execution_options(synchronize_session=False)
    )
    return int(res.rowcount or 0)


def _recover_single_expired_job(db: Session, job: Job, max_attempts: int, ts: datetime) -> str:
    if job.attempt >= max_attempts:
        cnt = _update_expired_job_row(
            db,
            job.id,
            ts,
            state="FAILED_TERMINAL",
            stage="FAILED_TERMINAL",
            retryable=False,
            last_error="lease_expired_max_attempts",
        )
        return "terminated" if cnt == 1 else "none"
    cnt = _update_expired_job_row(
        db,
        job.id,
        ts,
        state="FAILED_RETRYABLE",
        stage="LEASE_EXPIRED",
        retryable=True,
        last_error="lease_expired_requeued",
    )
    if cnt != 1:
        return "none"
    db.add(
        OutboxEvent(
            event_type="asset.delete" if job.job_type == "delete" else "asset.reindex",
            payload={
                "job_id": job.id,
                "workspace_id": job.workspace_id,
                "asset_id": job.asset_id,
                "generation": job.generation,
            },
        )
    )
    return "requeued"


def recover_expired_job_leases(db: Session, *, max_attempts: int, now: datetime | None = None) -> dict[str, int]:
    """Requeue expired in-flight jobs (or mark terminal after max_attempts) via durable outbox."""
    ts = now or datetime.now(UTC)
    expired = list(
        db.scalars(
            select(Job).where(Job.state.in_(ACTIVE_JOB_STATES), Job.lease_until.is_not(None), Job.lease_until < ts)
        )
    )
    counts = {"requeued": 0, "terminated": 0}
    for job in expired:
        outcome = _recover_single_expired_job(db, job, max_attempts, ts)
        if outcome in counts:
            counts[outcome] += 1
    db.commit()
    return counts
