"""Reusable DB-backed job lifecycle with fencing tokens, outbox dispatch, lease recovery, and full purge."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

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
    "assert_job_fence_and_asset_live",
    "cancel_active_asset_jobs",
    "claim_job_atomic",
    "complete_job_fenced",
    "dispatch_outbox_batch",
    "fail_job_fenced",
    "make_owner_token",
    "purge_asset_data",
    "recover_expired_job_leases",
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


def recover_expired_job_leases(db: Session, *, max_attempts: int, now: datetime | None = None) -> dict[str, int]:
    """Requeue expired in-flight jobs (or mark terminal after max_attempts) via durable outbox."""
    ts = now or datetime.now(UTC)
    expired = list(
        db.scalars(
            select(Job).where(Job.state.in_(ACTIVE_JOB_STATES), Job.lease_until.is_not(None), Job.lease_until < ts)
        )
    )
    requeued = terminated = 0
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
            terminated += int((res.rowcount or 0) == 1)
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
