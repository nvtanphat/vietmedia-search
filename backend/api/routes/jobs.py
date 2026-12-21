"""Job status polling and safe retry endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.api.schemas import JobOut
from backend.db import Job, OutboxEvent, get_db
from backend.services.auth import Principal, get_current_principal, require_workspace_role

router = APIRouter(prefix="/v1/jobs", tags=["jobs"])


def _to_out(job: Job) -> JobOut:
    return JobOut(
        id=job.id,
        workspace_id=job.workspace_id,
        asset_id=job.asset_id,
        generation=job.generation,
        job_type=job.job_type,
        state=job.state,
        stage=job.stage,
        progress_pct=job.progress_pct,
        attempt=job.attempt,
        retryable=job.retryable,
        last_error=job.last_error,
        updated_at=job.updated_at.isoformat(),
    )


@router.get("/{job_id}", response_model=JobOut)
def get_job(
    job_id: str,
    workspace_id: str = Query(...),
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> JobOut:
    require_workspace_role(db, principal, workspace_id, min_role="viewer")
    job = db.get(Job, job_id)
    if job is None or job.workspace_id != workspace_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="job_not_found")
    return _to_out(job)


@router.post("/{job_id}/retry", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
def retry_job(
    job_id: str,
    workspace_id: str = Query(...),
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> JobOut:
    require_workspace_role(db, principal, workspace_id, min_role="editor")
    job = db.get(Job, job_id)
    if job is None or job.workspace_id != workspace_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="job_not_found")
    if not job.retryable or job.state not in ("FAILED_RETRYABLE", "FAILED_TERMINAL"):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"job_not_retryable:{job.state}")
    job.state = "QUEUED"
    job.stage = "QUEUED"
    job.last_error = None
    event_type = "asset.delete" if job.job_type == "delete" else "asset.reindex"
    db.add(OutboxEvent(event_type=event_type, payload={"job_id": job.id, "workspace_id": workspace_id, "asset_id": job.asset_id, "generation": job.generation}))
    db.commit()
    return _to_out(job)
