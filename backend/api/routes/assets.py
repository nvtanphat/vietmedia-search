"""Asset upload, finalize, listing, detail, reindex, and delete routes."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.schemas import JobOut, UploadIntentRequest, UploadIntentResponse
from backend.config import Settings, get_settings
from backend.db import Asset, get_db
from backend.services.assets import (
    complete_upload,
    create_upload_intent,
    request_delete,
    request_reindex,
    serialize_asset_detail,
)
from backend.services.auth import Principal, get_current_principal, require_workspace_role

router = APIRouter(prefix="/v1/assets", tags=["assets"])


def _job_out(job) -> JobOut:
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


@router.post("/uploads", response_model=UploadIntentResponse, status_code=status.HTTP_201_CREATED)
def upload_intent(
    body: UploadIntentRequest,
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    principal: Principal = Depends(get_current_principal),
) -> UploadIntentResponse:
    require_workspace_role(db, principal, body.workspace_id, min_role="editor")
    gen = request.app.state.runtime.active_generation if request.app.state.runtime else "uninitialized"
    data = create_upload_intent(
        db,
        request.app.state.store,
        settings,
        workspace_id=body.workspace_id,
        filename=body.filename,
        mime=body.mime,
        size_bytes=body.size_bytes,
        sha256=body.sha256,
        idempotency_key=body.idempotency_key,
        generation=gen,
    )
    return UploadIntentResponse(**data)


@router.post("/{asset_id}/complete", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
def finalize_upload(
    asset_id: str,
    request: Request,
    workspace_id: str = Query(...),
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> JobOut:
    require_workspace_role(db, principal, workspace_id, min_role="editor")
    gen = request.app.state.runtime.active_generation if request.app.state.runtime else "uninitialized"
    return _job_out(complete_upload(db, request.app.state.store, workspace_id=workspace_id, asset_id=asset_id, generation=gen))


@router.get("")
def list_assets(
    request: Request,
    workspace_id: str = Query(...),
    kind: str | None = Query(default=None, pattern="^(image|video)$"),
    asset_status: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> dict:
    require_workspace_role(db, principal, workspace_id, min_role="viewer")
    stmt = (
        select(Asset)
        .where(Asset.workspace_id == workspace_id, Asset.deleted_at.is_(None))
        .order_by(Asset.created_at.desc())
        .limit(limit)
    )
    if kind:
        stmt = stmt.where(Asset.kind == kind)
    if asset_status:
        stmt = stmt.where(Asset.status == asset_status)
    assets = list(db.scalars(stmt))
    return {"items": [serialize_asset_detail(db, request.app.state.store, a) for a in assets], "count": len(assets)}


@router.get("/{asset_id}")
def get_asset(
    asset_id: str,
    request: Request,
    workspace_id: str = Query(...),
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> dict:
    require_workspace_role(db, principal, workspace_id, min_role="viewer")
    asset = db.scalar(select(Asset).where(Asset.id == asset_id, Asset.workspace_id == workspace_id, Asset.deleted_at.is_(None)))
    if asset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="asset_not_found")
    return serialize_asset_detail(db, request.app.state.store, asset)


@router.post("/{asset_id}/reindex", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
def reindex_asset(
    asset_id: str,
    request: Request,
    workspace_id: str = Query(...),
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> JobOut:
    require_workspace_role(db, principal, workspace_id, min_role="editor")
    gen = request.app.state.runtime.active_generation if request.app.state.runtime else "uninitialized"
    return _job_out(request_reindex(db, workspace_id=workspace_id, asset_id=asset_id, generation=gen))


@router.delete("/{asset_id}", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED)
def delete_asset(
    asset_id: str,
    request: Request,
    workspace_id: str = Query(...),
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> JobOut:
    require_workspace_role(db, principal, workspace_id, min_role="editor")
    gen = request.app.state.runtime.active_generation if request.app.state.runtime else "uninitialized"
    return _job_out(request_delete(db, workspace_id=workspace_id, asset_id=asset_id, generation=gen))
