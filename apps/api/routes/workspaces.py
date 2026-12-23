"""Workspace creation and listing with server-side membership enforcement."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from apps.api.db import Membership, Workspace, get_db
from apps.api.schemas import WorkspaceCreate, WorkspaceOut
from apps.api.services.auth import Principal, get_current_principal, list_user_workspaces

router = APIRouter(prefix="/v1/workspaces", tags=["workspaces"])


@router.post("", response_model=WorkspaceOut, status_code=status.HTTP_201_CREATED)
def create_workspace(
    body: WorkspaceCreate,
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> WorkspaceOut:
    ws = Workspace(name=body.name, quota_bytes=body.quota_bytes)
    db.add(ws)
    db.flush()
    mem = Membership(workspace_id=ws.id, user_id=principal.user_id, role="owner")
    db.add(mem)
    db.commit()
    return WorkspaceOut(
        id=ws.id,
        name=ws.name,
        quota_bytes=ws.quota_bytes,
        role=mem.role,
        created_at=ws.created_at.isoformat(),
    )


@router.get("", response_model=list[WorkspaceOut])
def list_workspaces(
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> list[WorkspaceOut]:
    return [WorkspaceOut(**row) for row in list_user_workspaces(db, principal.user_id)]
