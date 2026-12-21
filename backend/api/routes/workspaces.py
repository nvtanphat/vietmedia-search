"""Workspace creation and listing with server-side membership enforcement."""
from __future__ import annotations

from fastapi import APIRouter, Depends, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.schemas import WorkspaceCreate, WorkspaceOut
from backend.db import Membership, Workspace, get_db
from backend.services.auth import Principal, get_current_principal

router = APIRouter(prefix="/v1/workspaces", tags=["workspaces"])


@router.post("", response_model=WorkspaceOut, status_code=status.HTTP_201_CREATED)
def create_workspace(
    body: WorkspaceCreate,
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> WorkspaceOut:
    ws = Workspace(name=body.name.strip(), quota_bytes=body.quota_bytes)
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
    rows = db.execute(
        select(Workspace, Membership)
        .join(Membership, Membership.workspace_id == Workspace.id)
        .where(Membership.user_id == principal.user_id)
        .order_by(Workspace.created_at.desc())
    ).all()
    return [
        WorkspaceOut(
            id=ws.id,
            name=ws.name,
            quota_bytes=ws.quota_bytes,
            role=mem.role,
            created_at=ws.created_at.isoformat(),
        )
        for ws, mem in rows
    ]
