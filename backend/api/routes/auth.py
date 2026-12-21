"""User registration, credential login, and session inspection endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.schemas import (
    AuthLoginRequest,
    AuthRegisterRequest,
    AuthTokenResponse,
    UserOut,
    WorkspaceOut,
)
from backend.config import Settings, get_settings
from backend.db import Membership, User, Workspace, get_db
from backend.services.auth import (
    Principal,
    get_current_principal,
    hash_password,
    issue_jwt,
    verify_password,
)

router = APIRouter(prefix="/v1/auth", tags=["auth"])


def _user_workspaces(db: Session, user_id: str) -> list[WorkspaceOut]:
    rows = db.execute(
        select(Workspace, Membership)
        .join(Membership, Membership.workspace_id == Workspace.id)
        .where(Membership.user_id == user_id)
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


@router.post("/register", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED)
def register(
    body: AuthRegisterRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AuthTokenResponse:
    if not settings.auth_jwt_secret:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="auth_secret_not_configured")
    email = body.email.strip().lower()
    if "@" not in email or "." not in email.split("@", 1)[-1]:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="invalid_email")
    if db.scalar(select(User).where(User.email == email)) is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="email_already_registered")

    user = User(email=email, display_name=body.display_name.strip(), password_hash=hash_password(body.password))
    db.add(user)
    db.flush()
    ws = Workspace(name=body.workspace_name.strip())
    db.add(ws)
    db.flush()
    db.add(Membership(workspace_id=ws.id, user_id=user.id, role="owner"))
    db.commit()

    token = issue_jwt(user.id, settings.auth_jwt_secret, email=user.email, ttl_s=settings.auth_token_ttl_s, issuer=settings.auth_jwt_issuer)
    return AuthTokenResponse(
        access_token=token,
        expires_in_s=settings.auth_token_ttl_s,
        user=UserOut(id=user.id, email=user.email, display_name=user.display_name),
        workspaces=_user_workspaces(db, user.id),
    )


@router.post("/login", response_model=AuthTokenResponse)
def login(
    body: AuthLoginRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AuthTokenResponse:
    if not settings.auth_jwt_secret:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="auth_secret_not_configured")
    email = body.email.strip().lower()
    user = db.scalar(select(User).where(User.email == email))
    if user is None or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid_credentials")

    token = issue_jwt(user.id, settings.auth_jwt_secret, email=user.email, ttl_s=settings.auth_token_ttl_s, issuer=settings.auth_jwt_issuer)
    return AuthTokenResponse(
        access_token=token,
        expires_in_s=settings.auth_token_ttl_s,
        user=UserOut(id=user.id, email=user.email, display_name=user.display_name),
        workspaces=_user_workspaces(db, user.id),
    )


@router.get("/me")
def me(
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> dict:
    user = db.get(User, principal.user_id)
    user_out = (
        {"id": user.id, "email": user.email, "display_name": user.display_name}
        if user is not None
        else {"id": principal.user_id, "email": principal.email, "display_name": principal.email or principal.user_id}
    )
    return {"user": user_out, "workspaces": [w.model_dump() for w in _user_workspaces(db, principal.user_id)]}
