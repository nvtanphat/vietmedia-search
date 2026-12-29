"""User registration, credential login, and session inspection endpoints."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from threading import Lock

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.config import Settings, get_settings
from apps.api.db import Membership, User, Workspace, get_db
from apps.api.schemas import (
    AuthLoginRequest,
    AuthRegisterRequest,
    AuthTokenResponse,
    UserOut,
    WorkspaceOut,
)
from apps.api.services.auth import (
    Principal,
    get_current_principal,
    hash_password,
    issue_jwt,
    list_user_workspaces,
    verify_password,
)

router = APIRouter(prefix="/v1/auth", tags=["auth"])
_LOGIN_LOCK = Lock()
_LOGIN_ATTEMPTS: dict[str, deque[float]] = defaultdict(deque)
_LOGIN_WINDOW_S = 60.0
_LOGIN_MAX_ATTEMPTS = 15
_LOGIN_MAX_KEYS = 4096


def _prune_login_attempts(now: float) -> None:
    stale = [k for k, dq in _LOGIN_ATTEMPTS.items() if not dq or now - dq[-1] > _LOGIN_WINDOW_S]
    for k in stale:
        _LOGIN_ATTEMPTS.pop(k, None)
    while len(_LOGIN_ATTEMPTS) >= _LOGIN_MAX_KEYS:
        _LOGIN_ATTEMPTS.pop(next(iter(_LOGIN_ATTEMPTS)), None)


def _check_login_rate_limit(key: str) -> None:
    now = time.monotonic()
    with _LOGIN_LOCK:
        if len(_LOGIN_ATTEMPTS) >= _LOGIN_MAX_KEYS and key not in _LOGIN_ATTEMPTS:
            _prune_login_attempts(now)
        bucket = _LOGIN_ATTEMPTS[key]
        while bucket and now - bucket[0] > _LOGIN_WINDOW_S:
            bucket.popleft()
        if len(bucket) >= _LOGIN_MAX_ATTEMPTS:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="too_many_login_attempts")
        bucket.append(now)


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

    user = User(email=email, display_name=body.display_name, password_hash=hash_password(body.password))
    db.add(user)
    db.flush()
    ws = Workspace(name=body.workspace_name)
    db.add(ws)
    db.flush()
    db.add(Membership(workspace_id=ws.id, user_id=user.id, role="owner"))
    db.commit()

    token = issue_jwt(
        user.id,
        settings.auth_jwt_secret,
        email=user.email,
        ttl_s=settings.auth_token_ttl_s,
        issuer=settings.auth_jwt_issuer,
    )
    return AuthTokenResponse(
        access_token=token,
        expires_in_s=settings.auth_token_ttl_s,
        user=UserOut(id=user.id, email=user.email, display_name=user.display_name),
        workspaces=[WorkspaceOut(**row) for row in list_user_workspaces(db, user.id)],
    )


@router.post("/login", response_model=AuthTokenResponse)
def login(
    body: AuthLoginRequest,
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AuthTokenResponse:
    if not settings.auth_jwt_secret:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="auth_secret_not_configured")
    email = body.email.strip().lower()
    client_ip = request.client.host if request.client else "unknown"
    _check_login_rate_limit(f"{client_ip}:{email}")
    user = db.scalar(select(User).where(User.email == email))
    if user is None or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid_credentials")

    token = issue_jwt(
        user.id,
        settings.auth_jwt_secret,
        email=user.email,
        ttl_s=settings.auth_token_ttl_s,
        issuer=settings.auth_jwt_issuer,
    )
    return AuthTokenResponse(
        access_token=token,
        expires_in_s=settings.auth_token_ttl_s,
        user=UserOut(id=user.id, email=user.email, display_name=user.display_name),
        workspaces=[WorkspaceOut(**row) for row in list_user_workspaces(db, user.id)],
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
    return {"user": user_out, "workspaces": list_user_workspaces(db, principal.user_id)}
