"""Server-side JWT auth and workspace-level RBAC (never trusts client-supplied tenant_id)."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import Settings, get_settings
from backend.db import Membership

_ROLE_ORDER = {"viewer": 1, "editor": 2, "owner": 3}


@dataclass(frozen=True)
class Principal:
    user_id: str
    email: str | None = None


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    pad = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode((segment + pad).encode("ascii"))


def issue_jwt(user_id: str, secret: str, *, ttl_s: int = 86400, issuer: str = "vietmedia-search") -> str:
    """Create a standard HS256 JWT without extra dependencies."""
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    now = int(time.time())
    payload = _b64url_encode(
        json.dumps({"sub": user_id, "iss": issuer, "iat": now, "exp": now + ttl_s}, separators=(",", ":")).encode("utf-8")
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = _b64url_encode(hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest())
    return f"{header}.{payload}.{sig}"


def verify_jwt(token: str, secret: str, *, issuer: str = "vietmedia-search") -> Principal:
    if not secret:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="auth_secret_not_configured")
    parts = token.split(".")
    if len(parts) != 3:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid_token_format")
    signing_input = f"{parts[0]}.{parts[1]}".encode("ascii")
    expected_sig = _b64url_encode(hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest())
    if not hmac.compare_digest(parts[2], expected_sig):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid_token_signature")
    try:
        header = json.loads(_b64url_decode(parts[0]))
        claims = json.loads(_b64url_decode(parts[1]))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="malformed_token") from exc
    if header.get("alg") != "HS256":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="unsupported_token_alg")
    if claims.get("iss") != issuer:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid_token_issuer")
    if int(claims.get("exp", 0)) < int(time.time()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="token_expired")
    sub = str(claims.get("sub") or "").strip()
    if not sub:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="missing_token_subject")
    return Principal(user_id=sub, email=claims.get("email"))


def get_current_principal(request: Request, settings: Settings = Depends(get_settings)) -> Principal:
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
        return verify_jwt(token, settings.auth_jwt_secret, issuer=settings.auth_jwt_issuer)
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="missing_bearer_token")


def require_workspace_role(db: Session, principal: Principal, workspace_id: str, min_role: str = "viewer") -> Membership:
    mem = db.scalar(
        select(Membership).where(
            Membership.workspace_id == workspace_id,
            Membership.user_id == principal.user_id,
        )
    )
    if mem is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="workspace_not_found")
    if _ROLE_ORDER.get(mem.role, 0) < _ROLE_ORDER.get(min_role, 1):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="insufficient_workspace_role")
    return mem
