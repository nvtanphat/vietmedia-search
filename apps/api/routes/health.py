"""Liveness, readiness, and minimal Prometheus-style metrics endpoints (no credentials exposed)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request, Response, status
from sqlalchemy import text

router = APIRouter(tags=["health"])


@router.get("/health/live")
def health_live() -> dict[str, str]:
    return {"status": "ok"}


def _probe_ai_runtime(rt: Any, checks: dict[str, str]) -> bool:
    try:
        if rt is None:
            checks["ai_runtime"] = "not_initialized"
            return False
        checks["release_lock"] = rt.release_id
        if not hasattr(rt, "ready"):
            return True
        rt_ok, rt_info = rt.ready()
        checks["ai_runtime"] = rt_info.get("status", "ok" if rt_ok else "not_ready")
        return bool(rt_ok)
    except Exception:
        checks["ai_runtime"] = "error"
        return False


def _probe_dep(checks: dict[str, str], key: str, fn: Any) -> bool:
    try:
        fn()
        checks[key] = "ok"
        return True
    except Exception:
        checks[key] = "error"
        return False


@router.get("/health/ready")
def health_ready(request: Request, response: Response) -> dict:
    checks: dict[str, str] = {}
    ok = _probe_dep(
        checks, "postgres", lambda: request.app.state.db_engine.connect().__enter__().execute(text("SELECT 1"))
    )
    ok = _probe_dep(checks, "minio", request.app.state.store.healthcheck) and ok
    ok = _probe_dep(checks, "qdrant", request.app.state.qdrant.healthcheck) and ok
    ok = _probe_ai_runtime(request.app.state.runtime, checks) and ok
    if not ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"status": "ready" if ok else "degraded", "checks": checks}


@router.get("/metrics")
def metrics(request: Request) -> Response:
    counters = request.app.state.metrics
    lines = [
        "# HELP vms_requests_total Total HTTP requests handled by FastAPI.",
        "# TYPE vms_requests_total counter",
        f"vms_requests_total {counters['requests_total']}",
        "# HELP vms_errors_total Total HTTP 5xx errors.",
        "# TYPE vms_errors_total counter",
        f"vms_errors_total {counters['errors_total']}",
    ]
    return Response(content="\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")
