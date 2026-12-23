"""Liveness, readiness, and minimal Prometheus-style metrics endpoints (no credentials exposed)."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response, status
from sqlalchemy import text

router = APIRouter(tags=["health"])


@router.get("/health/live")
def health_live() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/health/ready")
def health_ready(request: Request, response: Response) -> dict:
    checks: dict[str, str] = {}
    ok = True
    try:
        with request.app.state.db_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        checks["postgres"] = "ok"
    except Exception:
        checks["postgres"] = "error"
        ok = False
    try:
        request.app.state.store.healthcheck()
        checks["minio"] = "ok"
    except Exception:
        checks["minio"] = "error"
        ok = False
    try:
        request.app.state.qdrant.healthcheck()
        checks["qdrant"] = "ok"
    except Exception:
        checks["qdrant"] = "error"
        ok = False
    try:
        rt = request.app.state.runtime
        if rt is None:
            checks["ai_runtime"] = "not_initialized"
            ok = False
        elif hasattr(rt, "ready"):
            rt_ok, rt_info = rt.ready()
            checks["ai_runtime"] = rt_info.get("status", "ok" if rt_ok else "not_ready")
            checks["release_lock"] = rt.release_id
            if not rt_ok:
                ok = False
        else:
            checks["release_lock"] = rt.release_id
    except Exception:
        checks["ai_runtime"] = "error"
        ok = False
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
