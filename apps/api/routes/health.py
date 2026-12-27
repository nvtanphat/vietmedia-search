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
    specs = (
        ("vms_requests_total", "Total HTTP requests handled by FastAPI.", "requests_total"),
        ("vms_errors_total", "Total HTTP 5xx errors.", "errors_total"),
        ("vms_rate_limited_total", "Total HTTP 429 overload rejections.", "rate_limited_total"),
        ("vms_timeouts_total", "Total HTTP 504 inference timeouts.", "timeouts_total"),
        ("vms_search_degraded_total", "Total degraded search responses.", "search_degraded_total"),
        ("vms_qa_answered_total", "Total grounded QA answered responses.", "qa_answered_total"),
        ("vms_qa_refusals_total", "Total QA insufficient/refused responses.", "qa_refusals_total"),
    )
    lines = [
        line
        for mname, mhelp, key in specs
        for line in (f"# HELP {mname} {mhelp}", f"# TYPE {mname} counter", f"{mname} {counters.get(key, 0)}")
    ]
    return Response(content="\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")
