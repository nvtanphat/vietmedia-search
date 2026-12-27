"""FastAPI application entrypoint with structured request-ID logging, CORS, and DI."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from apps.api.config import Settings, get_settings
from apps.api.db import create_db_engine
from apps.api.routes import assets, auth, health, jobs, qa, search, workspaces
from apps.api.storage import ObjectStore, QdrantStore
from src.vietmedia.serving.client import build_runtime
from src.vietmedia.serving.contracts import REQUEST_ID_VAR

logger = logging.getLogger("vietmedia.api")


def _attach_middleware(app: FastAPI, cfg: Settings) -> None:
    @app.middleware("http")
    async def request_context(request: Request, call_next: Any) -> Any:
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        tok = REQUEST_ID_VAR.set(req_id)
        t0 = time.perf_counter()
        app.state.metrics["requests_total"] += 1
        try:
            response = await call_next(request)
        except Exception:
            app.state.metrics["errors_total"] += 1
            logger.exception("unhandled_error request_id=%s path=%s", req_id, request.url.path)
            return JSONResponse(status_code=500, content={"detail": "internal_server_error", "request_id": req_id})
        finally:
            REQUEST_ID_VAR.reset(tok)
        if response.status_code == 429:
            app.state.metrics["rate_limited_total"] += 1
        elif response.status_code == 504:
            app.state.metrics["timeouts_total"] += 1
        response.headers["X-Request-ID"] = req_id
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "req_id=%s method=%s path=%s status=%s ms=%.1f",
            req_id,
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


def _initial_metrics() -> dict[str, int]:
    return {
        "requests_total": 0,
        "errors_total": 0,
        "rate_limited_total": 0,
        "timeouts_total": 0,
        "search_degraded_total": 0,
        "qa_answered_total": 0,
        "qa_refusals_total": 0,
    }


def create_app(
    settings: Settings | None = None,
    *,
    db_engine: Any = None,
    store: Any = None,
    qdrant: Any = None,
    runtime: Any = None,
    skip_runtime_init: bool = False,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> Any:
        yield
        if app.state.runtime is not None and hasattr(app.state.runtime, "shutdown"):
            app.state.runtime.shutdown()

    app = FastAPI(
        title="VietMedia Search API",
        version="2.1.0",
        description="Vietnamese multimodal media retrieval and grounded infographic QA API.",
        lifespan=lifespan,
    )
    app.state.settings, app.state.db_engine = cfg, db_engine or create_db_engine(cfg.database_url)
    app.state.store, app.state.qdrant = store or ObjectStore(cfg), qdrant or QdrantStore(cfg)
    app.state.metrics = _initial_metrics()
    app.state.runtime = runtime if runtime is not None else (None if skip_runtime_init else build_runtime(cfg))
    _attach_middleware(app, cfg)
    for router in (health.router, auth.router, workspaces.router, assets.router, jobs.router, search.router, qa.router):
        app.include_router(router)
    return app


def get_app() -> FastAPI:
    return create_app()
