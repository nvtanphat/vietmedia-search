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

logger = logging.getLogger("vietmedia.api")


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
    async def lifespan(app: FastAPI):
        yield
        if app.state.runtime is not None and hasattr(app.state.runtime, "shutdown"):
            app.state.runtime.shutdown()

    app = FastAPI(
        title="VietMedia Search API",
        version="2.1.0",
        description="Vietnamese multimodal media retrieval and grounded infographic QA API.",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.db_engine = db_engine or create_db_engine(cfg.database_url)
    app.state.store = store or ObjectStore(cfg)
    app.state.qdrant = qdrant or QdrantStore(cfg)
    app.state.metrics = {"requests_total": 0, "errors_total": 0}
    if runtime is not None:
        app.state.runtime = runtime
    elif skip_runtime_init:
        app.state.runtime = None
    else:
        app.state.runtime = build_runtime(cfg)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        t0 = time.perf_counter()
        app.state.metrics["requests_total"] += 1
        try:
            response = await call_next(request)
        except Exception:
            app.state.metrics["errors_total"] += 1
            logger.exception("unhandled_error request_id=%s path=%s", req_id, request.url.path)
            return JSONResponse(status_code=500, content={"detail": "internal_server_error", "request_id": req_id})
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

    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(workspaces.router)
    app.include_router(assets.router)
    app.include_router(jobs.router)
    app.include_router(search.router)
    app.include_router(qa.router)
    return app


def get_app() -> FastAPI:
    return create_app()
