"""Semantic / hybrid retrieval endpoint enforcing workspace isolation and timeouts."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from apps.api.db import get_db
from apps.api.schemas import SearchRequest, SearchResponse
from apps.api.services.auth import Principal, get_current_principal, require_workspace_role
from apps.api.services.search import execute_search
from src.vietmedia.serving.runtime import InferenceQueueFullError, InferenceTimeoutError

router = APIRouter(prefix="/v1/search", tags=["search"])


def _dispatch_search(body: SearchRequest, request: Request, db: Session) -> dict[str, Any]:
    return execute_search(
        db,
        request.app.state.store,
        request.app.state.qdrant,
        request.app.state.runtime,
        workspace_id=body.workspace_id,
        query_vi=body.query or "",
        query_image_b64=body.query_image_b64,
        query_bbox=body.query_bbox,
        image_weight=body.image_weight,
        target_kind=body.target_kind,
        top_k=body.top_k,
        mode=body.mode,
        rerank_moments=body.rerank_moments,
    )


@router.post("", response_model=SearchResponse)
def search_media(
    body: SearchRequest,
    request: Request,
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> SearchResponse:
    require_workspace_role(db, principal, body.workspace_id, min_role="viewer")
    if request.app.state.runtime is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="ai_runtime_unavailable")
    try:
        res = _dispatch_search(body, request, db)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except InferenceQueueFullError as exc:
        raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "2"}) from exc
    except InferenceTimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc)) from exc
    except RuntimeError as exc:
        if "reranker_unavailable" in str(exc):
            raise HTTPException(status_code=503, detail="reranker_unavailable") from exc
        if "ai-service unavailable" in str(exc):
            raise HTTPException(status_code=503, detail="ai_service_unreachable") from exc
        raise
    metrics = getattr(request.app.state, "metrics", None)
    if isinstance(metrics, dict) and res.get("degraded"):
        metrics["search_degraded_total"] = metrics.get("search_degraded_total", 0) + 1
    return SearchResponse(**res)
