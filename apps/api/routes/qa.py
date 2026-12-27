"""Grounded Visual QA endpoint returning strict answers + source citations."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from apps.api.db import get_db
from apps.api.schemas import QARequest, QAResponseOut
from apps.api.services.auth import Principal, get_current_principal, require_workspace_role
from apps.api.services.qa import execute_grounded_qa
from src.vietmedia.serving.runtime import InferenceQueueFullError, InferenceTimeoutError

router = APIRouter(prefix="/v1/qa", tags=["qa"])


@router.post("", response_model=QAResponseOut)
def ask_visual_qa(
    body: QARequest,
    request: Request,
    db: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> QAResponseOut:
    require_workspace_role(db, principal, body.workspace_id, min_role="viewer")
    runtime = request.app.state.runtime
    if runtime is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="ai_runtime_unavailable")
    try:
        res = execute_grounded_qa(
            db,
            request.app.state.store,
            request.app.state.qdrant,
            runtime,
            workspace_id=body.workspace_id,
            question_vi=body.question,
            asset_ids=body.asset_ids,
            evidence_refs=[r.model_dump() for r in body.evidence_refs] if body.evidence_refs else None,
            top_k=body.top_k,
        )
    except InferenceQueueFullError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
            headers={"Retry-After": "2"},
        ) from exc
    except InferenceTimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc)) from exc
    except RuntimeError as exc:
        msg = str(exc)
        if "ai-service unavailable" in msg:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="ai_service_unreachable"
            ) from exc
        if "reranker_unavailable" in msg:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=msg) from exc
        raise
    return QAResponseOut(**res)
