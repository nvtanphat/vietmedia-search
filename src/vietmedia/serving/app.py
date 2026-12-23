"""Internal single-GPU-owner FastAPI service hosting SigLIP-2 + Qwen3-VL-8B exactly once.

API and CPU worker containers call this service via RemoteAIRuntime, preventing duplicate
model replicas across processes and centralizing bounded queue backpressure.
"""

from __future__ import annotations

import base64
import hmac
import io
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from pydantic import BaseModel, Field

from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.serving.runtime import (
    AIRuntime,
    InferenceQueueFullError,
    InferenceTimeoutError,
    ServingSettings,
)


class EmbedTextRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=64)


class EmbedImagesRequest(BaseModel):
    images_b64: list[str] = Field(min_length=1, max_length=16)


class InternalQARequest(BaseModel):
    question_vi: str = Field(min_length=1, max_length=1000)
    images_b64: list[str] = Field(min_length=1, max_length=4)
    evidence: list[dict[str, str]] = Field(min_length=1, max_length=4)
    qa_mode: str = Field(default="QA-S", pattern="^(QA-S|QA-C0|QA-C1)$")
    return_logprobs: bool = False


class InternalSelectiveRequest(BaseModel):
    question_vi: str = Field(min_length=1, max_length=1000)
    candidate_answer: str = Field(default="", max_length=2000)
    images_b64: list[str] = Field(min_length=1, max_length=4)
    ocr_snippets: list[str] = Field(default_factory=list, max_length=4)
    retrieval_signals: dict[str, float] = Field(default_factory=dict)
    mean_logprob: float | None = None


def _require_internal_token(
    request: Request,
    x_internal_token: str | None = Header(default=None),
) -> None:
    expected: str = request.app.state.settings.ai_service_token
    if not expected:
        return
    if not x_internal_token or not hmac.compare_digest(x_internal_token, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid_internal_token")


def _decode_b64_images(images_b64: list[str]) -> list[Any]:
    from PIL import Image

    out = []
    for raw_b64 in images_b64:
        raw = base64.b64decode(raw_b64.encode("ascii"))
        out.append(Image.open(io.BytesIO(raw)).convert("RGB"))
    return out


def create_serving_app(settings: Any = None, *, runtime: Any = None) -> FastAPI:
    cfg = settings if settings is not None else ServingSettings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(cfg, "ai_preload_models", False) and getattr(cfg, "ai_enable_local_load", False):
            rt = app.state.runtime
            if rt is not None and hasattr(rt, "retrieval_encoder") and hasattr(rt, "qa_adapter"):
                rt.retrieval_encoder()
                rt.qa_adapter()
        yield
        if app.state.runtime is not None and hasattr(app.state.runtime, "shutdown"):
            app.state.runtime.shutdown()

    app = FastAPI(title="VietMedia Internal AI Serving", version="2.1.0", lifespan=lifespan)
    app.state.settings = cfg
    app.state.runtime = runtime if runtime is not None else AIRuntime(cfg)

    @app.get("/health/live")
    def live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready")
    def ready(response: Response) -> dict[str, Any]:
        ok, info = app.state.runtime.ready()
        if not ok:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        rt = app.state.runtime
        return {
            **info,
            "runtime_status": info.get("status", "ok" if ok else "not_ready"),
            "status": "ready" if ok else "not_ready",
            "config_hash": rt.lock_spec.config_hash(),
            "active_generation": getattr(rt, "active_generation", info.get("active_generation")),
            "runtime_policy_checksum": (
                rt.runtime_policy.checksum()
                if getattr(rt, "runtime_policy", None) is not None
                else info.get("runtime_policy_checksum")
            ),
        }

    @app.get("/internal/meta", dependencies=[Depends(_require_internal_token)])
    def meta() -> dict[str, Any]:
        return app.state.runtime.metadata()

    @app.post("/internal/embed/text", dependencies=[Depends(_require_internal_token)])
    def embed_text(body: EmbedTextRequest) -> dict[str, Any]:
        try:
            vecs = []
            for txt in body.texts:
                vec, _ = app.state.runtime.encode_query_text(txt)
                vecs.append(vec.tolist())
            return {"embeddings": vecs, "generation": app.state.runtime.active_generation}
        except InferenceQueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "2"}) from exc
        except InferenceTimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc

    @app.post("/internal/embed/pil-images", dependencies=[Depends(_require_internal_token)])
    def embed_pil_images(body: EmbedImagesRequest) -> dict[str, Any]:
        try:
            imgs = _decode_b64_images(body.images_b64)
            embs = app.state.runtime.encode_pil_images(imgs)
            return {"embeddings": embs.tolist(), "generation": app.state.runtime.active_generation}
        except InferenceQueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "2"}) from exc
        except InferenceTimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc

    @app.post("/internal/qa", dependencies=[Depends(_require_internal_token)])
    def run_qa(body: InternalQARequest) -> dict[str, Any]:
        try:
            imgs = _decode_b64_images(body.images_b64)
            ev = [
                EvidenceItem(
                    evidence_id=e["evidence_id"],
                    source_image_id=e["source_image_id"],
                    media_type=e.get("media_type", "image"),
                )
                for e in body.evidence
            ]
            resp = app.state.runtime.answer_qa(
                question_vi=body.question_vi,
                images=imgs,
                evidence=ev,
                qa_mode=body.qa_mode,
                # Do NOT treat arbitrary caller-supplied evidence as ground-truth relevant sources.
                annotated_relevant_sources=None,
                return_logprobs=body.return_logprobs,
            )
            return {
                "status": resp.status,
                "qa_mode": resp.qa_mode,
                "answer_vi": resp.answer_vi,
                "cited_evidence_ids": resp.cited_evidence_ids,
                "invalid_evidence_ids": resp.invalid_evidence_ids,
                "validation_error": resp.validation_error,
                "latency_ms": resp.latency_ms,
                "mean_logprob": resp.mean_logprob,
            }
        except InferenceQueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "2"}) from exc
        except InferenceTimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc

    @app.post("/internal/selective", dependencies=[Depends(_require_internal_token)])
    def run_selective(body: InternalSelectiveRequest) -> dict[str, Any]:
        try:
            imgs = _decode_b64_images(body.images_b64)
            return app.state.runtime.evaluate_selective_gate(
                question_vi=body.question_vi,
                candidate_answer=body.candidate_answer,
                images=imgs,
                ocr_snippets=body.ocr_snippets,
                retrieval_signals=body.retrieval_signals,
                mean_logprob=body.mean_logprob,
            )
        except InferenceQueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "2"}) from exc
        except InferenceTimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc

    return app


def get_serving_app() -> FastAPI:
    return create_serving_app()
