"""Internal single-GPU-owner FastAPI service hosting SigLIP-2 + Qwen3-VL-8B exactly once.

API and CPU worker containers call this service via RemoteAIRuntime, preventing duplicate
model replicas across processes and centralizing bounded queue backpressure.
"""

from __future__ import annotations

import base64
import hmac
import io
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from pydantic import BaseModel, Field, model_validator

from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.serving.endpoints.audio import register_audio_routes
from src.vietmedia.serving.rerank_api import InternalRerankRequest, handle_internal_rerank
from src.vietmedia.serving.runtime import (
    AIRuntime,
    InferenceQueueFullError,
    InferenceTimeoutError,
    ServingSettings,
)

logger = logging.getLogger("vietmedia.serving")


class EmbedTextRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=64)


class EmbedImagesRequest(BaseModel):
    images_b64: list[str] = Field(min_length=1, max_length=16)


class EvidenceItemPayload(BaseModel):
    evidence_id: str = Field(min_length=1, max_length=64)
    source_image_id: str = Field(min_length=1, max_length=128)
    media_type: str = Field(default="image", max_length=32)
    timestamp_ms: int | None = None
    end_timestamp_ms: int | None = None
    ocr_text: str | None = Field(default=None, max_length=4000)
    asr_text: str | None = Field(default=None, max_length=4000)
    audio_events: list[str] = Field(default_factory=list, max_length=16)
    bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)
    segment_id: str | None = None
    unit_key: str | None = None
    asset_version_id: str | None = None


class InternalQARequest(BaseModel):
    question_vi: str = Field(min_length=1, max_length=1000)
    images_b64: list[str] = Field(default_factory=list, max_length=8)
    evidence: list[EvidenceItemPayload] = Field(min_length=1, max_length=8)
    qa_mode: str = Field(default="QA-S", pattern="^(QA-S|QA-C0|QA-C1)$")
    return_logprobs: bool = False
    include_evidence_context: bool = False
    allocation_weights: list[float] | None = None
    use_selective_citations: bool = False
    allow_visual_fallback: bool = False

    @model_validator(mode="after")
    def _require_visual_or_text_evidence(self) -> InternalQARequest:
        has_text = any(
            bool((e.ocr_text or "").strip() or (e.asr_text or "").strip() or e.audio_events) for e in self.evidence
        )
        if not self.images_b64 and not has_text:
            raise ValueError("Provide at least one image or non-empty OCR/ASR/audio evidence")
        return self


class InternalSelectiveRequest(BaseModel):
    question_vi: str = Field(min_length=1, max_length=1000)
    candidate_answer: str = Field(default="", max_length=2000)
    images_b64: list[str] = Field(default_factory=list, max_length=8)
    ocr_snippets: list[str] = Field(default_factory=list, max_length=8)
    retrieval_signals: dict[str, float] = Field(default_factory=dict)
    mean_logprob: float | None = None


def _require_internal_token(
    request: Request,
    x_internal_token: str | None = Header(default=None),
) -> None:
    expected: str = request.app.state.settings.ai_service_token
    if not expected:
        env = str(getattr(request.app.state.settings, "environment", "production")).lower()
        if env in ("dev", "development", "test"):
            return
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="internal_service_token_not_configured"
        )
    if not x_internal_token or not hmac.compare_digest(x_internal_token, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid_internal_token")


def _decode_b64_images(images_b64: list[str]) -> list[Any]:
    from PIL import Image

    out = []
    for raw_b64 in images_b64:
        raw = base64.b64decode(raw_b64.encode("ascii"))
        out.append(Image.open(io.BytesIO(raw)).convert("RGB"))
    return out


def _call_bounded_endpoint(fn: Any) -> Any:
    try:
        return fn()
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except InferenceQueueFullError as exc:
        raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "2"}) from exc
    except InferenceTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except RuntimeError as exc:
        if "reranker_unavailable" in str(exc) or "disabled_in_policy" in str(exc):
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        raise


def _register_health_routes(app: FastAPI) -> None:
    @app.get("/health/live")
    def live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready")
    def ready(response: Response) -> dict[str, Any]:
        rt = app.state.runtime
        ok, info = rt.ready()
        if not ok:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        rp = getattr(rt, "runtime_policy", None)
        return {
            **info,
            "runtime_status": info.get("status", "ok" if ok else "not_ready"),
            "status": "ready" if ok else "not_ready",
            "config_hash": rt.lock_spec.config_hash(),
            "active_generation": getattr(rt, "active_generation", info.get("active_generation")),
            "runtime_policy_checksum": rp.checksum() if rp is not None else info.get("runtime_policy_checksum"),
        }

    @app.get("/internal/meta", dependencies=[Depends(_require_internal_token)])
    def meta() -> dict[str, Any]:
        out: dict[str, Any] = app.state.runtime.metadata()
        return out


def _to_evidence_item(e: EvidenceItemPayload) -> EvidenceItem:
    bbox_tuple = (e.bbox[0], e.bbox[1], e.bbox[2], e.bbox[3]) if e.bbox and len(e.bbox) == 4 else None
    return EvidenceItem(
        evidence_id=e.evidence_id,
        source_image_id=e.source_image_id,
        media_type=e.media_type,
        timestamp_ms=e.timestamp_ms,
        end_timestamp_ms=e.end_timestamp_ms,
        ocr_text=e.ocr_text,
        asr_text=e.asr_text,
        audio_events=tuple(e.audio_events),
        bbox=bbox_tuple,
        segment_id=e.segment_id,
        unit_key=e.unit_key,
        asset_version_id=e.asset_version_id,
    )


def _handle_internal_qa(rt: Any, body: InternalQARequest) -> dict[str, Any]:
    imgs = _decode_b64_images(body.images_b64) if body.images_b64 else []
    ev = [_to_evidence_item(e) for e in body.evidence]
    # Do NOT treat arbitrary caller-supplied evidence as ground-truth relevant sources.
    resp = rt.answer_qa(
        question_vi=body.question_vi,
        images=imgs,
        evidence=ev,
        qa_mode=body.qa_mode,
        annotated_relevant_sources=None,
        return_logprobs=body.return_logprobs,
        include_evidence_context=body.include_evidence_context,
        allocation_weights=body.allocation_weights,
        use_selective_citations=body.use_selective_citations,
        allow_visual_fallback=body.allow_visual_fallback,
    )
    eff_qa = getattr(rt, "effective_qa_config", None)
    ad_sha = eff_qa.adapter.sha256 if (eff_qa is not None and eff_qa.adapter is not None) else None
    model_ver = f"{eff_qa.model_id}@{eff_qa.model_revision[:8]}" if eff_qa is not None else None
    return {
        "status": resp.status,
        "qa_mode": resp.qa_mode,
        "answer_vi": resp.answer_vi,
        "cited_evidence_ids": resp.cited_evidence_ids,
        "invalid_evidence_ids": resp.invalid_evidence_ids,
        "validation_error": resp.validation_error,
        "latency_ms": resp.latency_ms,
        "mean_logprob": resp.mean_logprob,
        "active_generation": getattr(rt, "active_generation", None),
        "model_version": model_ver,
        "adapter_sha256": ad_sha,
    }


def _register_inference_routes(app: FastAPI) -> None:
    @app.post("/internal/embed/text", dependencies=[Depends(_require_internal_token)])
    def embed_text(body: EmbedTextRequest) -> dict[str, Any]:
        rt = app.state.runtime
        vecs = _call_bounded_endpoint(lambda: [rt.encode_query_text(txt)[0].tolist() for txt in body.texts])
        return {"embeddings": vecs, "generation": rt.active_generation}

    @app.post("/internal/embed/pil-images", dependencies=[Depends(_require_internal_token)])
    def embed_pil_images(body: EmbedImagesRequest) -> dict[str, Any]:
        rt = app.state.runtime
        embs = _call_bounded_endpoint(lambda: rt.encode_pil_images(_decode_b64_images(body.images_b64)))
        return {"embeddings": embs.tolist(), "generation": rt.active_generation}

    @app.post("/internal/qa", dependencies=[Depends(_require_internal_token)])
    def run_qa(body: InternalQARequest) -> dict[str, Any]:
        out: dict[str, Any] = _call_bounded_endpoint(lambda: _handle_internal_qa(app.state.runtime, body))
        return out

    @app.post("/internal/rerank", dependencies=[Depends(_require_internal_token)])
    def run_rerank(body: InternalRerankRequest) -> dict[str, Any]:
        out: dict[str, Any] = _call_bounded_endpoint(
            lambda: handle_internal_rerank(app.state.runtime, body, _decode_b64_images)
        )
        return out

    @app.post("/internal/selective", dependencies=[Depends(_require_internal_token)])
    def run_selective(body: InternalSelectiveRequest) -> dict[str, Any]:
        rt = app.state.runtime
        out: dict[str, Any] = _call_bounded_endpoint(
            lambda: rt.evaluate_selective_gate(
                question_vi=body.question_vi,
                candidate_answer=body.candidate_answer,
                images=_decode_b64_images(body.images_b64),
                ocr_snippets=body.ocr_snippets,
                retrieval_signals=body.retrieval_signals,
                mean_logprob=body.mean_logprob,
            )
        )
        return out


def _attach_trace_middleware(app: FastAPI) -> None:
    @app.middleware("http")
    async def _trace_mw(request: Request, call_next: Any) -> Any:
        rid, t0 = request.headers.get("X-Request-ID") or str(uuid.uuid4()), time.perf_counter()
        resp = await call_next(request)
        resp.headers["X-Request-ID"] = rid
        rt = app.state.runtime
        tm = rt.last_call_timing() if (rt is not None and hasattr(rt, "last_call_timing")) else {}
        gen = getattr(rt, "active_generation", "") if rt is not None else ""
        logger.info(
            "srv_req id=%s path=%s st=%s gen=%s ms=%.1f q=%.1f load=%.1f exec=%.1f out=%s",
            rid,
            request.url.path,
            resp.status_code,
            gen,
            (time.perf_counter() - t0) * 1000.0,
            float(tm.get("queue_wait_ms", 0.0)),
            float(tm.get("model_load_ms", 0.0)),
            float(tm.get("exec_ms", 0.0)),
            tm.get("outcome", "none"),
        )
        return resp


def create_serving_app(settings: Any = None, *, runtime: Any = None) -> FastAPI:
    cfg = settings if settings is not None else ServingSettings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> Any:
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
    _attach_trace_middleware(app)
    _register_health_routes(app)
    _register_inference_routes(app)
    register_audio_routes(app, _require_internal_token, _call_bounded_endpoint)
    return app


def get_serving_app() -> FastAPI:
    return create_serving_app()
