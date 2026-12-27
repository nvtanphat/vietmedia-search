"""HTTP client delegating inference to the single-GPU-owner ai-service process."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import numpy as np

from src.vietmedia.config import ReleaseLock, RuntimePolicy, compute_active_generation, load_runtime_policy
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.qa import QAResponse
from src.vietmedia.retrieval import normalize_query_vi
from src.vietmedia.serving.endpoints.audio_client import (
    encode_pil_images_batched_http,
    encode_pil_png_bounded,
    post_audio_embed,
    post_audio_embed_text,
    post_audio_transcribe,
    verify_response_identity,
)
from src.vietmedia.serving.runtime import (
    AIRuntime,
    InferenceQueueFullError,
    InferenceTimeoutError,
    ServingConfigProtocol,
    TextEmbeddingCache,
    resolve_effective_configs,
)


def _raise_for_ai_status(resp: httpx.Response) -> None:
    if resp.status_code == 429:
        raise InferenceQueueFullError(resp.text or "ai-service queue saturated")
    if resp.status_code == 504:
        raise InferenceTimeoutError(resp.text or "ai-service inference timed out")
    if resp.status_code == 422:
        try:
            detail = str(resp.json().get("detail", resp.text))
        except Exception:
            detail = resp.text
        raise ValueError(detail)
    if resp.status_code in (502, 503, 530):
        raise RuntimeError(f"ai-service unavailable: HTTP {resp.status_code}")
    resp.raise_for_status()


def _serialize_evidence_item(e: EvidenceItem) -> dict[str, Any]:
    return {
        "evidence_id": e.evidence_id,
        "source_image_id": e.source_image_id,
        "media_type": e.media_type,
        "timestamp_ms": e.timestamp_ms,
        "end_timestamp_ms": e.end_timestamp_ms,
        "ocr_text": e.ocr_text,
        "asr_text": e.asr_text,
        "audio_events": list(e.audio_events),
        "bbox": list(e.bbox) if e.bbox is not None else None,
        "segment_id": e.segment_id,
        "unit_key": e.unit_key,
        "asset_version_id": e.asset_version_id,
    }


def _serialize_rerank_candidate(c: Any) -> dict[str, Any]:
    return {
        "evidence_id": c.evidence_id,
        "asset_id": c.asset_id,
        "modality": c.modality,
        "ocr_text": c.ocr_text,
        "asr_text": c.asr_text,
        "audio_events": list(c.audio_events),
        "caption": c.caption,
        "metadata_text": c.metadata_text,
        "timestamp_ms": c.timestamp_ms,
        "end_timestamp_ms": c.end_timestamp_ms,
        "bbox": list(c.bbox) if c.bbox is not None else None,
        "base_score": float(c.base_score),
        "base_rank": int(c.base_rank),
        "image_b64": encode_pil_png_bounded(c.image, max_side=512) if c.image is not None else None,
        "video_frames_b64": [encode_pil_png_bounded(f, max_side=512) for f in c.video_frames],
        "frame_timestamps_ms": list(c.frame_timestamps_ms),
    }


class RemoteAIRuntime:
    """Drop-in client matching AIRuntime's interface without loading any model weights locally."""

    def __init__(self, settings: ServingConfigProtocol, *, http_client: httpx.Client | None = None) -> None:
        self.settings = settings
        self.base_url = settings.ai_service_url.rstrip("/")
        self.lock_spec = ReleaseLock.from_file(settings.release_lock_path)
        self.lock_spec.validate(
            require_locked=True,
            allow_candidate=bool(getattr(settings, "ai_allow_candidate_release", False)),
            verify_adapter_files=False,
            base_dir=settings.release_base_dir,
        )
        self.runtime_policy: RuntimePolicy | None = load_runtime_policy(
            settings, self.lock_spec, Path(settings.release_lock_path)
        )
        self.effective_retrieval_config, self.effective_qa_config = resolve_effective_configs(
            self.lock_spec, self.runtime_policy
        )
        headers: dict[str, str] = {}
        if settings.ai_service_token:
            headers["X-Internal-Token"] = settings.ai_service_token
        self._owns_client = http_client is None
        load_cap = float(getattr(settings, "ai_model_load_timeout_s", 180.0))
        self._client = http_client or httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=settings.ai_inference_timeout_s + load_cap + 5.0,
        )
        self._text_cache = TextEmbeddingCache(max_size=512)

    @property
    def active_generation(self) -> str:
        return compute_active_generation(self.lock_spec, self.runtime_policy)

    @property
    def embedding_dim(self) -> int:
        return self.lock_spec.retrieval.embedding_dim

    @property
    def release_id(self) -> str:
        return self.lock_spec.release_id

    def _post(self, path: str, payload: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
        try:
            req_kw: dict[str, Any] = {"json": payload}
            if timeout_s is not None:
                req_kw["timeout"] = float(timeout_s)
            resp = self._client.post(path, **req_kw)
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError(f"ai-service request timed out: {path}") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"ai-service unavailable: {exc}") from exc
        _raise_for_ai_status(resp)
        return dict(resp.json())

    def _verify_remote_parity(self, body: dict[str, Any]) -> dict[str, Any] | None:
        local_policy_ck = self.runtime_policy.checksum() if self.runtime_policy is not None else None
        checks = (
            ("config_hash_mismatch", body.get("config_hash"), self.lock_spec.config_hash()),
            ("runtime_policy_checksum_mismatch", body.get("runtime_policy_checksum"), local_policy_ck),
            ("active_generation_mismatch", body.get("active_generation"), self.active_generation),
        )
        for status_key, remote_val, expected_val in checks:
            if expected_val is not None and remote_val and remote_val != expected_val:
                return {"status": status_key, "expected": expected_val, "got": remote_val}
        return None

    def ready(self) -> tuple[bool, dict[str, Any]]:
        try:
            resp = self._client.get("/health/ready", timeout=5.0)
            body = dict(resp.json())
        except Exception as exc:
            return False, {"status": "ai_service_unreachable", "error": str(exc)[:200]}
        mismatch = self._verify_remote_parity(body)
        if mismatch is not None:
            return False, mismatch
        return resp.status_code == 200 and body.get("status") == "ready", body

    def encode_query_text(self, query_vi: str) -> tuple[np.ndarray, bool]:
        normed = normalize_query_vi(query_vi, lowercase=self.lock_spec.retrieval.lowercase)
        cache_key = TextEmbeddingCache.make_key(self.active_generation, normed)
        cached = self._text_cache.get(cache_key)
        if cached is not None:
            return cached, True
        data = self._post("/internal/embed/text", {"texts": [query_vi]})
        verify_response_identity(data, self.active_generation)
        vec = np.asarray(data["embeddings"][0], dtype=np.float32)
        self._text_cache.put(cache_key, vec)
        return vec, False

    def encode_images(self, image_paths: list[Path]) -> np.ndarray:
        from PIL import Image

        return self.encode_pil_images([Image.open(p).convert("RGB") for p in image_paths])

    def encode_pil_images(self, images: list[Any]) -> np.ndarray:
        return encode_pil_images_batched_http(self._post, images, batch_size=12, max_side=768)

    def transcribe_audio(
        self, audio_path: Path, *, has_audio_stream: bool | None = None, duration_ms: int = 0
    ) -> dict[str, Any]:
        return post_audio_transcribe(self._post, audio_path, has_audio_stream=has_audio_stream, duration_ms=duration_ms)

    def encode_audio_windows(
        self, audio_path: Path, *, window_s: float = 10.0, stride_s: float = 5.0
    ) -> dict[str, Any]:
        return post_audio_embed(self._post, audio_path, window_s=window_s, stride_s=stride_s)

    def encode_audio_query_text(self, query_en: str) -> np.ndarray:
        return post_audio_embed_text(self._post, [query_en])[0]

    def answer_qa(
        self,
        *,
        question_vi: str,
        images: list[Any],
        evidence: list[EvidenceItem],
        qa_mode: str = "QA-S",
        annotated_relevant_sources: set[str] | None = None,
        return_logprobs: bool = False,
        include_evidence_context: bool = False,
        allocation_weights: list[float] | None = None,
        use_selective_citations: bool = False,
        allow_visual_fallback: bool = False,
    ) -> QAResponse:
        payload = {
            "question_vi": question_vi,
            "images_b64": [encode_pil_png_bounded(im, max_side=1024) for im in images],
            "evidence": [_serialize_evidence_item(e) for e in evidence],
            "qa_mode": qa_mode,
            "return_logprobs": bool(return_logprobs),
            "include_evidence_context": bool(include_evidence_context),
            "allocation_weights": allocation_weights,
            "use_selective_citations": bool(use_selective_citations),
            "allow_visual_fallback": bool(allow_visual_fallback),
        }
        data = self._post("/internal/qa", payload)
        verify_response_identity(data, self.active_generation)
        return QAResponse(
            status=str(data["status"]),
            answer_vi=str(data.get("answer_vi", "")),
            qa_mode=str(data.get("qa_mode", qa_mode)),
            cited_evidence_ids=list(data.get("cited_evidence_ids") or []),
            invalid_evidence_ids=list(data.get("invalid_evidence_ids") or []),
            validation_error=data.get("validation_error"),
            latency_ms=float(data.get("latency_ms") or 0.0),
            mean_logprob=float(data["mean_logprob"]) if data.get("mean_logprob") is not None else None,
        )

    def evaluate_selective_gate(
        self,
        *,
        question_vi: str,
        candidate_answer: str,
        images: list[Any],
        ocr_snippets: list[str],
        retrieval_signals: dict[str, Any],
        mean_logprob: float | None = None,
    ) -> dict[str, Any]:
        if not self.runtime_policy or not self.runtime_policy.selective.enabled:
            return {"enabled": False, "should_answer": True, "score": 1.0, "threshold": 0.0, "verify_latency_ms": 0.0}
        payload = {
            "question_vi": question_vi,
            "candidate_answer": candidate_answer,
            "images_b64": [encode_pil_png_bounded(im, max_side=1024) for im in images],
            "ocr_snippets": list(ocr_snippets[:8]),
            "retrieval_signals": {k: float(v) for k, v in retrieval_signals.items() if isinstance(v, (int, float))},
            "mean_logprob": mean_logprob,
        }
        return self._post("/internal/selective", payload)

    def rerank_candidates(
        self,
        *,
        query_vi: str,
        candidates: list[Any],
        instruction: str | None = None,
        rerank_weight: float | None = None,
        base_weight: float | None = None,
        timeout_s: float | None = None,
    ) -> tuple[list[tuple[Any, float, float | None]], str | None, dict[str, Any]]:
        payload = {
            "query_vi": query_vi,
            "candidates": [_serialize_rerank_candidate(c) for c in candidates],
            "instruction": instruction,
            "rerank_weight": rerank_weight,
            "base_weight": base_weight,
        }
        data = self._post("/internal/rerank", payload, timeout_s=timeout_s)
        verify_response_identity(data, self.active_generation)
        by_id = {c.evidence_id: c for c in candidates}
        rows = [
            (by_id[r["evidence_id"]], float(r["fused_score"]), r.get("rerank_score")) for r in data.get("ranked", [])
        ]
        return rows, data.get("fallback_reason"), dict(data.get("meta") or {})

    def metadata(self) -> dict[str, Any]:
        resp = self._client.get("/internal/meta", timeout=5.0)
        resp.raise_for_status()
        return dict(resp.json())

    def shutdown(self) -> None:
        if self._owns_client:
            self._client.close()


def build_runtime(settings: Any) -> AIRuntime | RemoteAIRuntime:
    """Return RemoteAIRuntime when ai_service_url is configured, else local AIRuntime."""
    if settings.ai_service_url.strip():
        return RemoteAIRuntime(settings)
    return AIRuntime(settings)
