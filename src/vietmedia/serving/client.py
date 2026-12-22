"""HTTP client delegating inference to the single-GPU-owner ai-service process."""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from src.vietmedia.config import ReleaseLock, RuntimePolicy, compute_active_generation, load_runtime_policy
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.qa import QAResponse
from src.vietmedia.retrieval import normalize_query_vi
from src.vietmedia.serving.runtime import (
    AIRuntime,
    InferenceQueueFullError,
    InferenceTimeoutError,
    TextEmbeddingCache,
)


def _encode_pil_png_b64(img: Any) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class RemoteAIRuntime:
    """Drop-in client matching AIRuntime's interface without loading any model weights locally."""

    def __init__(self, settings: Any, *, http_client: httpx.Client | None = None) -> None:
        self.settings = settings
        self.base_url = settings.ai_service_url.rstrip("/")
        self.lock_spec = ReleaseLock.from_file(settings.release_lock_path)
        self.lock_spec.validate(
            require_locked=True,
            verify_adapter_files=False,
            base_dir=settings.release_base_dir,
        )
        self.runtime_policy: RuntimePolicy | None = load_runtime_policy(
            settings, self.lock_spec, Path(settings.release_lock_path)
        )
        if self.runtime_policy is not None:
            self.effective_retrieval_config = self.runtime_policy.effective_retrieval_config(self.lock_spec)
            self.effective_qa_config = self.runtime_policy.effective_qa_config(self.lock_spec)
        else:
            self.effective_retrieval_config = self.lock_spec.retrieval
            self.effective_qa_config = self.lock_spec.qa
        headers: dict[str, str] = {}
        if settings.ai_service_token:
            headers["X-Internal-Token"] = settings.ai_service_token
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=settings.ai_inference_timeout_s + 5.0,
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

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            resp = self._client.post(path, json=payload)
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError(f"ai-service request timed out: {path}") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"ai-service unavailable: {exc}") from exc
        if resp.status_code == 429:
            raise InferenceQueueFullError(resp.text or "ai-service queue saturated")
        if resp.status_code == 504:
            raise InferenceTimeoutError(resp.text or "ai-service inference timed out")
        resp.raise_for_status()
        return dict(resp.json())

    def ready(self) -> tuple[bool, dict[str, Any]]:
        try:
            resp = self._client.get("/health/ready", timeout=5.0)
            body = dict(resp.json())
        except Exception as exc:
            return False, {"status": "ai_service_unreachable", "error": str(exc)[:200]}
        remote_hash = body.get("config_hash")
        if remote_hash and remote_hash != self.lock_spec.config_hash():
            return False, {"status": "config_hash_mismatch", "expected": self.lock_spec.config_hash(), "got": remote_hash}
        local_policy_ck = self.runtime_policy.checksum() if self.runtime_policy is not None else None
        remote_policy_ck = body.get("runtime_policy_checksum")
        if local_policy_ck is not None and remote_policy_ck is not None and remote_policy_ck != local_policy_ck:
            return False, {
                "status": "runtime_policy_checksum_mismatch",
                "expected": local_policy_ck,
                "got": remote_policy_ck,
            }
        remote_gen = body.get("active_generation")
        if remote_gen and remote_gen != self.active_generation:
            return False, {
                "status": "active_generation_mismatch",
                "expected": self.active_generation,
                "got": remote_gen,
            }
        return resp.status_code == 200 and body.get("status") == "ready", body

    def encode_query_text(self, query_vi: str) -> tuple[np.ndarray, bool]:
        normed = normalize_query_vi(query_vi, lowercase=self.lock_spec.retrieval.lowercase)
        cache_key = TextEmbeddingCache.make_key(self.active_generation, normed)
        cached = self._text_cache.get(cache_key)
        if cached is not None:
            return cached, True
        data = self._post("/internal/embed/text", {"texts": [query_vi]})
        vec = np.asarray(data["embeddings"][0], dtype=np.float32)
        self._text_cache.put(cache_key, vec)
        return vec, False

    def encode_images(self, image_paths: list[Path]) -> np.ndarray:
        from PIL import Image

        return self.encode_pil_images([Image.open(p).convert("RGB") for p in image_paths])

    def encode_pil_images(self, images: list[Any]) -> np.ndarray:
        data = self._post("/internal/embed/pil-images", {"images_b64": [_encode_pil_png_b64(im) for im in images]})
        return np.asarray(data["embeddings"], dtype=np.float32)

    def answer_qa(
        self,
        *,
        question_vi: str,
        images: list[Any],
        evidence: list[EvidenceItem],
        qa_mode: str = "QA-S",
        annotated_relevant_sources: set[str] | None = None,
        return_logprobs: bool = False,
    ) -> QAResponse:
        payload = {
            "question_vi": question_vi,
            "images_b64": [_encode_pil_png_b64(im) for im in images],
            "evidence": [
                {"evidence_id": e.evidence_id, "source_image_id": e.source_image_id, "media_type": e.media_type}
                for e in evidence
            ],
            "qa_mode": qa_mode,
            "return_logprobs": bool(return_logprobs),
        }
        data = self._post("/internal/qa", payload)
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
        if not self.runtime_policy or not (self.runtime_policy.selective or {}).get("enabled"):
            return {"enabled": False, "should_answer": True, "score": 1.0, "threshold": 0.0, "verify_latency_ms": 0.0}
        payload = {
            "question_vi": question_vi,
            "candidate_answer": candidate_answer,
            "images_b64": [_encode_pil_png_b64(im) for im in images],
            "ocr_snippets": list(ocr_snippets[:4]),
            "retrieval_signals": {k: float(v) for k, v in retrieval_signals.items() if isinstance(v, (int, float))},
            "mean_logprob": mean_logprob,
        }
        return self._post("/internal/selective", payload)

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
