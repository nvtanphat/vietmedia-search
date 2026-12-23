"""Unified AI serving runtime consuming ReleaseLock -> SiglipRetrievalEncoder + Qwen3VLAdapter."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from src.vietmedia.config import ReleaseLock, RuntimePolicy, compute_active_generation, load_runtime_policy
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.qa import QAResponse, Qwen3VLAdapter, SelectiveAnswerPolicy, wrap_direct_answer_as_grounded_response
from src.vietmedia.retrieval import SiglipRetrievalEncoder, normalize_query_vi
from src.vietmedia.serving.contracts import (
    RuntimeProtocol,
    ServingConfigProtocol,
    ServingSettings,
    TextEmbeddingCache,
    resolve_effective_configs,
)
from src.vietmedia.serving.scheduler import (
    DeadlineScheduler,
    InferenceQueueFullError,
    InferenceTimeoutError,
    RequestCostModel,
    RequestCostSpec,
)
from src.vietmedia.serving.verification import (
    build_qa_cost_spec,
    build_readiness_state,
    build_runtime_metadata,
    evaluate_selective_decision,
    run_verify_evidence_labels,
)

T = TypeVar("T")

__all__ = [
    "AIRuntime",
    "InferenceQueueFullError",
    "InferenceTimeoutError",
    "RequestCostModel",
    "RequestCostSpec",
    "RuntimeProtocol",
    "ServingConfigProtocol",
    "ServingSettings",
    "TextEmbeddingCache",
    "resolve_effective_configs",
]


class AIRuntime:
    """Thread-safe lazy singleton owning both locked local models inside a single process."""

    def __init__(self, settings: ServingConfigProtocol) -> None:
        self.settings = settings
        lock_path = Path(settings.release_lock_path)
        self.lock_spec = ReleaseLock.from_file(lock_path)
        self.lock_spec.validate(
            require_locked=True,
            verify_adapter_files=settings.ai_verify_adapter_files,
            base_dir=settings.release_base_dir,
        )
        self.runtime_policy: RuntimePolicy | None = load_runtime_policy(settings, self.lock_spec, lock_path)
        self.selective_policy: SelectiveAnswerPolicy | None = None
        if self.runtime_policy is not None:
            sel_cfg = self.runtime_policy.selective or {}
            if sel_cfg.get("enabled") and sel_cfg.get("weights"):
                self.selective_policy = SelectiveAnswerPolicy(
                    weights={str(k): float(v) for k, v in sel_cfg["weights"].items()},
                    bias=float(sel_cfg.get("bias", 0.0)),
                    threshold=float(sel_cfg.get("threshold", 0.5)),
                )
        self.effective_retrieval_config, self.effective_qa_config = resolve_effective_configs(
            self.lock_spec, self.runtime_policy
        )
        if settings.ai_verify_adapter_files:
            self.effective_retrieval_config.validate(verify_adapter_files=True, base_dir=settings.release_base_dir)
            self.effective_qa_config.validate(verify_adapter_files=True, base_dir=settings.release_base_dir)
        self._init_lock = threading.Lock()
        self._max_concurrency = max(1, settings.ai_gpu_concurrency)
        self._max_queue = max(0, settings.ai_queue_max_size)
        default_policy = (self.runtime_policy.scheduler if self.runtime_policy else {}).get(
            "policy", "cost_aware_deadline"
        )
        self._scheduler = DeadlineScheduler(
            policy=settings.ai_scheduler_policy or default_policy,
            max_concurrency=self._max_concurrency,
            max_queue=self._max_queue,
            anti_starvation_max_retrieval=settings.ai_anti_starvation_max_retrieval,
            enable_cooperative_cancel=True,
        )
        self._shutdown = False
        self._retrieval: SiglipRetrievalEncoder | None = None
        self._qa: Qwen3VLAdapter | None = None
        self._text_cache = TextEmbeddingCache(max_size=512)
        self._tls = threading.local()

    def last_call_timing(self) -> dict[str, Any]:
        """Return timing and outcome recorded for this thread's most recent runtime call."""
        val = getattr(self._tls, "last_timing", None)
        if val is None:
            return {
                "lane": "none",
                "outcome": "none",
                "queue_wait_ms": 0.0,
                "exec_ms": 0.0,
                "total_ms": 0.0,
                "slo_met": False,
            }
        return dict(val)

    @property
    def active_generation(self) -> str:
        return compute_active_generation(self.lock_spec, self.runtime_policy)

    @property
    def embedding_dim(self) -> int:
        return self.lock_spec.retrieval.embedding_dim

    @property
    def release_id(self) -> str:
        return self.lock_spec.release_id

    @property
    def scheduler(self) -> DeadlineScheduler:
        return self._scheduler

    def retrieval_encoder(self) -> SiglipRetrievalEncoder:
        if not self.settings.ai_enable_local_load:
            raise RuntimeError("Local AI model loading disabled (VMS_AI_ENABLE_LOCAL_LOAD=false)")
        with self._init_lock:
            if self._retrieval is None:
                enc = SiglipRetrievalEncoder(self.effective_retrieval_config, device=self.settings.ai_device)
                enc.load(base_dir=self.settings.release_base_dir)
                expected_sha = (
                    self.effective_retrieval_config.adapter.sha256 if self.effective_retrieval_config.adapter else None
                )
                if expected_sha is not None and (not enc.adapter_active or enc.loaded_adapter_sha256 != expected_sha):
                    enc.unload()
                    raise RuntimeError(
                        f"Retrieval adapter activation/SHA mismatch: expected={expected_sha}, "
                        f"loaded={enc.loaded_adapter_sha256}, active={enc.adapter_active}"
                    )
                self._retrieval = enc
            return self._retrieval

    def qa_adapter(self) -> Qwen3VLAdapter:
        if not self.settings.ai_enable_local_load:
            raise RuntimeError("Local AI model loading disabled (VMS_AI_ENABLE_LOCAL_LOAD=false)")
        with self._init_lock:
            if self._qa is None:
                ad = Qwen3VLAdapter(self.effective_qa_config)
                ad.load(base_dir=self.settings.release_base_dir)
                expected_sha = self.effective_qa_config.adapter.sha256 if self.effective_qa_config.adapter else None
                if self.effective_qa_config.mode == "qlora" and (
                    not ad.adapter_active or ad.loaded_adapter_sha256 != expected_sha
                ):
                    ad.unload()
                    raise RuntimeError(
                        f"QA adapter activation/SHA mismatch: expected={expected_sha}, "
                        f"loaded={ad.loaded_adapter_sha256}, active={ad.adapter_active}"
                    )
                self._qa = ad
            return self._qa

    def _run_bounded(
        self,
        fn: Callable[[], T],
        timeout_s: float | None = None,
        *,
        lane: str = "qa",
        cost_spec: RequestCostSpec | None = None,
        cancel_event: threading.Event | None = None,
        offered_at: float | None = None,
    ) -> T:
        budget = timeout_s if timeout_s is not None else self.settings.ai_inference_timeout_s
        self._scheduler.max_queue = self._max_queue
        self._tls.last_timing = None
        t0 = offered_at if offered_at is not None else time.monotonic()
        try:
            res, timing = self._scheduler.submit(
                lambda _ev: fn(),
                lane=lane,
                cost_spec=cost_spec,
                timeout_s=budget,
                cancel_event=cancel_event,
                offered_at=offered_at,
            )
            self._tls.last_timing = timing
            return res
        except (InferenceQueueFullError, InferenceTimeoutError) as exc:
            outcome = f"rejected_{exc.reason}" if isinstance(exc, InferenceQueueFullError) else "timeout"
            self._tls.last_timing = {
                "lane": lane,
                "outcome": outcome,
                "queue_wait_ms": 0.0,
                "exec_ms": 0.0,
                "total_ms": round((time.monotonic() - t0) * 1000.0, 2),
                "slo_met": False,
            }
            raise

    def queue_stats(self) -> dict[str, Any]:
        return self._scheduler.queue_stats()

    def ready(self) -> tuple[bool, dict[str, Any]]:
        return build_readiness_state(self)

    def metadata(self) -> dict[str, Any]:
        return build_runtime_metadata(self)

    def encode_query_text(
        self, query_vi: str, *, use_cache: bool = True, timeout_s: float | None = None, offered_at: float | None = None
    ) -> tuple[np.ndarray, bool]:
        normed = normalize_query_vi(query_vi, lowercase=self.lock_spec.retrieval.lowercase)
        cache_key = TextEmbeddingCache.make_key(self.active_generation, normed)
        if use_cache and (cached := self._text_cache.get(cache_key)) is not None:
            self._tls.last_timing = {
                "lane": "cache",
                "outcome": "cache_hit",
                "queue_wait_ms": 0.0,
                "exec_ms": 0.0,
                "total_ms": 0.0,
                "slo_met": True,
            }
            return cached, True
        vec = self._run_bounded(
            lambda: self.retrieval_encoder().encode_texts([query_vi])[0],
            timeout_s=timeout_s,
            lane="retrieval",
            cost_spec=RequestCostSpec(task_kind="retrieval_text"),
            offered_at=offered_at,
        )
        if use_cache:
            self._text_cache.put(cache_key, vec)
        return vec, False

    def batch_encode_query_texts(self, queries_vi: list[str], *, timeout_s: float | None = None) -> np.ndarray:
        if not queries_vi:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        return self._run_bounded(
            lambda: self.retrieval_encoder().encode_texts(queries_vi),
            timeout_s=timeout_s,
            lane="retrieval",
            cost_spec=RequestCostSpec(task_kind="retrieval_text"),
        )

    def encode_images(self, image_paths: list[Path], *, timeout_s: float | None = None) -> np.ndarray:
        return self._run_bounded(
            lambda: self.retrieval_encoder().encode_images(image_paths),
            timeout_s=timeout_s,
            lane="retrieval",
            cost_spec=RequestCostSpec(task_kind="retrieval_image", num_images=len(image_paths)),
        )

    def encode_pil_images(self, images: list[Any], *, timeout_s: float | None = None) -> np.ndarray:
        return self._run_bounded(
            lambda: self.retrieval_encoder().encode_pil_images(images),
            timeout_s=timeout_s,
            lane="retrieval",
            cost_spec=RequestCostSpec(task_kind="retrieval_image", num_images=len(images)),
        )

    def answer_qa(
        self,
        *,
        question_vi: str,
        images: list[Any],
        evidence: list[EvidenceItem],
        qa_mode: str = "QA-S",
        annotated_relevant_sources: set[str] | None = None,
        timeout_s: float | None = None,
        offered_at: float | None = None,
        total_pixel_budget: int | None = None,
        return_logprobs: bool = False,
    ) -> QAResponse:
        if not images or not evidence:
            self._tls.last_timing = {
                "lane": "qa",
                "outcome": "insufficient_evidence",
                "queue_wait_ms": 0.0,
                "exec_ms": 0.0,
                "total_ms": 0.0,
                "slo_met": True,
            }
            return wrap_direct_answer_as_grounded_response(
                "", [], qa_mode=qa_mode, latency_ms=0.0, annotated_relevant_sources=annotated_relevant_sources
            )
        spec = build_qa_cost_spec(
            self._qa,
            task_kind="qa_multi" if len(images) > 1 else "qa_single",
            prompt=f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {question_vi}",
            images=images,
            crop_count=sum(1 for e in evidence if e.media_type == "image_region"),
            max_new_tokens=self.effective_qa_config.max_new_tokens,
            total_pixel_budget=total_pixel_budget,
        )
        ev = threading.Event()
        return self._run_bounded(
            lambda: self.qa_adapter().answer(
                question_vi=question_vi,
                images=images,
                evidence=evidence,
                qa_mode=qa_mode,
                annotated_relevant_sources=annotated_relevant_sources,
                cancel_event=ev,
                total_pixel_budget=total_pixel_budget,
                return_logprobs=return_logprobs,
            ),
            timeout_s=timeout_s,
            lane="qa",
            cost_spec=spec,
            cancel_event=ev,
            offered_at=offered_at,
        )

    def verify_evidence_labels(
        self, *, question_vi: str, candidate_answer: str, images: list[Any], ocr_snippets: list[str]
    ) -> tuple[str, str, float, float]:
        return run_verify_evidence_labels(
            self, question_vi=question_vi, candidate_answer=candidate_answer, images=images, ocr_snippets=ocr_snippets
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
        precomputed_labels: tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        return evaluate_selective_decision(
            self,
            question_vi=question_vi,
            candidate_answer=candidate_answer,
            images=images,
            ocr_snippets=ocr_snippets,
            retrieval_signals=retrieval_signals,
            mean_logprob=mean_logprob,
            precomputed_labels=precomputed_labels,
        )

    def generate_auxiliary_text(
        self,
        *,
        prompt: str,
        images: list[Any],
        max_new_tokens: int = 16,
        use_adapter: bool = False,
        total_pixel_budget: int | None = None,
        allocation_weights: list[float] | None = None,
        return_logprobs: bool = False,
        timeout_s: float | None = None,
        offered_at: float | None = None,
    ) -> tuple[str, float, dict[str, Any]]:
        ev = threading.Event()
        kind = "qa_multi" if (use_adapter and len(images) > 1) else ("qa_single" if use_adapter else "qa_verify")
        spec = build_qa_cost_spec(
            self._qa,
            task_kind=kind,
            prompt=prompt,
            images=images,
            max_new_tokens=max_new_tokens,
            total_pixel_budget=total_pixel_budget,
            allocation_weights=allocation_weights,
        )
        return self._run_bounded(
            lambda: self.qa_adapter().generate_text(
                prompt=prompt,
                images=images,
                max_new_tokens=max_new_tokens,
                use_adapter=use_adapter,
                cancel_event=ev,
                total_pixel_budget=total_pixel_budget,
                allocation_weights=allocation_weights,
                return_logprobs=return_logprobs,
            ),
            timeout_s=timeout_s,
            lane="qa",
            cost_spec=spec,
            cancel_event=ev,
            offered_at=offered_at,
        )

    def shutdown(self) -> None:
        self._shutdown = True
        self._scheduler.shutdown()
        if self._retrieval is not None:
            self._retrieval.unload()
        if self._qa is not None:
            self._qa.unload()
