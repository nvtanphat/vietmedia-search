"""Unified AI serving runtime consuming ReleaseLock -> SiglipRetrievalEncoder + Qwen3VLAdapter."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from src.vietmedia.config import (
    ReleaseLock,
    RuntimePolicy,
    compute_active_generation,
    load_runtime_policy,
    resolve_scheduler_config,
)
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.qa import QAResponse, Qwen3VLAdapter
from src.vietmedia.retrieval import (
    Qwen3VLRerankerAdapter,
    SiglipRetrievalEncoder,
    normalize_query_vi,
)
from src.vietmedia.serving.contracts import (
    RuntimeProtocol,
    ServingConfigProtocol,
    ServingSettings,
    TextEmbeddingCache,
    resolve_effective_configs,
)
from src.vietmedia.serving.dispatch import (
    build_runtime_scheduler,
    default_timing,
    dispatch_answer_qa,
    dispatch_auxiliary_text,
    dispatch_rerank,
    hit_timing,
    run_bounded,
)
from src.vietmedia.serving.loader import (
    RESIDENCY_BUDGET_MB,
    acquire_qa_slot,
    build_vl_reranker,
    effective_budget_s,
    init_selective_policy,
    is_slot_resident,
    load_verified_retrieval,
    release_cuda_cache,
)
from src.vietmedia.serving.residency import ModelResidencyManager
from src.vietmedia.serving.scheduler import (
    DeadlineScheduler,
    InferenceQueueFullError,
    InferenceTimeoutError,
    RequestCostModel,
    RequestCostSpec,
)
from src.vietmedia.serving.verification import (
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
            allow_candidate=bool(getattr(settings, "ai_allow_candidate_release", False)),
            verify_adapter_files=settings.ai_verify_adapter_files,
            base_dir=settings.release_base_dir,
        )
        self.runtime_policy: RuntimePolicy | None = load_runtime_policy(settings, self.lock_spec, lock_path)
        self.selective_policy: Any = init_selective_policy(self.runtime_policy)
        self.effective_retrieval_config, self.effective_qa_config = resolve_effective_configs(
            self.lock_spec, self.runtime_policy
        )
        if settings.ai_verify_adapter_files:
            self.effective_retrieval_config.validate(verify_adapter_files=True, base_dir=settings.release_base_dir)
            self.effective_qa_config.validate(verify_adapter_files=True, base_dir=settings.release_base_dir)
        self._init_lock = threading.Lock()
        self.scheduler_config = resolve_scheduler_config(settings, self.runtime_policy)
        self._max_concurrency = self.scheduler_config.max_concurrency
        self._max_queue = self.scheduler_config.max_queue
        self._scheduler = build_runtime_scheduler(self.scheduler_config)
        self._shutdown = False
        self._retrieval: SiglipRetrievalEncoder | None = None
        self._qa: Qwen3VLAdapter | None = None
        self._reranker: Qwen3VLRerankerAdapter | None = None
        self._asr: Any = None
        self._clap: Any = None
        self._residency = ModelResidencyManager(budget_mb=RESIDENCY_BUDGET_MB, cleanup_fn=release_cuda_cache)
        self._text_cache = TextEmbeddingCache(max_size=512)
        self._tls = threading.local()

    def last_call_timing(self) -> dict[str, Any]:
        """Return timing and outcome recorded for this thread's most recent runtime call."""
        val = getattr(self._tls, "last_timing", None)
        return dict(val) if val is not None else default_timing()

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
        with self._init_lock:
            if self._retrieval is None:
                t0 = time.perf_counter()
                self._retrieval = load_verified_retrieval(self.settings, self.effective_retrieval_config)
                self._tls.load_info = {"model_load_ms": (time.perf_counter() - t0) * 1000}
            return self._retrieval

    def qa_adapter(self) -> Qwen3VLAdapter:
        with self._init_lock:
            return acquire_qa_slot(self)

    def reranker(self) -> Qwen3VLRerankerAdapter:
        with self._init_lock:
            if self._reranker is None:
                self._reranker = build_vl_reranker(self)
            return self._reranker

    def is_slot_resident(self, slot_name: str) -> bool:
        return is_slot_resident(self, slot_name)

    def _effective_budget_s(self, timeout_s: float | None, slot_name: str | None) -> float:
        return effective_budget_s(self, timeout_s, slot_name)

    def rerank_candidates(self, **kw: Any) -> tuple[list[tuple[Any, float, float | None]], str | None, dict[str, Any]]:
        return dispatch_rerank(self, **kw)

    def _run_bounded(self, fn: Callable[[], T], timeout_s: float | None = None, **kw: Any) -> T:
        return run_bounded(self, fn, timeout_s=timeout_s, **kw)

    def queue_stats(self) -> dict[str, Any]:
        return self._scheduler.queue_stats()

    def ready(self) -> tuple[bool, dict[str, Any]]:
        return build_readiness_state(self)

    def metadata(self) -> dict[str, Any]:
        return build_runtime_metadata(self)

    def _run_retrieval(
        self,
        fn: Callable[[], T],
        *,
        task_kind: str = "retrieval_text",
        num_images: int = 0,
        timeout_s: float | None = None,
        offered_at: float | None = None,
    ) -> T:
        return self._run_bounded(
            fn,
            timeout_s=self._effective_budget_s(timeout_s, "retrieval"),
            lane="retrieval",
            cost_spec=RequestCostSpec(task_kind=task_kind, num_images=num_images),
            offered_at=offered_at,
            observe_cost=self.is_slot_resident("retrieval"),
        )

    def encode_query_text(
        self, query_vi: str, *, use_cache: bool = True, timeout_s: float | None = None, offered_at: float | None = None
    ) -> tuple[np.ndarray, bool]:
        normed = normalize_query_vi(query_vi, lowercase=self.lock_spec.retrieval.lowercase)
        cache_key = TextEmbeddingCache.make_key(self.active_generation, normed)
        if use_cache and (cached := self._text_cache.get(cache_key)) is not None:
            self._tls.last_timing = hit_timing("cache", "cache_hit")
            return cached, True
        vec = self._run_retrieval(
            lambda: self.retrieval_encoder().encode_texts([query_vi])[0], timeout_s=timeout_s, offered_at=offered_at
        )
        if use_cache:
            self._text_cache.put(cache_key, vec)
        return vec, False

    def batch_encode_query_texts(self, queries_vi: list[str], *, timeout_s: float | None = None) -> np.ndarray:
        if not queries_vi:
            empty: np.ndarray = np.zeros((0, self.embedding_dim), dtype=np.float32)
            return empty
        out: np.ndarray = self._run_retrieval(
            lambda: self.retrieval_encoder().encode_texts(queries_vi), timeout_s=timeout_s
        )
        return out

    def encode_images(self, image_paths: list[Path], *, timeout_s: float | None = None) -> np.ndarray:
        return self._run_retrieval(
            lambda: self.retrieval_encoder().encode_images(image_paths),
            task_kind="retrieval_image",
            num_images=len(image_paths),
            timeout_s=timeout_s,
        )

    def encode_pil_images(self, images: list[Any], *, timeout_s: float | None = None) -> np.ndarray:
        return self._run_retrieval(
            lambda: self.retrieval_encoder().encode_pil_images(images),
            task_kind="retrieval_image",
            num_images=len(images),
            timeout_s=timeout_s,
        )

    def answer_qa(
        self, *, question_vi: str, images: list[Any], evidence: list[EvidenceItem], qa_mode: str = "QA-S", **kw: Any
    ) -> QAResponse:
        return dispatch_answer_qa(
            self,
            question_vi=question_vi,
            images=images,
            evidence=evidence,
            qa_mode=qa_mode,
            annotated_relevant_sources=kw.pop("annotated_relevant_sources", None),
            timeout_s=kw.pop("timeout_s", None),
            offered_at=kw.pop("offered_at", None),
            **kw,
        )

    def verify_evidence_labels(
        self, *, question_vi: str, candidate_answer: str, images: list[Any], ocr_snippets: list[str]
    ) -> tuple[str, str, float, float]:
        return run_verify_evidence_labels(
            self, question_vi=question_vi, candidate_answer=candidate_answer, images=images, ocr_snippets=ocr_snippets
        )

    def evaluate_selective_gate(self, **kw: Any) -> dict[str, Any]:
        return evaluate_selective_decision(self, **kw)

    def generate_auxiliary_text(self, **kw: Any) -> tuple[str, float, dict[str, Any]]:
        return dispatch_auxiliary_text(self, **kw)

    def transcribe_audio(self, audio_path: Path, **kw: Any) -> dict[str, Any]:
        from src.vietmedia.serving.endpoints.audio import transcribe_audio_with_residency

        return transcribe_audio_with_residency(self, audio_path, **kw)

    def encode_audio_windows(self, audio_path: Path, **kw: Any) -> dict[str, Any]:
        from src.vietmedia.serving.endpoints.audio import embed_audio_with_residency

        return embed_audio_with_residency(self, audio_path, **kw)

    def encode_audio_query_text(self, query_en: str) -> np.ndarray:
        from src.vietmedia.serving.endpoints.audio import encode_audio_text_with_residency

        out: np.ndarray = np.asarray(
            encode_audio_text_with_residency(self, [query_en])["embeddings"][0], dtype=np.float32
        )
        return out

    def shutdown(self) -> None:
        self._shutdown = True
        self._scheduler.shutdown()
        for slot in ("reranker_vl_2b", "qa_qwen3_vl", "asr_whisper", "audio_clap"):
            self._residency.release(slot)
        for attr in (self._retrieval, self._qa, self._reranker, self._asr, self._clap):
            if attr is not None:
                attr.unload()
