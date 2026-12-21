"""Unified AI serving runtime consuming ReleaseLock -> SiglipRetrievalEncoder + Qwen3VLAdapter.

Enforces:
- Strict SHA-256 + adapter_config.json integrity verification (no silent fallback to base).
- GPU concurrency bounding via Semaphore and explicit inference timeouts.
- Immutable generation ID derived from the locked release_lock.json config hash.
- Optional embedding cache keyed by (generation, text_hash) to cut repeated query latency.
"""
from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np

from backend.config import Settings
from src.vietmedia.configuration import ReleaseLock
from src.vietmedia.grounding.validation import EvidenceItem
from src.vietmedia.qa import QAResponse, Qwen3VLAdapter
from src.vietmedia.retrieval import SiglipRetrievalEncoder, normalize_query_vi

T = TypeVar("T")


class InferenceTimeoutError(TimeoutError):
    """Raised when an AI inference call exceeds the configured timeout budget."""


class AIRuntime:
    """Thread-safe lazy singleton owning both locked local models."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.lock_spec = ReleaseLock.from_file(settings.release_lock_path)
        self.lock_spec.validate(
            require_locked=True,
            verify_adapter_files=settings.ai_verify_adapter_files,
            base_dir=settings.release_base_dir,
        )
        self._init_lock = threading.Lock()
        self._gpu_sem = threading.BoundedSemaphore(max(1, settings.ai_gpu_concurrency))
        self._executor = ThreadPoolExecutor(max_workers=max(1, settings.ai_gpu_concurrency), thread_name_prefix="vms-gpu")
        self._retrieval: SiglipRetrievalEncoder | None = None
        self._qa: Qwen3VLAdapter | None = None
        self._text_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._cache_max = 512

    @property
    def active_generation(self) -> str:
        return f"g_{self.lock_spec.config_hash()[:16]}"

    @property
    def embedding_dim(self) -> int:
        return self.lock_spec.retrieval.embedding_dim

    @property
    def release_id(self) -> str:
        return self.lock_spec.release_id

    def retrieval_encoder(self) -> SiglipRetrievalEncoder:
        if not self.settings.ai_enable_local_load:
            raise RuntimeError("Local AI model loading disabled (VMS_AI_ENABLE_LOCAL_LOAD=false)")
        with self._init_lock:
            if self._retrieval is None:
                enc = SiglipRetrievalEncoder(self.lock_spec.retrieval, device=self.settings.ai_device)
                enc.load(base_dir=self.settings.release_base_dir)
                self._retrieval = enc
            return self._retrieval

    def qa_adapter(self) -> Qwen3VLAdapter:
        if not self.settings.ai_enable_local_load:
            raise RuntimeError("Local AI model loading disabled (VMS_AI_ENABLE_LOCAL_LOAD=false)")
        with self._init_lock:
            if self._qa is None:
                ad = Qwen3VLAdapter(self.lock_spec.qa)
                ad.load(base_dir=self.settings.release_base_dir)
                self._qa = ad
            return self._qa

    def _run_bounded(self, fn: Callable[[], T], timeout_s: float | None = None) -> T:
        budget = timeout_s or self.settings.ai_inference_timeout_s
        acquired = self._gpu_sem.acquire(timeout=budget)
        if not acquired:
            raise InferenceTimeoutError(f"GPU semaphore busy beyond {budget:.1f}s")
        try:
            future = self._executor.submit(fn)
            try:
                return future.result(timeout=budget)
            except FuturesTimeoutError as exc:
                raise InferenceTimeoutError(f"Inference timed out after {budget:.1f}s") from exc
        finally:
            self._gpu_sem.release()

    def encode_query_text(self, query_vi: str) -> tuple[np.ndarray, bool]:
        normed = normalize_query_vi(query_vi, lowercase=self.lock_spec.retrieval.lowercase)
        cache_key = hashlib.sha256(f"{self.active_generation}:{normed}".encode("utf-8")).hexdigest()
        with self._cache_lock:
            cached = self._text_cache.get(cache_key)
            if cached is not None:
                self._text_cache.move_to_end(cache_key)
                return cached, True
        vec = self._run_bounded(lambda: self.retrieval_encoder().encode_texts([query_vi])[0])
        with self._cache_lock:
            self._text_cache[cache_key] = vec
            self._text_cache.move_to_end(cache_key)
            while len(self._text_cache) > self._cache_max:
                self._text_cache.popitem(last=False)
        return vec, False

    def encode_images(self, image_paths: list[Path]) -> np.ndarray:
        return self._run_bounded(lambda: self.retrieval_encoder().encode_images(image_paths))

    def encode_videos(self, video_paths: list[Path], num_frames: int | None = None) -> np.ndarray:
        nf = num_frames or self.lock_spec.retrieval.num_video_frames
        return self._run_bounded(lambda: self.retrieval_encoder().encode_videos(video_paths, num_frames=nf))

    def answer_qa(
        self,
        *,
        question_vi: str,
        images: list[Any],
        evidence: list[EvidenceItem],
        qa_mode: str = "QA-S",
        annotated_relevant_sources: set[str] | None = None,
    ) -> QAResponse:
        return self._run_bounded(
            lambda: self.qa_adapter().answer(
                question_vi=question_vi,
                images=images,
                evidence=evidence,
                qa_mode=qa_mode,
                annotated_relevant_sources=annotated_relevant_sources,
            )
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "release_id": self.release_id,
            "config_hash": self.lock_spec.config_hash(),
            "active_generation": self.active_generation,
            "retrieval_model_id": self.lock_spec.retrieval.model_id,
            "retrieval_adapter_sha256": self.lock_spec.retrieval.adapter.sha256 if self.lock_spec.retrieval.adapter else None,
            "qa_model_id": self.lock_spec.qa.model_id,
            "qa_adapter_sha256": self.lock_spec.qa.adapter.sha256 if self.lock_spec.qa.adapter else None,
            "embedding_dim": self.embedding_dim,
            "retrieval_loaded": self._retrieval is not None,
            "qa_loaded": self._qa is not None,
            "uptime_ts": round(time.time(), 2),
        }

    def shutdown(self) -> None:
        if self._retrieval is not None:
            self._retrieval.unload()
        if self._qa is not None:
            self._qa.unload()
        self._executor.shutdown(wait=False)
