"""Unified AI serving runtime consuming ReleaseLock -> SiglipRetrievalEncoder + Qwen3VLAdapter.

Enforces:
- Strict SHA-256 + adapter_config.json integrity verification (no silent fallback to base).
- True bounded admission queue (immediate backpressure with InferenceQueueFullError).
- Single deadline covering queue wait + execution; execution slot is released ONLY when
  the underlying GPU call actually exits (never prematurely on caller timeout).
- Immutable generation ID derived from the locked release_lock.json config hash.
- Bounded LRU text embedding cache keyed by (generation, normalized_text_hash).
"""
from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np

from src.vietmedia.config import ReleaseLock
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.qa import QAResponse, Qwen3VLAdapter
from src.vietmedia.retrieval import SiglipRetrievalEncoder, normalize_query_vi

T = TypeVar("T")


@dataclass(frozen=True)
class ServingSettings:
    """Minimal serving config loaded directly from VMS_* env (zero upward dep on apps/)."""

    release_lock_path: Path = Path("configs/releases/release_lock.json")
    release_base_dir: Path = Path(".")
    ai_service_url: str = ""
    ai_service_token: str = ""
    ai_device: str = "cuda"
    ai_inference_timeout_s: float = 60.0
    ai_gpu_concurrency: int = 1
    ai_queue_max_size: int = 8
    ai_verify_adapter_files: bool = True
    ai_enable_local_load: bool = True

    @classmethod
    def from_env(cls) -> "ServingSettings":
        return cls(
            release_lock_path=Path(os.environ.get("VMS_RELEASE_LOCK_PATH", "configs/releases/release_lock.json")),
            release_base_dir=Path(os.environ.get("VMS_RELEASE_BASE_DIR", ".")),
            ai_service_url=os.environ.get("VMS_AI_SERVICE_URL", ""),
            ai_service_token=os.environ.get("VMS_AI_SERVICE_TOKEN", ""),
            ai_device=os.environ.get("VMS_AI_DEVICE", "cuda"),
            ai_inference_timeout_s=float(os.environ.get("VMS_AI_INFERENCE_TIMEOUT_S", "60.0")),
            ai_gpu_concurrency=int(os.environ.get("VMS_AI_GPU_CONCURRENCY", "1")),
            ai_queue_max_size=int(os.environ.get("VMS_AI_QUEUE_MAX_SIZE", "8")),
            ai_verify_adapter_files=os.environ.get("VMS_AI_VERIFY_ADAPTER_FILES", "true").lower() not in ("0", "false", "no"),
            ai_enable_local_load=os.environ.get("VMS_AI_ENABLE_LOCAL_LOAD", "true").lower() not in ("0", "false", "no"),
        )


class InferenceTimeoutError(TimeoutError):
    """Raised when an AI inference call exceeds its single queue+execution deadline."""


class InferenceQueueFullError(RuntimeError):
    """Raised immediately when inflight + queued GPU work reaches the bounded capacity."""


class TextEmbeddingCache:
    """Bounded thread-safe LRU cache for L2-normalized query embeddings."""

    def __init__(self, max_size: int = 512) -> None:
        self._items: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()
        self._max_size = max_size

    @staticmethod
    def make_key(generation: str, normalized_text: str) -> str:
        return hashlib.sha256(f"{generation}:{normalized_text}".encode("utf-8")).hexdigest()

    def get(self, key: str) -> np.ndarray | None:
        with self._lock:
            val = self._items.get(key)
            if val is not None:
                self._items.move_to_end(key)
            return val

    def put(self, key: str, value: np.ndarray) -> None:
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self._max_size:
                self._items.popitem(last=False)


class AIRuntime:
    """Thread-safe lazy singleton owning both locked local models inside a single process."""

    def __init__(self, settings: Any) -> None:
        self.settings = settings
        self.lock_spec = ReleaseLock.from_file(settings.release_lock_path)
        self.lock_spec.validate(
            require_locked=True,
            verify_adapter_files=settings.ai_verify_adapter_files,
            base_dir=settings.release_base_dir,
        )
        self._init_lock = threading.Lock()
        self._admit_cond = threading.Condition()
        self._max_concurrency = max(1, settings.ai_gpu_concurrency)
        self._max_queue = max(0, settings.ai_queue_max_size)
        self._inflight = 0
        self._queued = 0
        self._shutdown = False
        self._executor = ThreadPoolExecutor(max_workers=self._max_concurrency, thread_name_prefix="vms-gpu")
        self._retrieval: SiglipRetrievalEncoder | None = None
        self._qa: Qwen3VLAdapter | None = None
        self._text_cache = TextEmbeddingCache(max_size=512)
        self._tls = threading.local()

    def last_call_timing(self) -> dict[str, float]:
        """Return queue_wait_ms and exec_ms measured for this thread's most recent runtime call."""
        return dict(getattr(self._tls, "last_timing", {"queue_wait_ms": 0.0, "exec_ms": 0.0, "total_ms": 0.0}))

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
        budget = timeout_s if timeout_s is not None else self.settings.ai_inference_timeout_s
        t_enter = time.monotonic()
        deadline = t_enter + budget
        max_total = self._max_concurrency + self._max_queue

        with self._admit_cond:
            if self._shutdown:
                raise InferenceQueueFullError("AI runtime is shutting down")
            if self._inflight + self._queued >= max_total:
                raise InferenceQueueFullError(
                    f"AI queue saturated (inflight={self._inflight}, queued={self._queued}, capacity={max_total})"
                )
            self._queued += 1
            try:
                while self._inflight >= self._max_concurrency:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise InferenceTimeoutError(f"Timed out waiting in AI queue after {budget:.1f}s")
                    if self._shutdown:
                        raise InferenceQueueFullError("AI runtime is shutting down")
                    self._admit_cond.wait(timeout=remaining)
            except BaseException:
                self._queued -= 1
                self._admit_cond.notify_all()
                raise
            # Promote atomically from queued -> inflight before releasing condition lock.
            self._queued -= 1
            self._inflight += 1
            queue_wait_ms = (time.monotonic() - t_enter) * 1000.0

        exec_holder: dict[str, float] = {"exec_ms": 0.0}

        def _invoke() -> T:
            t_exec0 = time.monotonic()
            try:
                return fn()
            finally:
                exec_holder["exec_ms"] = (time.monotonic() - t_exec0) * 1000.0
                with self._admit_cond:
                    self._inflight -= 1
                    self._admit_cond.notify()

        future = self._executor.submit(_invoke)
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            # Best-effort cancel if still unstarted; otherwise _invoke releases slot when done.
            future.cancel()
            self._tls.last_timing = {
                "queue_wait_ms": round(queue_wait_ms, 2),
                "exec_ms": round(exec_holder["exec_ms"], 2),
                "total_ms": round((time.monotonic() - t_enter) * 1000.0, 2),
            }
            raise InferenceTimeoutError(f"Inference deadline expired before execution ({budget:.1f}s)")
        try:
            return future.result(timeout=remaining)
        except TimeoutError as exc:
            raise InferenceTimeoutError(f"Inference timed out after {budget:.1f}s") from exc
        finally:
            self._tls.last_timing = {
                "queue_wait_ms": round(queue_wait_ms, 2),
                "exec_ms": round(exec_holder["exec_ms"], 2),
                "total_ms": round((time.monotonic() - t_enter) * 1000.0, 2),
            }

    def queue_stats(self) -> dict[str, int]:
        with self._admit_cond:
            return {
                "inflight": self._inflight,
                "queued": self._queued,
                "max_concurrency": self._max_concurrency,
                "max_queue": self._max_queue,
            }

    def ready(self) -> tuple[bool, dict[str, Any]]:
        stats = self.queue_stats()
        saturated = stats["inflight"] + stats["queued"] >= stats["max_concurrency"] + stats["max_queue"]
        if not self.settings.ai_enable_local_load:
            return False, {"status": "local_load_disabled", "release_id": self.release_id, **stats}
        if self._shutdown:
            return False, {"status": "shutting_down", "release_id": self.release_id, **stats}
        if saturated:
            return False, {"status": "queue_saturated", "release_id": self.release_id, **stats}
        return True, {
            "status": "ok",
            "mode": "local_single_process",
            "release_id": self.release_id,
            "retrieval_loaded": self._retrieval is not None,
            "qa_loaded": self._qa is not None,
            **stats,
        }

    def encode_query_text(self, query_vi: str) -> tuple[np.ndarray, bool]:
        normed = normalize_query_vi(query_vi, lowercase=self.lock_spec.retrieval.lowercase)
        cache_key = TextEmbeddingCache.make_key(self.active_generation, normed)
        cached = self._text_cache.get(cache_key)
        if cached is not None:
            self._tls.last_timing = {"queue_wait_ms": 0.0, "exec_ms": 0.0, "total_ms": 0.0}
            return cached, True
        vec = self._run_bounded(lambda: self.retrieval_encoder().encode_texts([query_vi])[0])
        self._text_cache.put(cache_key, vec)
        return vec, False

    def encode_images(self, image_paths: list[Path]) -> np.ndarray:
        return self._run_bounded(lambda: self.retrieval_encoder().encode_images(image_paths))

    def encode_pil_images(self, images: list[Any]) -> np.ndarray:
        return self._run_bounded(lambda: self.retrieval_encoder().encode_pil_images(images))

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
            **self.queue_stats(),
            "uptime_ts": round(time.time(), 2),
        }

    def shutdown(self) -> None:
        with self._admit_cond:
            self._shutdown = True
            self._admit_cond.notify_all()
        if self._retrieval is not None:
            self._retrieval.unload()
        if self._qa is not None:
            self._qa.unload()
        self._executor.shutdown(wait=False)
