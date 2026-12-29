"""Typed serving protocols, environment settings, and bounded query embedding cache."""

from __future__ import annotations

import hashlib
import os
import threading
from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

REQUEST_ID_VAR: ContextVar[str] = ContextVar("vms_request_id", default="")

import numpy as np

from src.vietmedia.config import QAConfig, ReleaseLock, RetrievalConfig, RuntimePolicy
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.qa import QAResponse


@runtime_checkable
class ServingConfigProtocol(Protocol):
    """Read-only typed serving configuration shared by frozen ServingSettings and Pydantic Settings."""

    @property
    def release_lock_path(self) -> Path: ...
    @property
    def runtime_policy_path(self) -> Path | None: ...
    @property
    def release_base_dir(self) -> Path: ...
    @property
    def ai_service_url(self) -> str: ...
    @property
    def ai_service_token(self) -> str: ...
    @property
    def ai_device(self) -> str: ...
    @property
    def ai_inference_timeout_s(self) -> float: ...
    @property
    def ai_model_load_timeout_s(self) -> float: ...
    @property
    def ai_allow_candidate_release(self) -> bool: ...
    @property
    def ai_gpu_concurrency(self) -> int: ...
    @property
    def ai_queue_max_size(self) -> int: ...
    @property
    def ai_scheduler_policy(self) -> str: ...
    @property
    def ai_anti_starvation_max_retrieval(self) -> int: ...
    @property
    def ai_verify_adapter_files(self) -> bool: ...
    @property
    def ai_enable_local_load(self) -> bool: ...
    @property
    def ai_preload_models(self) -> bool: ...


@runtime_checkable
class RuntimeProtocol(Protocol):
    """Typed contract shared by local AIRuntime and HTTP RemoteAIRuntime."""

    lock_spec: ReleaseLock
    runtime_policy: RuntimePolicy | None
    effective_retrieval_config: RetrievalConfig
    effective_qa_config: QAConfig

    @property
    def active_generation(self) -> str: ...

    @property
    def embedding_dim(self) -> int: ...

    def encode_query_text(
        self, query_vi: str, *, timeout_s: float | None = None, offered_at: float | None = None
    ) -> tuple[np.ndarray, bool]: ...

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
        include_evidence_context: bool = False,
        use_selective_citations: bool = False,
        allow_visual_fallback: bool = False,
    ) -> QAResponse: ...

    def evaluate_selective_gate(
        self,
        *,
        question_vi: str,
        candidate_answer: str,
        images: list[Any],
        ocr_snippets: list[str],
        retrieval_signals: dict[str, float] | None = None,
        mean_logprob: float | None = None,
    ) -> dict[str, Any]: ...

    def rerank_candidates(
        self,
        *,
        query_vi: str,
        candidates: list[Any],
        instruction: str | None = None,
        rerank_weight: float | None = None,
        base_weight: float | None = None,
        timeout_s: float | None = None,
    ) -> tuple[list[tuple[Any, float, float | None]], str | None, dict[str, Any]]: ...


def resolve_effective_configs(
    lock_spec: ReleaseLock,
    runtime_policy: RuntimePolicy | None,
) -> tuple[RetrievalConfig, QAConfig]:
    """Resolve active retrieval and QA configs from immutable lock plus optional runtime policy."""
    if runtime_policy is not None:
        return (
            runtime_policy.effective_retrieval_config(lock_spec),
            runtime_policy.effective_qa_config(lock_spec),
        )
    return lock_spec.retrieval, lock_spec.qa


@dataclass(frozen=True)
class ServingSettings:
    """Minimal serving config loaded directly from VMS_* env (zero upward dep on apps/)."""

    release_lock_path: Path = Path("configs/releases/release_lock.json")
    runtime_policy_path: Path | None = Path("configs/releases/runtime_policy.json")
    release_base_dir: Path = Path(".")
    environment: str = "production"
    ai_service_url: str = ""
    ai_service_token: str = ""
    ai_device: str = "cuda"
    ai_inference_timeout_s: float = 60.0
    ai_model_load_timeout_s: float = 180.0
    ai_allow_candidate_release: bool = False
    ai_gpu_concurrency: int = 1
    ai_queue_max_size: int = 8
    ai_scheduler_policy: str = ""
    ai_anti_starvation_max_retrieval: int = 4
    ai_verify_adapter_files: bool = True
    ai_enable_local_load: bool = True
    ai_preload_models: bool = False

    @classmethod
    def from_env(cls) -> ServingSettings:
        rp_env = os.environ.get("VMS_RUNTIME_POLICY_PATH", "configs/releases/runtime_policy.json").strip()
        return cls(
            release_lock_path=Path(os.environ.get("VMS_RELEASE_LOCK_PATH", "configs/releases/release_lock.json")),
            runtime_policy_path=Path(rp_env) if rp_env else None,
            release_base_dir=Path(os.environ.get("VMS_RELEASE_BASE_DIR", ".")),
            environment=os.environ.get("VMS_ENVIRONMENT", "production").strip() or "production",
            ai_service_url=os.environ.get("VMS_AI_SERVICE_URL", ""),
            ai_service_token=os.environ.get("VMS_AI_SERVICE_TOKEN", ""),
            ai_device=os.environ.get("VMS_AI_DEVICE", "cuda"),
            ai_inference_timeout_s=float(os.environ.get("VMS_AI_INFERENCE_TIMEOUT_S", "60.0")),
            ai_model_load_timeout_s=float(os.environ.get("VMS_AI_MODEL_LOAD_TIMEOUT_S", "180.0")),
            ai_allow_candidate_release=os.environ.get("VMS_AI_ALLOW_CANDIDATE_RELEASE", "false").lower()
            in ("1", "true", "yes"),
            ai_gpu_concurrency=int(os.environ.get("VMS_AI_GPU_CONCURRENCY", "1")),
            ai_queue_max_size=int(os.environ.get("VMS_AI_QUEUE_MAX_SIZE", "8")),
            ai_scheduler_policy=os.environ.get("VMS_AI_SCHEDULER_POLICY", ""),
            ai_anti_starvation_max_retrieval=int(os.environ.get("VMS_AI_ANTI_STARVATION_MAX_RETRIEVAL", "4")),
            ai_verify_adapter_files=os.environ.get("VMS_AI_VERIFY_ADAPTER_FILES", "true").lower()
            not in ("0", "false", "no"),
            ai_enable_local_load=os.environ.get("VMS_AI_ENABLE_LOCAL_LOAD", "true").lower() not in ("0", "false", "no"),
            ai_preload_models=os.environ.get("VMS_AI_PRELOAD_MODELS", "false").lower() in ("1", "true", "yes"),
        )


class TextEmbeddingCache:
    """Bounded thread-safe LRU cache for L2-normalized query embeddings."""

    def __init__(self, max_size: int = 512) -> None:
        self._items: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()
        self._max_size = max_size

    @staticmethod
    def make_key(generation: str, normalized_text: str) -> str:
        return hashlib.sha256(f"{generation}:{normalized_text}".encode()).hexdigest()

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
