"""Unified AI serving runtime consuming ReleaseLock -> SiglipRetrievalEncoder + Qwen3VLAdapter.

Enforces:
- Strict SHA-256 + adapter_config.json integrity verification (no silent fallback to base).
- Dedicated-worker DeadlineScheduler (exact-once slot release, zero future.cancel() leak race).
- Optional dual-lane EDF scheduling (retrieval vs qa) with anti-starvation and deadline admission.
- Cooperative generation cancellation for Qwen3-VL decoding.
- Honest missing-evidence refusal directly through `answer_qa()` (no caller-side mock wrapper).
- Bounded LRU text embedding cache keyed by (generation, normalized_text_hash).
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar, runtime_checkable

import numpy as np

from src.vietmedia.config import (
    QAConfig,
    ReleaseLock,
    RetrievalConfig,
    RuntimePolicy,
    compute_active_generation,
    load_runtime_policy,
)
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.qa import (
    QAResponse,
    Qwen3VLAdapter,
    SelectiveAnswerPolicy,
    VisionGridSpec,
    build_answer_verification_prompt,
    build_selective_signal,
    build_sufficiency_prompt,
    parse_sufficiency_label,
    parse_verification_label,
    wrap_direct_answer_as_grounded_response,
)
from src.vietmedia.retrieval import SiglipRetrievalEncoder, normalize_query_vi
from src.vietmedia.serving.scheduler import (
    DeadlineScheduler,
    InferenceQueueFullError,
    InferenceTimeoutError,
    RequestCostModel,
    RequestCostSpec,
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
    ai_service_url: str = ""
    ai_service_token: str = ""
    ai_device: str = "cuda"
    ai_inference_timeout_s: float = 60.0
    ai_gpu_concurrency: int = 1
    ai_queue_max_size: int = 8
    ai_scheduler_policy: str = (
        "cost_aware_deadline"  # bounded_fifo | edf_dual_lane | deadline_admission | cost_aware_deadline
    )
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
            ai_service_url=os.environ.get("VMS_AI_SERVICE_URL", ""),
            ai_service_token=os.environ.get("VMS_AI_SERVICE_TOKEN", ""),
            ai_device=os.environ.get("VMS_AI_DEVICE", "cuda"),
            ai_inference_timeout_s=float(os.environ.get("VMS_AI_INFERENCE_TIMEOUT_S", "60.0")),
            ai_gpu_concurrency=int(os.environ.get("VMS_AI_GPU_CONCURRENCY", "1")),
            ai_queue_max_size=int(os.environ.get("VMS_AI_QUEUE_MAX_SIZE", "8")),
            ai_scheduler_policy=os.environ.get("VMS_AI_SCHEDULER_POLICY", "cost_aware_deadline"),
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
        # Versioned effective runtime policy (fail-closed when configured path is missing or invalid).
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
            # Verify the ACTUAL effective retrieval/QA adapters on disk (fail closed; no silent fallback to E0/base).
            self.effective_retrieval_config.validate(verify_adapter_files=True, base_dir=settings.release_base_dir)
            self.effective_qa_config.validate(verify_adapter_files=True, base_dir=settings.release_base_dir)
        self._init_lock = threading.Lock()
        self._max_concurrency = max(1, settings.ai_gpu_concurrency)
        self._max_queue = max(0, settings.ai_queue_max_size)
        default_policy = (self.runtime_policy.scheduler if self.runtime_policy else {}).get(
            "policy", "cost_aware_deadline"
        )
        policy = settings.ai_scheduler_policy or default_policy
        anti_starve = settings.ai_anti_starvation_max_retrieval
        self._scheduler = DeadlineScheduler(
            policy=policy,
            max_concurrency=self._max_concurrency,
            max_queue=self._max_queue,
            anti_starvation_max_retrieval=anti_starve,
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

    def _build_qa_cost_spec(
        self,
        *,
        task_kind: str,
        prompt: str,
        images: list[Any],
        crop_count: int = 0,
        max_new_tokens: int,
        total_pixel_budget: int | None = None,
        allocation_weights: list[float] | None = None,
    ) -> RequestCostSpec:
        """Build scheduler cost features from exact processor/tokenizer token counts when loaded."""
        if self._qa is not None and images:
            tok_info = self._qa.estimate_request_tokens(
                prompt,
                images,
                total_pixel_budget=total_pixel_budget,
                allocation_weights=allocation_weights,
            )
            return RequestCostSpec(
                task_kind=task_kind,
                num_images=len(images),
                crop_count=crop_count,
                input_text_tokens=int(tok_info["text_tokens"]),
                visual_tokens=int(tok_info["visual_tokens"]),
                total_pixels=int(tok_info["total_pixels"]),
                max_new_tokens=max_new_tokens,
            )
        # Pre-load estimate uses Qwen3-VL VisionGridSpec (never silent fake exactness).
        grid = VisionGridSpec()
        est_vis = sum(grid.estimate_tokens(im.size[0], im.size[1]) for im in images if hasattr(im, "size"))
        tot_px = sum(im.size[0] * im.size[1] for im in images if hasattr(im, "size"))
        return RequestCostSpec(
            task_kind=task_kind,
            num_images=len(images),
            crop_count=crop_count,
            input_text_tokens=max(1, len(prompt.split()) * 2),
            visual_tokens=est_vis,
            total_pixels=tot_px,
            max_new_tokens=max_new_tokens,
        )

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
        # Sync dynamic max_queue overrides if callers adjust _max_queue for profiling.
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
        except InferenceQueueFullError as exc:
            self._tls.last_timing = {
                "lane": lane,
                "outcome": f"rejected_{exc.reason}",
                "queue_wait_ms": 0.0,
                "exec_ms": 0.0,
                "total_ms": round((time.monotonic() - t0) * 1000.0, 2),
                "slo_met": False,
            }
            raise
        except InferenceTimeoutError:
            self._tls.last_timing = {
                "lane": lane,
                "outcome": "timeout",
                "queue_wait_ms": 0.0,
                "exec_ms": 0.0,
                "total_ms": round((time.monotonic() - t0) * 1000.0, 2),
                "slo_met": False,
            }
            raise

    def queue_stats(self) -> dict[str, Any]:
        return self._scheduler.queue_stats()

    def ready(self) -> tuple[bool, dict[str, Any]]:
        stats = self.queue_stats()
        saturated = stats["inflight"] + stats["queued"] >= stats["max_concurrency"] + stats["max_queue"]
        if not self.settings.ai_enable_local_load:
            return False, {"status": "local_load_disabled", "release_id": self.release_id, **stats}
        if self._shutdown:
            return False, {"status": "shutting_down", "release_id": self.release_id, **stats}
        if stats.get("fail_closed"):
            return False, {"status": "fail_closed", "release_id": self.release_id, **stats}
        if saturated:
            return False, {"status": "queue_saturated", "release_id": self.release_id, **stats}
        eff_ret_sha = (
            self.effective_retrieval_config.adapter.sha256 if self.effective_retrieval_config.adapter else None
        )
        eff_qa_sha = self.effective_qa_config.adapter.sha256 if self.effective_qa_config.adapter else None
        return True, {
            "status": "ok",
            "mode": "local_single_process",
            "release_id": self.release_id,
            "active_generation": self.active_generation,
            "runtime_policy_id": self.runtime_policy.policy_id if self.runtime_policy else None,
            "runtime_policy_checksum": self.runtime_policy.checksum() if self.runtime_policy else None,
            "effective_retrieval_adapter_sha256": eff_ret_sha,
            "loaded_retrieval_adapter_sha256": self._retrieval.loaded_adapter_sha256
            if self._retrieval is not None
            else None,
            "retrieval_adapter_active": bool(self._retrieval.adapter_active) if self._retrieval is not None else False,
            "effective_qa_adapter_sha256": eff_qa_sha,
            "loaded_qa_adapter_sha256": self._qa.loaded_adapter_sha256 if self._qa is not None else None,
            "qa_adapter_active": bool(self._qa.adapter_active) if self._qa is not None else False,
            "retrieval_loaded": self._retrieval is not None,
            "qa_loaded": self._qa is not None,
            **stats,
        }

    def encode_query_text(
        self,
        query_vi: str,
        *,
        use_cache: bool = True,
        timeout_s: float | None = None,
        offered_at: float | None = None,
    ) -> tuple[np.ndarray, bool]:
        normed = normalize_query_vi(query_vi, lowercase=self.lock_spec.retrieval.lowercase)
        cache_key = TextEmbeddingCache.make_key(self.active_generation, normed)
        if use_cache:
            cached = self._text_cache.get(cache_key)
            if cached is not None:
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
        """Encode a batch of queries in one GPU dispatch (avoids per-query overhead)."""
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
        """Execute grounded QA strictly through production runtime; empty evidence refuses cleanly."""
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
                "",
                [],
                qa_mode=qa_mode,
                latency_ms=0.0,
                annotated_relevant_sources=annotated_relevant_sources,
            )
        crop_n = sum(1 for e in evidence if e.media_type == "image_region")
        prompt_preview = f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {question_vi}"
        spec = self._build_qa_cost_spec(
            task_kind="qa_multi" if len(images) > 1 else "qa_single",
            prompt=prompt_preview,
            images=images,
            crop_count=crop_n,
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
        self,
        *,
        question_vi: str,
        candidate_answer: str,
        images: list[Any],
        ocr_snippets: list[str],
    ) -> tuple[str, str, float, float]:
        """Run canonical base-model sufficiency + verification checks reusing loaded Qwen3-VL."""
        if not images:
            return "unknown", "unknown", 0.0, 0.0
        raw_s, lat_s, _ = self.generate_auxiliary_text(
            prompt=build_sufficiency_prompt(question_vi, ocr_snippets),
            images=images,
            max_new_tokens=8,
            use_adapter=False,
            total_pixel_budget=800_000,
        )
        raw_v, lat_v, _ = self.generate_auxiliary_text(
            prompt=build_answer_verification_prompt(question_vi, candidate_answer),
            images=images,
            max_new_tokens=8,
            use_adapter=False,
            total_pixel_budget=800_000,
        )
        return parse_sufficiency_label(raw_s), parse_verification_label(raw_v), float(lat_s), float(lat_v)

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
        """Run versioned A2 selective answering gate directly inside production runtime."""
        if self.selective_policy is None:
            return {"enabled": False, "should_answer": True, "score": 1.0, "threshold": 0.0, "verify_latency_ms": 0.0}
        variant = str((self.runtime_policy.selective if self.runtime_policy else {}).get("variant", "a2_full"))
        suff_lbl, ver_lbl, lat_s, lat_v = "unknown", "unknown", 0.0, 0.0
        if precomputed_labels is not None:
            suff_lbl, ver_lbl = precomputed_labels
        elif variant != "a2_fast" and images:
            suff_lbl, ver_lbl, lat_s, lat_v = self.verify_evidence_labels(
                question_vi=question_vi,
                candidate_answer=candidate_answer,
                images=images,
                ocr_snippets=ocr_snippets,
            )
        verify_latency_ms = round(float(lat_s) + float(lat_v), 2)
        signal = build_selective_signal(
            question_vi=question_vi,
            ocr_snippets=ocr_snippets,
            retrieval_signals=retrieval_signals,
            source_count=len(images),
            mean_logprob=mean_logprob,
            sufficiency_label=suff_lbl,
            verification_label=ver_lbl,
        )
        should_ans, prob = self.selective_policy.should_answer(signal)
        return {
            "enabled": True,
            "variant": variant,
            "should_answer": should_ans,
            "score": prob,
            "threshold": self.selective_policy.threshold,
            "verify_latency_ms": verify_latency_ms,
            "signal": signal,
        }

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
        """Reuse loaded Qwen3-VL base/adapter weights for crops, reranking, sufficiency, or verification."""
        ev = threading.Event()
        spec = self._build_qa_cost_spec(
            task_kind="qa_multi"
            if (use_adapter and len(images) > 1)
            else ("qa_single" if use_adapter else "qa_verify"),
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

    def metadata(self) -> dict[str, Any]:
        eff_ret_sha = (
            self.effective_retrieval_config.adapter.sha256 if self.effective_retrieval_config.adapter else None
        )
        eff_qa_sha = self.effective_qa_config.adapter.sha256 if self.effective_qa_config.adapter else None
        return {
            "release_id": self.release_id,
            "config_hash": self.lock_spec.config_hash(),
            "active_generation": self.active_generation,
            "runtime_policy_id": self.runtime_policy.policy_id if self.runtime_policy else None,
            "runtime_policy_checksum": self.runtime_policy.checksum() if self.runtime_policy else None,
            "effective_patch_multiple": self.effective_qa_config.patch_multiple,
            "selective_enabled": self.selective_policy is not None,
            "retrieval_model_id": self.effective_retrieval_config.model_id,
            "retrieval_model_revision": self.effective_retrieval_config.model_revision,
            "base_retrieval_adapter_sha256": self.lock_spec.retrieval.adapter.sha256
            if self.lock_spec.retrieval.adapter
            else None,
            "effective_retrieval_adapter_sha256": eff_ret_sha,
            "retrieval_adapter_sha256": eff_ret_sha,
            "loaded_retrieval_adapter_sha256": self._retrieval.loaded_adapter_sha256
            if self._retrieval is not None
            else None,
            "retrieval_adapter_active": bool(self._retrieval.adapter_active) if self._retrieval is not None else False,
            "qa_model_id": self.effective_qa_config.model_id,
            "qa_model_revision": self.effective_qa_config.model_revision,
            "base_qa_adapter_sha256": self.lock_spec.qa.adapter.sha256 if self.lock_spec.qa.adapter else None,
            "effective_qa_adapter_sha256": eff_qa_sha,
            "qa_adapter_sha256": eff_qa_sha,
            "loaded_qa_adapter_sha256": self._qa.loaded_adapter_sha256 if self._qa is not None else None,
            "qa_adapter_active": bool(self._qa.adapter_active) if self._qa is not None else False,
            "embedding_dim": self.embedding_dim,
            "retrieval_loaded": self._retrieval is not None,
            "qa_loaded": self._qa is not None,
            "cost_model": self._scheduler.cost_model.snapshot(),
            **self.queue_stats(),
            "uptime_ts": round(time.time(), 2),
        }

    def shutdown(self) -> None:
        self._shutdown = True
        self._scheduler.shutdown()
        if self._retrieval is not None:
            self._retrieval.unload()
        if self._qa is not None:
            self._qa.unload()
