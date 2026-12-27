"""Request-cost model, scheduler errors, and internal task envelope for single-GPU serving."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

T = TypeVar("T")

VALID_POLICIES = frozenset({"bounded_fifo", "deadline_admission", "edf_dual_lane", "cost_aware_deadline"})


class InferenceTimeoutError(TimeoutError):
    """Raised when an AI inference call exceeds its single queue+execution deadline."""


class InferenceQueueFullError(RuntimeError):
    """Raised immediately when capacity or deadline-admission rejects an incoming request."""

    def __init__(self, message: str, *, reason: str = "capacity_full") -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class RequestCostSpec:
    """Features used to predict single-T4 execution time without GT leakage."""

    task_kind: str = "retrieval_text"
    num_images: int = 0
    crop_count: int = 0
    input_text_tokens: int = 0
    visual_tokens: int = 0
    total_pixels: int = 0
    max_new_tokens: int = 0


class RequestCostModel:
    """Conservative quantile-based latency estimator (Clockwork/DistServe/Tempo style)."""

    _DEFAULT_BASE_MS: dict[str, float] = {
        "generic": 20.0,
        "retrieval_text": 38.0,
        "retrieval_image": 120.0,
        "qa_single": 3100.0,
        "qa_multi": 4800.0,
        "qa_verify": 2150.0,
        "rerank_multimodal": 1200.0,
    }

    def __init__(
        self, safety_margin: float = 1.15, ema_alpha: float = 0.25, quantile: float = 0.90, window: int = 64
    ) -> None:
        self._lock = threading.Lock()
        self._safety_margin = max(1.0, float(safety_margin))
        self._ema_alpha = min(1.0, max(0.01, float(ema_alpha)))
        self._quantile = min(0.99, max(0.50, float(quantile)))
        self._window = max(8, int(window))
        self._base_ms: dict[str, float] = dict(self._DEFAULT_BASE_MS)
        self._history: dict[str, deque[float]] = {}
        self._obs_count: dict[str, int] = {}

    def predict_ms(self, spec: RequestCostSpec) -> float:
        with self._lock:
            hist = self._history.get(spec.task_kind)
            if hist and len(hist) >= 5:
                vals = sorted(hist)
                q_idx = min(len(vals) - 1, int(self._quantile * len(vals)))
                base = max(vals[q_idx], self._base_ms.get(spec.task_kind, vals[q_idx]) * 0.85)
            else:
                base = self._base_ms.get(spec.task_kind, 3100.0)
            margin = self._safety_margin
        return round((base + self._extra_component_ms(spec)) * margin, 2)

    @staticmethod
    def _extra_component_ms(spec: RequestCostSpec) -> float:
        if spec.task_kind.startswith("qa_"):
            extra = 0.0
            if spec.visual_tokens > 1000:
                extra += 0.9 * (spec.visual_tokens - 1000)
            elif spec.total_pixels > 1_000_000:
                extra += 0.0005 * (spec.total_pixels - 1_000_000)
            if spec.input_text_tokens > 256:
                extra += 0.4 * (spec.input_text_tokens - 256)
            extra += 350.0 * max(0, spec.num_images - 1)
            extra += 220.0 * max(0, spec.crop_count)
            if spec.max_new_tokens > 64:
                extra += 14.0 * min(spec.max_new_tokens - 64, 256)
            return extra
        if spec.task_kind == "rerank_multimodal":
            return 280.0 * max(0, spec.num_images) + 220.0 * max(0, spec.crop_count)
        if spec.task_kind == "retrieval_image" and spec.num_images > 1:
            return 85.0 * (spec.num_images - 1)
        return 0.0

    def observe(self, spec: RequestCostSpec, actual_exec_ms: float) -> None:
        if actual_exec_ms <= 0.0:
            return
        with self._lock:
            hist = self._history.setdefault(spec.task_kind, deque(maxlen=self._window))
            hist.append(float(actual_exec_ms))
            prev = self._base_ms.get(spec.task_kind, actual_exec_ms)
            n = self._obs_count.get(spec.task_kind, 0) + 1
            alpha = self._ema_alpha if n > 3 else 0.5
            eff_alpha = min(0.6, alpha * 1.6) if actual_exec_ms > prev else alpha
            self._base_ms[spec.task_kind] = round((1.0 - eff_alpha) * prev + eff_alpha * actual_exec_ms, 2)
            self._obs_count[spec.task_kind] = n

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            q_ms = {
                k: round(sorted(hist)[min(len(hist) - 1, int(self._quantile * len(hist)))], 2)
                for k, hist in self._history.items()
                if hist
            }
            return {
                "safety_margin": self._safety_margin,
                "quantile": self._quantile,
                "estimated_base_ms": dict(self._base_ms),
                "empirical_quantile_ms": q_ms,
                "observations": dict(self._obs_count),
            }


@dataclass
class ScheduledTask(Generic[T]):
    seq: int
    lane: str
    cost_spec: RequestCostSpec
    estimated_exec_ms: float
    t_enter: float
    deadline: float
    budget_s: float
    fn: Callable[[threading.Event], T]
    cancel_event: threading.Event = field(default_factory=threading.Event)
    done_event: threading.Event = field(default_factory=threading.Event)
    started: bool = False
    cancelled_pre_exec: bool = False
    result: T | None = None
    error: BaseException | None = None
    queue_wait_ms: float = 0.0
    exec_ms: float = 0.0
    outcome: str = "pending"
    observe_cost: bool = True
