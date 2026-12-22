"""Single-GPU deadline-aware scheduler, request-cost model, and exact-once slot lifecycle.

Inspired by Clockwork (OSDI 2020) predictable execution and DistServe (OSDI 2024) goodput:
- Separate lanes (`retrieval` vs `qa`) eliminate head-of-line blocking behind multi-second VLM
  generations while anti-starvation caps consecutive retrieval dispatches when QA is waiting.
- Dedicated GPU worker threads pull directly from the condition queue and check deadline /
  cancellation BEFORE promoting a request to inflight, eliminating the ThreadPoolExecutor
  `future.cancel()` slot-leak race by construction.
- Slot decrement happens strictly inside the worker thread's own `finally:` block, so caller
  timeout NEVER releases a GPU slot while CUDA kernels are still executing.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Generic, TypeVar

T = TypeVar("T")

VALID_POLICIES = frozenset({"bounded_fifo", "deadline_admission", "edf_dual_lane"})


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

    task_kind: str = "retrieval_text"  # retrieval_text | retrieval_image | qa_single | qa_multi | qa_verify
    num_images: int = 0
    total_pixels: int = 0
    max_new_tokens: int = 0


class RequestCostModel:
    """Conservative P95-biased linear cost model with online EMA refinement (Clockwork-style)."""

    # Default Tesla T4 priors seeded from measured single-T4 profiling (ba353ef255ca4caa & 6ff4c9f8fc6a4244).
    _DEFAULT_BASE_MS: dict[str, float] = {
        "generic": 20.0,
        "retrieval_text": 45.0,
        "retrieval_image": 160.0,
        "qa_single": 3200.0,
        "qa_multi": 5500.0,
        "qa_verify": 1600.0,
    }

    def __init__(self, safety_margin: float = 1.15, ema_alpha: float = 0.25) -> None:
        self._lock = threading.Lock()
        self._safety_margin = max(1.0, float(safety_margin))
        self._ema_alpha = min(1.0, max(0.01, float(ema_alpha)))
        self._base_ms: dict[str, float] = dict(self._DEFAULT_BASE_MS)
        self._obs_count: dict[str, int] = {}

    def predict_ms(self, spec: RequestCostSpec) -> float:
        with self._lock:
            base = self._base_ms.get(spec.task_kind, 3200.0)
            margin = self._safety_margin
        extra = 0.0
        if spec.task_kind.startswith("qa_"):
            # Scale gently with image count and pixel budget only when above single-image baseline.
            if spec.num_images > 1:
                extra += 450.0 * (spec.num_images - 1)
            if spec.total_pixels > 1_000_000:
                extra += 0.0004 * (spec.total_pixels - 1_000_000)
            if spec.max_new_tokens > 64:
                extra += 18.0 * min(spec.max_new_tokens - 64, 256)
        elif spec.task_kind == "retrieval_image" and spec.num_images > 1:
            extra += 140.0 * (spec.num_images - 1)
        return round((base + extra) * margin, 2)

    def observe(self, spec: RequestCostSpec, actual_exec_ms: float) -> None:
        if actual_exec_ms <= 0.0:
            return
        with self._lock:
            prev = self._base_ms.get(spec.task_kind, actual_exec_ms)
            n = self._obs_count.get(spec.task_kind, 0) + 1
            alpha = self._ema_alpha if n > 3 else 0.5
            # Asymmetric update: react faster upward to protect SLOs, decay slower downward.
            eff_alpha = min(0.6, alpha * 1.6) if actual_exec_ms > prev else alpha
            self._base_ms[spec.task_kind] = round((1.0 - eff_alpha) * prev + eff_alpha * actual_exec_ms, 2)
            self._obs_count[spec.task_kind] = n

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "safety_margin": self._safety_margin,
                "estimated_base_ms": dict(self._base_ms),
                "observations": dict(self._obs_count),
            }


@dataclass
class _ScheduledTask(Generic[T]):
    seq: int
    lane: str  # "retrieval" | "qa"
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


class DeadlineScheduler:
    """Thread-safe dedicated-worker scheduler supporting S0 FIFO, S2 admission, and S3 dual-lane EDF."""

    def __init__(
        self,
        *,
        policy: str = "edf_dual_lane",
        max_concurrency: int = 1,
        max_queue: int = 8,
        anti_starvation_max_retrieval: int = 4,
        cost_model: RequestCostModel | None = None,
        enable_cooperative_cancel: bool = True,
    ) -> None:
        if policy not in VALID_POLICIES:
            raise ValueError(f"Unsupported scheduler policy={policy!r}; expected {sorted(VALID_POLICIES)}")
        self.policy = policy
        self.max_concurrency = max(1, int(max_concurrency))
        self.max_queue = max(0, int(max_queue))
        self.anti_starvation_max_retrieval = max(1, int(anti_starvation_max_retrieval))
        self.cost_model = cost_model or RequestCostModel()
        self.enable_cooperative_cancel = bool(enable_cooperative_cancel)

        self._cond = threading.Condition()
        self._fifo_queue: deque[_ScheduledTask[Any]] = deque()
        self._retrieval_queue: list[_ScheduledTask[Any]] = []
        self._qa_queue: list[_ScheduledTask[Any]] = []
        self._consecutive_retrieval = 0
        self._seq = 0
        self._inflight = 0
        self._peak_inflight = 0
        self._inflight_est_remaining_ms = 0.0
        self._inflight_started_at: dict[int, tuple[float, float]] = {}
        self._shutdown = False
        self._fail_closed = False
        self._fail_closed_reason = ""
        self._counters: dict[str, int] = {
            "offered": 0,
            "admitted": 0,
            "completed": 0,
            "rejected_capacity": 0,
            "rejected_deadline": 0,
            "rejected_shutdown": 0,
            "timeout_queue": 0,
            "timeout_exec": 0,
            "cancelled_pre_exec": 0,
            "cancelled_exec": 0,
            "failed_oom": 0,
            "failed_other": 0,
            "slo_met": 0,
            "slo_missed": 0,
        }
        self._workers: list[threading.Thread] = [
            threading.Thread(target=self._worker_loop, name=f"vms-gpu-{i}", daemon=True)
            for i in range(self.max_concurrency)
        ]
        for t in self._workers:
            t.start()

    def _queued_count_locked(self) -> int:
        if self.policy == "edf_dual_lane":
            return len(self._retrieval_queue) + len(self._qa_queue)
        return len(self._fifo_queue)

    def _estimate_wait_ms_locked(self, lane: str) -> float:
        now = time.monotonic()
        est = 0.0
        for t_start, t_est_ms in self._inflight_started_at.values():
            elapsed_ms = (now - t_start) * 1000.0
            est += max(5.0, t_est_ms - elapsed_ms)
        if self.policy == "edf_dual_lane":
            if lane == "retrieval":
                est += sum(t.estimated_exec_ms for t in self._retrieval_queue)
            else:
                est += sum(t.estimated_exec_ms for t in self._retrieval_queue)
                est += sum(t.estimated_exec_ms for t in self._qa_queue)
        else:
            est += sum(t.estimated_exec_ms for t in self._fifo_queue)
        return est / max(1, self.max_concurrency)

    def _pop_next_locked(self) -> _ScheduledTask[Any] | None:
        if self.policy != "edf_dual_lane":
            if not self._fifo_queue:
                return None
            return self._fifo_queue.popleft()

        if not self._retrieval_queue and not self._qa_queue:
            return None

        # Sort both lanes by earliest deadline first (EDF), deterministic tie-break on arrival seq.
        self._retrieval_queue.sort(key=lambda t: (t.deadline, t.seq))
        self._qa_queue.sort(key=lambda t: (t.deadline, t.seq))

        if self._retrieval_queue and not self._qa_queue:
            self._consecutive_retrieval += 1
            return self._retrieval_queue.pop(0)
        if self._qa_queue and not self._retrieval_queue:
            self._consecutive_retrieval = 0
            return self._qa_queue.pop(0)

        # Anti-starvation: after N consecutive retrieval dispatches, force oldest/earliest QA next.
        if self._consecutive_retrieval >= self.anti_starvation_max_retrieval:
            self._consecutive_retrieval = 0
            return self._qa_queue.pop(0)

        # Otherwise protect whichever lane has the tighter deadline (retrieval normally wins fast ops).
        if self._qa_queue[0].deadline < self._retrieval_queue[0].deadline:
            self._consecutive_retrieval = 0
            return self._qa_queue.pop(0)
        self._consecutive_retrieval += 1
        return self._retrieval_queue.pop(0)

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._shutdown and self._queued_count_locked() == 0:
                    self._cond.wait(timeout=0.5)
                if self._shutdown and self._queued_count_locked() == 0:
                    return
                task = self._pop_next_locked()
                if task is None:
                    continue
                now = time.monotonic()
                if task.cancel_event.is_set() or now >= task.deadline:
                    task.cancelled_pre_exec = True
                    task.outcome = "cancelled_pre_exec" if task.cancel_event.is_set() else "timeout_queue"
                    task.error = InferenceTimeoutError(
                        f"Request expired or cancelled before GPU execution (budget={task.budget_s:.2f}s)"
                    )
                    self._counters["cancelled_pre_exec" if task.cancel_event.is_set() else "timeout_queue"] += 1
                    self._counters["slo_missed"] += 1
                    task.done_event.set()
                    self._cond.notify_all()
                    continue
                # Promote atomically to inflight strictly inside worker thread owning the slot.
                task.started = True
                task.queue_wait_ms = (now - task.t_enter) * 1000.0
                self._inflight += 1
                self._peak_inflight = max(self._peak_inflight, self._inflight)
                self._inflight_started_at[task.seq] = (now, task.estimated_exec_ms)

            t_exec0 = time.monotonic()
            try:
                res = task.fn(task.cancel_event)
                task.result = res
                if task.cancel_event.is_set():
                    task.outcome = "cancelled_exec"
                else:
                    task.outcome = "completed"
            except BaseException as exc:
                task.error = exc
                if "OutOfMemoryError" in type(exc).__name__ or "out of memory" in str(exc).lower():
                    task.outcome = "failed_oom"
                elif task.cancel_event.is_set():
                    task.outcome = "cancelled_exec"
                else:
                    task.outcome = "failed_other"
            finally:
                exec_ms = (time.monotonic() - t_exec0) * 1000.0
                task.exec_ms = exec_ms
                if task.outcome == "completed":
                    self.cost_model.observe(task.cost_spec, exec_ms)
                with self._cond:
                    self._inflight -= 1
                    self._inflight_started_at.pop(task.seq, None)
                    task.done_event.set()
                    self._cond.notify_all()

    def submit(
        self,
        fn: Callable[[threading.Event], T],
        *,
        lane: str = "qa",
        cost_spec: RequestCostSpec | None = None,
        timeout_s: float = 60.0,
        cancel_event: threading.Event | None = None,
    ) -> tuple[T, dict[str, Any]]:
        """Submit work with exact-once slot ownership; returns `(result, timing_dict)`."""
        if lane not in ("retrieval", "qa"):
            raise ValueError(f"Invalid lane={lane!r}")
        spec = cost_spec or RequestCostSpec(task_kind="generic")
        est_ms = self.cost_model.predict_ms(spec)
        budget_s = max(0.001, float(timeout_s))
        t_enter = time.monotonic()
        deadline = t_enter + budget_s
        max_total = self.max_concurrency + self.max_queue
        caller_cancel = cancel_event if cancel_event is not None else threading.Event()

        with self._cond:
            self._counters["offered"] += 1
            if self._shutdown or self._fail_closed:
                self._counters["rejected_shutdown"] += 1
                self._counters["slo_missed"] += 1
                reason = self._fail_closed_reason or "shutting_down"
                raise InferenceQueueFullError(f"AI runtime unavailable: {reason}", reason=reason)

            queued_now = self._queued_count_locked()
            if self._inflight + queued_now >= max_total:
                self._counters["rejected_capacity"] += 1
                self._counters["slo_missed"] += 1
                raise InferenceQueueFullError(
                    f"AI queue saturated (inflight={self._inflight}, queued={queued_now}, capacity={max_total})",
                    reason="capacity_full",
                )

            if self.policy in ("deadline_admission", "edf_dual_lane"):
                est_wait_ms = self._estimate_wait_ms_locked(lane)
                remaining_ms = budget_s * 1000.0
                # Only reject when predicted completion clearly violates caller's deadline budget.
                if est_wait_ms + est_ms > remaining_ms:
                    self._counters["rejected_deadline"] += 1
                    self._counters["slo_missed"] += 1
                    raise InferenceQueueFullError(
                        f"Deadline admission rejected (est_wait={est_wait_ms:.0f}ms + est_exec={est_ms:.0f}ms > budget={remaining_ms:.0f}ms)",
                        reason="deadline_admission_rejected",
                    )

            self._seq += 1
            task: _ScheduledTask[T] = _ScheduledTask(
                seq=self._seq,
                lane=lane,
                cost_spec=spec,
                estimated_exec_ms=est_ms,
                t_enter=t_enter,
                deadline=deadline,
                budget_s=budget_s,
                fn=fn,
                cancel_event=caller_cancel,
            )
            if self.policy == "edf_dual_lane":
                if lane == "retrieval":
                    self._retrieval_queue.append(task)
                else:
                    self._qa_queue.append(task)
            else:
                self._fifo_queue.append(task)
            self._counters["admitted"] += 1
            self._cond.notify()

        remaining = deadline - time.monotonic()
        finished = task.done_event.wait(timeout=max(0.0, remaining))
        total_ms = (time.monotonic() - t_enter) * 1000.0

        if not finished:
            # Caller timed out: request cooperative cancellation if enabled, NEVER release GPU slot early.
            if self.enable_cooperative_cancel:
                task.cancel_event.set()
            with self._cond:
                started = task.started
                # If still queued (never started), remove cleanly so it cannot run uselessly later.
                if not started:
                    if self.policy == "edf_dual_lane":
                        q = self._retrieval_queue if lane == "retrieval" else self._qa_queue
                        if task in q:
                            q.remove(task)
                    else:
                        if task in self._fifo_queue:
                            self._fifo_queue.remove(task)
                    task.cancelled_pre_exec = True
                    task.outcome = "timeout_queue"
                    self._counters["timeout_queue"] += 1
                else:
                    task.outcome = "timeout_exec"
                    self._counters["timeout_exec"] += 1
                self._counters["slo_missed"] += 1
            raise InferenceTimeoutError(
                f"Inference timed out after {budget_s:.2f}s (started={started}, lane={lane})"
            )

        timing = {
            "lane": lane,
            "outcome": task.outcome,
            "queue_wait_ms": round(task.queue_wait_ms, 2),
            "exec_ms": round(task.exec_ms, 2),
            "total_ms": round(total_ms, 2),
            "estimated_exec_ms": round(est_ms, 2),
            "slo_budget_ms": round(budget_s * 1000.0, 2),
            "slo_met": task.outcome == "completed" and total_ms <= budget_s * 1000.0,
        }

        if task.error is not None:
            if not task.cancelled_pre_exec:
                with self._cond:
                    if task.outcome == "failed_oom":
                        self._counters["failed_oom"] += 1
                    elif task.outcome == "cancelled_exec":
                        self._counters["cancelled_exec"] += 1
                    else:
                        self._counters["failed_other"] += 1
                    self._counters["slo_missed"] += 1
            raise task.error

        with self._cond:
            self._counters["completed"] += 1
            if timing["slo_met"]:
                self._counters["slo_met"] += 1
            else:
                self._counters["slo_missed"] += 1
        return task.result, timing  # type: ignore[return-value]

    def set_fail_closed(self, reason: str) -> None:
        with self._cond:
            self._fail_closed = True
            self._fail_closed_reason = reason
            self._cond.notify_all()

    def clear_fail_closed(self) -> None:
        with self._cond:
            self._fail_closed = False
            self._fail_closed_reason = ""

    def queue_stats(self) -> dict[str, Any]:
        with self._cond:
            q_ret = len(self._retrieval_queue) if self.policy == "edf_dual_lane" else 0
            q_qa = len(self._qa_queue) if self.policy == "edf_dual_lane" else len(self._fifo_queue)
            return {
                "policy": self.policy,
                "inflight": self._inflight,
                "peak_inflight": self._peak_inflight,
                "queued": q_ret + q_qa,
                "queued_retrieval": q_ret,
                "queued_qa": q_qa,
                "max_concurrency": self.max_concurrency,
                "max_queue": self.max_queue,
                "fail_closed": self._fail_closed,
                "counters": dict(self._counters),
            }

    def reset_counters(self) -> None:
        with self._cond:
            for k in self._counters:
                self._counters[k] = 0
            self._peak_inflight = self._inflight

    def shutdown(self, wait_timeout_s: float = 5.0) -> None:
        with self._cond:
            self._shutdown = True
            # Fail any waiting queued requests cleanly instead of leaving callers hung.
            pending = (
                list(self._retrieval_queue) + list(self._qa_queue)
                if self.policy == "edf_dual_lane"
                else list(self._fifo_queue)
            )
            self._retrieval_queue.clear()
            self._qa_queue.clear()
            self._fifo_queue.clear()
            for task in pending:
                task.cancelled_pre_exec = True
                task.outcome = "cancelled_pre_exec"
                task.error = InferenceQueueFullError("AI runtime is shutting down", reason="shutting_down")
                task.done_event.set()
            self._cond.notify_all()
        deadline = time.monotonic() + max(0.1, wait_timeout_s)
        for t in self._workers:
            rem = max(0.0, deadline - time.monotonic())
            t.join(timeout=rem)
