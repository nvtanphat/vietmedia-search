"""Single-GPU deadline-aware scheduler with exact-once slot lifecycle.

Inspired by Clockwork (OSDI 2020) predictable execution and DistServe (OSDI 2024) goodput:
- Separate lanes (`retrieval` vs `qa`) prevent head-of-line blocking behind multi-second VLM calls.
- Dedicated GPU worker threads check deadline/cancellation before promoting a task to inflight.
- Slot decrement occurs strictly inside the worker thread's `finally:` block.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any, TypeVar

from .cost_model import (
    VALID_POLICIES,
    InferenceQueueFullError,
    InferenceTimeoutError,
    RequestCostModel,
    RequestCostSpec,
    ScheduledTask,
)

T = TypeVar("T")

__all__ = [
    "VALID_POLICIES",
    "DeadlineScheduler",
    "InferenceQueueFullError",
    "InferenceTimeoutError",
    "RequestCostModel",
    "RequestCostSpec",
]

_COUNTER_KEYS = (
    "offered",
    "admitted",
    "completed",
    "rejected_capacity",
    "rejected_deadline",
    "rejected_shutdown",
    "timeout_queue",
    "timeout_exec",
    "cancelled_pre_exec",
    "cancelled_exec",
    "failed_oom",
    "failed_other",
    "slo_met",
    "slo_missed",
)


class DeadlineScheduler:
    """Thread-safe dedicated-worker scheduler supporting FIFO, admission, and dual-lane EDF."""

    def __init__(
        self,
        *,
        policy: str = "edf_dual_lane",
        max_concurrency: int = 1,
        max_queue: int = 8,
        anti_starvation_max_retrieval: int = 4,
        cost_model: RequestCostModel | None = None,
        enable_cooperative_cancel: bool = True,
        memory_probe: Callable[[], float] | None = None,
        max_memory_reserved_ratio: float = 0.90,
    ) -> None:
        if policy not in VALID_POLICIES:
            raise ValueError(f"Unsupported scheduler policy={policy!r}; expected {sorted(VALID_POLICIES)}")
        self.policy = policy
        self.max_concurrency = max(1, int(max_concurrency))
        self.max_queue = max(0, int(max_queue))
        self.anti_starvation_max_retrieval = max(1, int(anti_starvation_max_retrieval))
        self.cost_model = cost_model or RequestCostModel()
        self.enable_cooperative_cancel = bool(enable_cooperative_cancel)
        self._memory_probe = memory_probe
        self._max_memory_reserved_ratio = float(max_memory_reserved_ratio)

        self._cond = threading.Condition()
        self._fifo_queue: deque[ScheduledTask[Any]] = deque()
        self._retrieval_queue: list[ScheduledTask[Any]] = []
        self._qa_queue: list[ScheduledTask[Any]] = []
        self._consecutive_retrieval = 0
        self._seq = 0
        self._inflight = 0
        self._peak_inflight = 0
        self._inflight_started_at: dict[int, tuple[float, float]] = {}
        self._shutdown = False
        self._fail_closed = False
        self._fail_closed_reason = ""
        self._counters: dict[str, int] = dict.fromkeys(_COUNTER_KEYS, 0)
        self._workers = [
            threading.Thread(target=self._worker_loop, name=f"vms-gpu-{i}", daemon=True)
            for i in range(self.max_concurrency)
        ]
        for t in self._workers:
            t.start()

    def _is_dual_lane(self) -> bool:
        return self.policy in ("edf_dual_lane", "cost_aware_deadline")

    def _queued_count_locked(self) -> int:
        if self._is_dual_lane():
            return len(self._retrieval_queue) + len(self._qa_queue)
        return len(self._fifo_queue)

    def _estimate_wait_ms_locked(self, lane: str) -> float:
        now = time.monotonic()
        est = sum(max(5.0, t_est - (now - t_start) * 1000.0) for t_start, t_est in self._inflight_started_at.values())
        if self._is_dual_lane():
            est += sum(t.estimated_exec_ms for t in self._retrieval_queue)
            if lane != "retrieval":
                est += sum(t.estimated_exec_ms for t in self._qa_queue)
        else:
            est += sum(t.estimated_exec_ms for t in self._fifo_queue)
        return est / max(1, self.max_concurrency)

    def _pop_next_locked(self) -> ScheduledTask[Any] | None:
        if not self._is_dual_lane():
            return self._fifo_queue.popleft() if self._fifo_queue else None
        if not self._retrieval_queue and not self._qa_queue:
            return None
        self._retrieval_queue.sort(key=lambda t: (t.deadline, t.seq))
        self._qa_queue.sort(key=lambda t: (t.deadline, t.seq))
        if self._retrieval_queue and not self._qa_queue:
            self._consecutive_retrieval += 1
            return self._retrieval_queue.pop(0)
        if self._qa_queue and not self._retrieval_queue:
            self._consecutive_retrieval = 0
            return self._qa_queue.pop(0)
        if self._consecutive_retrieval >= self.anti_starvation_max_retrieval:
            self._consecutive_retrieval = 0
            return self._qa_queue.pop(0)
        if self._qa_queue[0].deadline < self._retrieval_queue[0].deadline:
            self._consecutive_retrieval = 0
            return self._qa_queue.pop(0)
        self._consecutive_retrieval += 1
        return self._retrieval_queue.pop(0)

    def _expire_pre_exec_locked(self, task: ScheduledTask[Any]) -> None:
        task.cancelled_pre_exec = True
        key = "cancelled_pre_exec" if task.cancel_event.is_set() else "timeout_queue"
        task.outcome = key
        task.error = InferenceTimeoutError(
            f"Request expired or cancelled before GPU execution (budget={task.budget_s:.2f}s)"
        )
        self._counters[key] += 1
        self._counters["slo_missed"] += 1
        task.done_event.set()
        self._cond.notify_all()

    def _execute_task(self, task: ScheduledTask[Any]) -> None:
        t_exec0 = time.monotonic()
        try:
            task.result = task.fn(task.cancel_event)
            task.outcome = "cancelled_exec" if task.cancel_event.is_set() else "completed"
        except BaseException as exc:
            task.error = exc
            if "OutOfMemoryError" in type(exc).__name__ or "out of memory" in str(exc).lower():
                task.outcome = "failed_oom"
            elif task.cancel_event.is_set():
                task.outcome = "cancelled_exec"
            else:
                task.outcome = "failed_other"
        finally:
            task.exec_ms = (time.monotonic() - t_exec0) * 1000.0
            if task.outcome == "completed":
                self.cost_model.observe(task.cost_spec, task.exec_ms)
            with self._cond:
                self._inflight -= 1
                self._inflight_started_at.pop(task.seq, None)
                task.done_event.set()
                self._cond.notify_all()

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
                    self._expire_pre_exec_locked(task)
                    continue
                task.started = True
                task.queue_wait_ms = (now - task.t_enter) * 1000.0
                self._inflight += 1
                self._peak_inflight = max(self._peak_inflight, self._inflight)
                self._inflight_started_at[task.seq] = (now, task.estimated_exec_ms)
            self._execute_task(task)

    def _check_admission_locked(self, lane: str, est_ms: float, deadline: float, now: float) -> None:
        if self._shutdown or self._fail_closed:
            self._counters["rejected_shutdown"] += 1
            self._counters["slo_missed"] += 1
            reason = self._fail_closed_reason or "shutting_down"
            raise InferenceQueueFullError(f"AI runtime unavailable: {reason}", reason=reason)
        if self.policy == "cost_aware_deadline" and lane == "qa" and self._memory_probe is not None:
            mem_ratio = float(self._memory_probe())
            if mem_ratio >= self._max_memory_reserved_ratio:
                self._counters["rejected_capacity"] += 1
                self._counters["slo_missed"] += 1
                raise InferenceQueueFullError(
                    f"Memory-aware admission rejected (reserved_ratio={mem_ratio:.3f} >= {self._max_memory_reserved_ratio:.3f})",
                    reason="memory_pressure",
                )
        max_total = self.max_concurrency + self.max_queue
        queued_now = self._queued_count_locked()
        if self._inflight + queued_now >= max_total:
            self._counters["rejected_capacity"] += 1
            self._counters["slo_missed"] += 1
            raise InferenceQueueFullError(
                f"AI queue saturated (inflight={self._inflight}, queued={queued_now}, capacity={max_total})",
                reason="capacity_full",
            )
        if self.policy in ("deadline_admission", "edf_dual_lane", "cost_aware_deadline"):
            est_wait_ms = self._estimate_wait_ms_locked(lane)
            remaining_ms = max(0.0, (deadline - now) * 1000.0)
            if est_wait_ms + est_ms > remaining_ms:
                self._counters["rejected_deadline"] += 1
                self._counters["slo_missed"] += 1
                raise InferenceQueueFullError(
                    f"Deadline admission rejected (est_wait={est_wait_ms:.0f}ms + est_exec={est_ms:.0f}ms > rem={remaining_ms:.0f}ms)",
                    reason="deadline_admission_rejected",
                )

    def _handle_timeout(self, task: ScheduledTask[T], lane: str, budget_s: float) -> None:
        if self.enable_cooperative_cancel:
            task.cancel_event.set()
        with self._cond:
            started = task.started
            if not started:
                target_q: Any = (
                    (self._retrieval_queue if lane == "retrieval" else self._qa_queue)
                    if self._is_dual_lane()
                    else self._fifo_queue
                )
                if task in target_q:
                    target_q.remove(task)
                task.cancelled_pre_exec = True
                task.outcome = "timeout_queue"
                self._counters["timeout_queue"] += 1
            else:
                task.outcome = "timeout_exec"
                self._counters["timeout_exec"] += 1
            self._counters["slo_missed"] += 1
        raise InferenceTimeoutError(f"Inference timed out after {budget_s:.2f}s (started={started}, lane={lane})")

    def submit(
        self,
        fn: Callable[[threading.Event], T],
        *,
        lane: str = "qa",
        cost_spec: RequestCostSpec | None = None,
        timeout_s: float = 60.0,
        cancel_event: threading.Event | None = None,
        offered_at: float | None = None,
    ) -> tuple[T, dict[str, Any]]:
        """Submit work with exact-once slot ownership; queue wait is measured from true `offered_at`."""
        if lane not in ("retrieval", "qa"):
            raise ValueError(f"Invalid lane={lane!r}")
        spec = cost_spec or RequestCostSpec(task_kind="generic")
        est_ms = self.cost_model.predict_ms(spec)
        budget_s = max(0.001, float(timeout_s))
        now = time.monotonic()
        t_enter = float(offered_at) if offered_at is not None else now
        deadline = t_enter + budget_s
        caller_cancel = cancel_event if cancel_event is not None else threading.Event()

        with self._cond:
            self._counters["offered"] += 1
            self._check_admission_locked(lane, est_ms, deadline, now)
            self._seq += 1
            task: ScheduledTask[T] = ScheduledTask(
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
            if self._is_dual_lane():
                (self._retrieval_queue if lane == "retrieval" else self._qa_queue).append(task)
            else:
                self._fifo_queue.append(task)
            self._counters["admitted"] += 1
            self._cond.notify()

        if not task.done_event.wait(timeout=max(0.0, deadline - time.monotonic())):
            self._handle_timeout(task, lane, budget_s)

        total_ms = (time.monotonic() - t_enter) * 1000.0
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
                    key = task.outcome if task.outcome in ("failed_oom", "cancelled_exec") else "failed_other"
                    self._counters[key] += 1
                    self._counters["slo_missed"] += 1
            raise task.error
        with self._cond:
            self._counters["completed"] += 1
            self._counters["slo_met" if timing["slo_met"] else "slo_missed"] += 1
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
            q_ret = len(self._retrieval_queue) if self._is_dual_lane() else 0
            q_qa = len(self._qa_queue) if self._is_dual_lane() else len(self._fifo_queue)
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
            pending = (
                list(self._retrieval_queue) + list(self._qa_queue) if self._is_dual_lane() else list(self._fifo_queue)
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
            t.join(timeout=max(0.0, deadline - time.monotonic()))
