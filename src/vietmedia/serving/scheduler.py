"""Single-GPU deadline-aware scheduler with exact-once slot lifecycle."""

from __future__ import annotations

import threading
import time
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
from .queue_policy import COUNTER_KEYS, TaskQueues, build_call_timing, make_pre_exec_error, reject_with_counter

T = TypeVar("T")

__all__ = ["VALID_POLICIES", "DeadlineScheduler", "InferenceQueueFullError",
           "InferenceTimeoutError", "RequestCostModel", "RequestCostSpec"]  # fmt: skip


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
        self._queues = TaskQueues(
            dual_lane=policy in ("edf_dual_lane", "cost_aware_deadline"),
            anti_starvation_max_retrieval=self.anti_starvation_max_retrieval,
        )
        self._seq = 0
        self._inflight = 0
        self._peak_inflight = 0
        self._inflight_started_at: dict[int, tuple[float, float]] = {}
        self._shutdown = False
        self._fail_closed = False
        self._fail_closed_reason = ""
        self._counters: dict[str, int] = dict.fromkeys(COUNTER_KEYS, 0)
        self._workers = self._start_workers()

    def _start_workers(self) -> list[threading.Thread]:
        workers = [
            threading.Thread(target=self._worker_loop, name=f"vms-gpu-{i}", daemon=True)
            for i in range(self.max_concurrency)
        ]
        for t in workers:
            t.start()
        return workers

    def _expire_pre_exec_locked(self, task: ScheduledTask[Any]) -> None:
        task.cancelled_pre_exec = True
        key = "cancelled_pre_exec" if task.cancel_event.is_set() else "timeout_queue"
        task.outcome = key
        task.error = make_pre_exec_error(task.budget_s)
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
            is_oom = "OutOfMemoryError" in type(exc).__name__ or "out of memory" in str(exc).lower()
            task.outcome = (
                "failed_oom" if is_oom else ("cancelled_exec" if task.cancel_event.is_set() else "failed_other")
            )
        finally:
            task.exec_ms = (time.monotonic() - t_exec0) * 1000.0
            if task.outcome == "completed" and task.observe_cost:
                self.cost_model.observe(task.cost_spec, task.exec_ms)
            with self._cond:
                self._inflight -= 1
                self._inflight_started_at.pop(task.seq, None)
                task.done_event.set()
                self._cond.notify_all()

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._shutdown and self._queues.count() == 0:
                    self._cond.wait(timeout=0.5)
                if self._shutdown and self._queues.count() == 0:
                    return
                task = self._queues.pop_next()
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

    def _check_memory_pressure_locked(self, lane: str) -> None:
        if self.policy != "cost_aware_deadline" or lane != "qa" or self._memory_probe is None:
            return
        mem_ratio = float(self._memory_probe())
        if mem_ratio >= self._max_memory_reserved_ratio:
            reject_with_counter(
                self._counters,
                "rejected_capacity",
                f"Memory-aware admission rejected (reserved_ratio={mem_ratio:.3f} >= {self._max_memory_reserved_ratio:.3f})",
                "memory_pressure",
            )

    def _check_admission_locked(self, lane: str, est_ms: float, deadline: float, now: float) -> None:
        if self._shutdown or self._fail_closed:
            reason = self._fail_closed_reason or "shutting_down"
            reject_with_counter(self._counters, "rejected_shutdown", f"AI runtime unavailable: {reason}", reason)
        self._check_memory_pressure_locked(lane)
        max_total = self.max_concurrency + self.max_queue
        queued_now = self._queues.count()
        if self._inflight + queued_now >= max_total:
            reject_with_counter(
                self._counters,
                "rejected_capacity",
                f"AI queue saturated (inflight={self._inflight}, queued={queued_now}, capacity={max_total})",
                "capacity_full",
            )
        if self.policy in ("deadline_admission", "edf_dual_lane", "cost_aware_deadline"):
            est_wait_ms = self._queues.estimate_wait_ms(lane, self._inflight_started_at, self.max_concurrency)
            remaining_ms = max(0.0, (deadline - now) * 1000.0)
            if est_wait_ms + est_ms > remaining_ms:
                reject_with_counter(
                    self._counters,
                    "rejected_deadline",
                    f"Deadline admission rejected (est_wait={est_wait_ms:.0f}ms + est_exec={est_ms:.0f}ms > rem={remaining_ms:.0f}ms)",
                    "deadline_admission_rejected",
                )

    def _handle_timeout(self, task: ScheduledTask[T], lane: str, budget_s: float) -> None:
        if self.enable_cooperative_cancel:
            task.cancel_event.set()
        with self._cond:
            started = task.started
            if not started:
                self._queues.remove(lane, task)
                task.cancelled_pre_exec = True
                task.outcome = "timeout_queue"
                self._counters["timeout_queue"] += 1
            else:
                task.outcome = "timeout_exec"
                self._counters["timeout_exec"] += 1
            self._counters["slo_missed"] += 1
        raise InferenceTimeoutError(f"Inference timed out after {budget_s:.2f}s (started={started}, lane={lane})")

    def _enqueue_locked(
        self,
        fn: Callable[[threading.Event], T],
        lane: str,
        spec: RequestCostSpec,
        budget_s: float,
        cancel_event: threading.Event | None,
        t_enter: float,
        deadline: float,
        observe_cost: bool = True,
    ) -> tuple[ScheduledTask[T], float]:
        est_ms = self.cost_model.predict_ms(spec)
        self._counters["offered"] += 1
        self._check_admission_locked(lane, est_ms, deadline, time.monotonic())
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
            cancel_event=cancel_event or threading.Event(),
            observe_cost=observe_cost,
        )
        self._queues.push(lane, task)
        self._counters["admitted"] += 1
        self._cond.notify()
        return task, est_ms

    def _record_task_outcome(self, task: ScheduledTask[T], timing: dict[str, Any]) -> None:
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

    def submit(
        self,
        fn: Callable[[threading.Event], T],
        *,
        lane: str = "qa",
        cost_spec: RequestCostSpec | None = None,
        timeout_s: float = 60.0,
        cancel_event: threading.Event | None = None,
        offered_at: float | None = None,
        observe_cost: bool = True,
    ) -> tuple[T, dict[str, Any]]:
        """Submit work with exact-once slot ownership; queue wait is measured from true `offered_at`."""
        if lane not in ("retrieval", "qa"):
            raise ValueError(f"Invalid lane={lane!r}")
        spec = cost_spec or RequestCostSpec(task_kind="generic")
        budget_s = max(0.001, float(timeout_s))
        t_enter = float(offered_at) if offered_at is not None else time.monotonic()
        deadline = t_enter + budget_s
        with self._cond:
            task, est_ms = self._enqueue_locked(
                fn, lane, spec, budget_s, cancel_event, t_enter, deadline, observe_cost=observe_cost
            )
        if not task.done_event.wait(timeout=max(0.0, deadline - time.monotonic())):
            self._handle_timeout(task, lane, budget_s)
        tot_ms = (time.monotonic() - t_enter) * 1000.0
        timing = build_call_timing(lane, task.outcome, task.queue_wait_ms, task.exec_ms, tot_ms, est_ms, budget_s)
        self._record_task_outcome(task, timing)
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
            q_ret, q_qa = self._queues.lane_counts()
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
            for task in self._queues.drain_all():
                task.cancelled_pre_exec, task.outcome = True, "cancelled_pre_exec"
                task.error = InferenceQueueFullError("AI runtime is shutting down", reason="shutting_down")
                task.done_event.set()
            self._cond.notify_all()
        deadline = time.monotonic() + max(0.1, wait_timeout_s)
        for t in self._workers:
            t.join(timeout=max(0.0, deadline - time.monotonic()))
