"""Queue management, admission checks, and timing builders for DeadlineScheduler."""

from __future__ import annotations

import time
from collections import deque
from typing import Any

from .cost_model import InferenceQueueFullError, InferenceTimeoutError, ScheduledTask

COUNTER_KEYS = (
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


class TaskQueues:
    """Internal FIFO or dual-lane EDF queues with anti-starvation selection."""

    def __init__(self, *, dual_lane: bool, anti_starvation_max_retrieval: int) -> None:
        self.dual_lane = dual_lane
        self.anti_starvation_max_retrieval = max(1, anti_starvation_max_retrieval)
        self.fifo: deque[ScheduledTask[Any]] = deque()
        self.retrieval: list[ScheduledTask[Any]] = []
        self.qa: list[ScheduledTask[Any]] = []
        self.consecutive_retrieval = 0

    def count(self) -> int:
        return (len(self.retrieval) + len(self.qa)) if self.dual_lane else len(self.fifo)

    def push(self, lane: str, task: ScheduledTask[Any]) -> None:
        if self.dual_lane:
            (self.retrieval if lane == "retrieval" else self.qa).append(task)
        else:
            self.fifo.append(task)

    def remove(self, lane: str, task: ScheduledTask[Any]) -> None:
        target: Any = (self.retrieval if lane == "retrieval" else self.qa) if self.dual_lane else self.fifo
        if task in target:
            target.remove(task)

    def estimate_wait_ms(self, lane: str, inflight_started_at: dict[int, tuple[float, float]], max_conc: int) -> float:
        now = time.monotonic()
        est = sum(max(5.0, t_est - (now - t_start) * 1000.0) for t_start, t_est in inflight_started_at.values())
        if self.dual_lane:
            est += sum(t.estimated_exec_ms for t in self.retrieval)
            if lane != "retrieval":
                est += sum(t.estimated_exec_ms for t in self.qa)
        else:
            est += sum(t.estimated_exec_ms for t in self.fifo)
        return est / max(1, max_conc)

    def pop_next(self) -> ScheduledTask[Any] | None:
        if not self.dual_lane:
            return self.fifo.popleft() if self.fifo else None
        if not self.retrieval and not self.qa:
            return None
        self.retrieval.sort(key=lambda t: (t.deadline, t.seq))
        self.qa.sort(key=lambda t: (t.deadline, t.seq))
        if self.retrieval and not self.qa:
            self.consecutive_retrieval += 1
            return self.retrieval.pop(0)
        if not self.retrieval or self.consecutive_retrieval >= self.anti_starvation_max_retrieval:
            self.consecutive_retrieval = 0
            return self.qa.pop(0)
        if self.qa[0].deadline < self.retrieval[0].deadline:
            self.consecutive_retrieval = 0
            return self.qa.pop(0)
        self.consecutive_retrieval += 1
        return self.retrieval.pop(0)

    def drain_all(self) -> list[ScheduledTask[Any]]:
        pending = (list(self.retrieval) + list(self.qa)) if self.dual_lane else list(self.fifo)
        self.retrieval.clear()
        self.qa.clear()
        self.fifo.clear()
        return pending

    def lane_counts(self) -> tuple[int, int]:
        return (len(self.retrieval), len(self.qa)) if self.dual_lane else (0, len(self.fifo))


def build_call_timing(
    lane: str, outcome: str, queue_wait_ms: float, exec_ms: float, total_ms: float, est_ms: float, budget_s: float
) -> dict[str, Any]:
    """Build normalized per-call latency and SLO timing dictionary."""
    return {
        "lane": lane,
        "outcome": outcome,
        "queue_wait_ms": round(queue_wait_ms, 2),
        "exec_ms": round(exec_ms, 2),
        "total_ms": round(total_ms, 2),
        "estimated_exec_ms": round(est_ms, 2),
        "slo_budget_ms": round(budget_s * 1000.0, 2),
        "slo_met": outcome == "completed" and total_ms <= budget_s * 1000.0,
    }


def make_pre_exec_error(budget_s: float) -> InferenceTimeoutError:
    """Create standardized timeout/cancel error for expired queued requests."""
    return InferenceTimeoutError(f"Request expired or cancelled before GPU execution (budget={budget_s:.2f}s)")


def reject_with_counter(counters: dict[str, int], counter_key: str, message: str, reason: str) -> None:
    """Increment rejection counters and raise InferenceQueueFullError."""
    counters[counter_key] += 1
    counters["slo_missed"] += 1
    raise InferenceQueueFullError(message, reason=reason)
