"""Overload accounting, seeded arrival traces, and failure/cancel/OOM controls."""

from __future__ import annotations

import gc
import random
import threading
import time
from typing import Any

import numpy as np

from src.vietmedia.serving.runtime import AIRuntime, InferenceQueueFullError, InferenceTimeoutError, RequestCostSpec


def compute_overload_metrics(
    *,
    offered: int,
    completed: int,
    rejected_capacity: int,
    rejected_deadline: int,
    timeout_queue: int,
    timeout_exec: int,
    failed_oom: int,
    failed_other: int,
    observation_window_s: float,
    slo_met: int,
    sustainable_budget_requests: int,
) -> dict[str, Any]:
    """Compute offered-load completion, SLO goodput, and independent overload rejection metrics."""
    rejected_total = rejected_capacity + rejected_deadline
    timeout_total = timeout_queue + timeout_exec
    failed_total = failed_oom + failed_other
    excess_offered = max(0, offered - max(0, sustainable_budget_requests))
    overload_rejection_rate = round(min(1.0, rejected_total / excess_offered), 4) if excess_offered > 0 else None
    unserved = max(0, offered - completed)
    unserved_rejection_rate = round(min(1.0, rejected_total / unserved), 4) if unserved > 0 else 1.0
    return {
        "offered": offered,
        "completed": completed,
        "rejected_capacity": rejected_capacity,
        "rejected_deadline": rejected_deadline,
        "rejected_total": rejected_total,
        "timeout_queue": timeout_queue,
        "timeout_exec": timeout_exec,
        "timeout_total": timeout_total,
        "failed_oom": failed_oom,
        "failed_other": failed_other,
        "failed_total": failed_total,
        "offered_load_success_rate": round(completed / max(offered, 1), 4),
        "slo_met": slo_met,
        "slo_goodput_rps": round(slo_met / max(observation_window_s, 1e-6), 4),
        "sustainable_budget_requests": sustainable_budget_requests,
        "excess_offered": excess_offered,
        "overload_rejection_rate": overload_rejection_rate,
        "unserved_rejection_rate": unserved_rejection_rate,
    }


def build_seeded_arrival_trace(duration_s: float, offered_rps: float, seed: int) -> list[tuple[float, int]]:
    """Pre-generate deterministic (offset_s, op_kind) trace so S0/S1/S2/S3 replay identical arrivals."""
    rng = random.Random(seed)
    trace: list[tuple[float, int]] = []
    t = 0.0
    idx = 0
    while t < duration_s:
        trace.append((round(t, 4), idx % 3))
        t += rng.expovariate(max(offered_rps, 0.05))
        idx += 1
    return trace


def check_failure_and_cancel_controls(rt: AIRuntime, torch_mod: Any) -> dict[str, Any]:
    """Test pre-exec timeout/cancel, mid-exec slot retention, overflow, injected OOM, and real GPU OOM."""
    started = threading.Event()
    release = threading.Event()
    timed_out = False
    overflow_rejected = False
    cancelled_pre_exec = False

    def _slow() -> str:
        started.set()
        release.wait(timeout=3.0)
        return "done"

    def _run_to() -> None:
        nonlocal timed_out
        try:
            rt._run_bounded(_slow, timeout_s=0.1, lane="qa")
        except InferenceTimeoutError:
            timed_out = True

    t1 = threading.Thread(target=_run_to)
    t1.start()
    started.wait(timeout=2.0)
    t1.join(timeout=2.0)
    slot_held = rt.queue_stats()["inflight"] == 1

    try:
        rt._run_bounded(
            lambda: "never_runs", timeout_s=0.05, lane="qa", cost_spec=RequestCostSpec(task_kind="qa_single")
        )
    except (InferenceTimeoutError, InferenceQueueFullError):
        cancelled_pre_exec = True

    cap = rt._max_concurrency + rt._max_queue
    waiters: list[threading.Thread] = []
    for _ in range(max(1, cap - 1)):

        def _w() -> None:
            try:
                rt._run_bounded(
                    lambda: "w", timeout_s=4.0, lane="retrieval", cost_spec=RequestCostSpec(task_kind="retrieval_text")
                )
            except (InferenceQueueFullError, InferenceTimeoutError):
                return

        tw = threading.Thread(target=_w)
        tw.start()
        waiters.append(tw)
    deadline = time.monotonic() + 1.5
    while rt.queue_stats()["inflight"] + rt.queue_stats()["queued"] < cap and time.monotonic() < deadline:
        time.sleep(0.01)
    try:
        rt._run_bounded(
            lambda: "overflow", timeout_s=1.0, lane="retrieval", cost_spec=RequestCostSpec(task_kind="retrieval_text")
        )
    except InferenceQueueFullError:
        overflow_rejected = True

    release.set()
    for tw in waiters:
        tw.join(timeout=4.0)

    injected_oom_caught = False
    try:

        def _boom() -> None:
            raise torch_mod.cuda.OutOfMemoryError("synthetic injected OOM probe")

        rt._run_bounded(_boom, timeout_s=5.0, lane="qa")
    except torch_mod.cuda.OutOfMemoryError:
        injected_oom_caught = True
        gc.collect()
        torch_mod.cuda.empty_cache()

    real_oom_caught = False
    try:

        def _real_oom() -> None:
            _ = torch_mod.empty((8 * 1024 * 1024 * 1024,), dtype=torch_mod.float32, device="cuda:0")

        rt._run_bounded(_real_oom, timeout_s=5.0, lane="qa")
    except torch_mod.cuda.OutOfMemoryError:
        real_oom_caught = True
        gc.collect()
        torch_mod.cuda.empty_cache()

    next_vec, _ = rt.encode_query_text("kiểm tra phục hồi sau OOM thật", use_cache=False)
    oom_recovered = (
        injected_oom_caught
        and real_oom_caught
        and next_vec.shape == (rt.embedding_dim,)
        and bool(np.isfinite(next_vec).all())
    )
    stats_after = rt.queue_stats()
    return {
        "timeout_raised": timed_out,
        "slot_held_until_exit": slot_held,
        "cancelled_pre_exec": cancelled_pre_exec,
        "queue_overflow_rejected": overflow_rejected,
        "injected_oom_caught": injected_oom_caught,
        "real_gpu_oom_caught": real_oom_caught,
        "oom_recovered": oom_recovered,
        "no_slot_leak": stats_after["inflight"] == 0 and stats_after["queued"] == 0,
        "stats_after": stats_after,
    }
