"""Overload accounting, seeded arrival traces, and failure/cancel/OOM controls."""

from __future__ import annotations

import gc
import random
import threading
import time
from typing import Any

import numpy as np

from src.vietmedia.serving.runtime import AIRuntime, InferenceQueueFullError, InferenceTimeoutError, RequestCostSpec

from .common import THRESHOLDS, gate


def _build_overload_and_mem_gates(
    open_res: dict[str, Any],
    rps_source: str,
    eff_rps: float,
    early_mb: float,
    late_mb: float,
    growth_ratio: float,
    final_stats: dict[str, Any],
) -> list[dict[str, Any]]:
    ov_rate = open_res["overload_rejection_rate"]
    no_leak = final_stats["inflight"] == 0 and final_stats["queued"] == 0
    ov_ok = None if ov_rate is None else ov_rate >= THRESHOLDS["overload_rejection_rate_min"]
    ov_note = (
        f"fixed_window=90s rps_src={rps_source} sust_rps={eff_rps} excess={open_res['excess_offered']} "
        f"rejected={open_res['rejected_total']} unserved_rej={open_res['unserved_rejection_rate']} timeout={open_res['timeout_total']}"
    )
    slot_det = {"inflight": final_stats["inflight"], "queued": final_stats["queued"]}
    return [
        gate(
            "overload_controlled_rejection_open_loop",
            ov_ok,
            ov_rate,
            THRESHOLDS["overload_rejection_rate_min"],
            note=ov_note,
        ),
        gate(
            "post_warmup_memory_growth_ratio",
            growth_ratio <= THRESHOLDS["memory_growth_ratio_max"],
            round(growth_ratio, 4),
            THRESHOLDS["memory_growth_ratio_max"],
            note=f"early_median={early_mb:.1f}MB late_median={late_mb:.1f}MB",
        ),
        gate("no_slot_leak_after_stress", no_leak, slot_det, {"inflight": 0, "queued": 0}),
    ]


def build_stress_gates(
    total_stress_s: float,
    op_sr: float,
    op_completed: int,
    op_offered: int,
    open_res: dict[str, Any],
    rps_source: str,
    eff_rps: float,
    early_mb: float,
    late_mb: float,
    growth_ratio: float,
    final_stats: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build acceptance gates for sustained single-T4 stress testing."""
    return [
        gate(
            "sustained_duration_s",
            total_stress_s >= THRESHOLDS["stress_min_duration_s"],
            total_stress_s,
            THRESHOLDS["stress_min_duration_s"],
        ),
        gate(
            "operating_load_c4_success_rate",
            op_sr >= THRESHOLDS["operating_load_success_rate_min"],
            round(op_sr, 4),
            THRESHOLDS["operating_load_success_rate_min"],
            note=f"declared_operating_load=c<=4 ({op_completed}/{op_offered})",
        ),
        *_build_overload_and_mem_gates(open_res, rps_source, eff_rps, early_mb, late_mb, growth_ratio, final_stats),
    ]


def assemble_stress_report(
    torch_mod: Any,
    final_stats: dict[str, Any],
    eff_rps: float,
    rps_source: str,
    total_stress_s: float,
    op_sr: float,
    stages: dict[str, Any],
    mem_samples: list[float],
    early_mb: float,
    late_mb: float,
    growth_ratio: float,
) -> dict[str, Any]:
    """Assemble structured stress test report dictionary."""
    return {
        "single_gpu_visible_devices": torch_mod.cuda.device_count(),
        "scheduler_policy": final_stats.get("policy"),
        "sustainable_rps_estimate": eff_rps,
        "sustainable_rps_source": rps_source,
        "sustained_duration_s": total_stress_s,
        "operating_load_success_rate": round(op_sr, 4),
        "stages": stages,
        "memory_growth": {
            "samples": len(mem_samples),
            "early_median_mb": round(early_mb, 1),
            "late_median_mb": round(late_mb, 1),
            "growth_ratio": round(growth_ratio, 4),
        },
    }


def _compute_overload_rates(
    offered: int, completed: int, rejected_total: int, sustainable_budget_requests: int
) -> tuple[int, float | None, float]:
    excess_offered = max(0, offered - max(0, sustainable_budget_requests))
    overload_rejection_rate = round(min(1.0, rejected_total / excess_offered), 4) if excess_offered > 0 else None
    unserved = max(0, offered - completed)
    unserved_rejection_rate = round(min(1.0, rejected_total / unserved), 4) if unserved > 0 else 1.0
    return excess_offered, overload_rejection_rate, unserved_rejection_rate


def compute_overload_metrics(**kw: Any) -> dict[str, Any]:
    """Compute offered-load completion, SLO goodput, and independent overload rejection metrics."""
    offered, completed = int(kw["offered"]), int(kw["completed"])
    obs_s, slo_met = float(kw["observation_window_s"]), int(kw["slo_met"])
    sust_budget = int(kw["sustainable_budget_requests"])
    rej_cap, rej_dl = int(kw["rejected_capacity"]), int(kw["rejected_deadline"])
    to_q, to_e = int(kw["timeout_queue"]), int(kw["timeout_exec"])
    f_oom, f_oth = int(kw["failed_oom"]), int(kw["failed_other"])
    rej_tot, to_tot, f_tot = rej_cap + rej_dl, to_q + to_e, f_oom + f_oth
    excess, ov_rate, uns_rate = _compute_overload_rates(offered, completed, rej_tot, sust_budget)
    return {
        "offered": offered,
        "completed": completed,
        "rejected_capacity": rej_cap,
        "rejected_deadline": rej_dl,
        "rejected_total": rej_tot,
        "timeout_queue": to_q,
        "timeout_exec": to_e,
        "timeout_total": to_tot,
        "failed_oom": f_oom,
        "failed_other": f_oth,
        "failed_total": f_tot,
        "offered_load_success_rate": round(completed / max(offered, 1), 4),
        "slo_met": slo_met,
        "slo_goodput_rps": round(slo_met / max(obs_s, 1e-6), 4),
        "sustainable_budget_requests": sust_budget,
        "excess_offered": excess,
        "overload_rejection_rate": ov_rate,
        "unserved_rejection_rate": uns_rate,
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


def _probe_oom_recovery(rt: AIRuntime, torch_mod: Any) -> tuple[bool, bool, bool]:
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
    recovered = (
        injected_oom_caught
        and real_oom_caught
        and next_vec.shape == (rt.embedding_dim,)
        and bool(np.isfinite(next_vec).all())
    )
    return injected_oom_caught, real_oom_caught, recovered


def _probe_queue_saturation_and_cancel(
    rt: AIRuntime, started: threading.Event, release: threading.Event
) -> tuple[bool, bool, bool]:
    cancelled_pre_exec = overflow_rejected = False
    slot_held = rt.queue_stats()["inflight"] == 1
    try:
        rt._run_bounded(
            lambda: "never_runs", timeout_s=0.05, lane="qa", cost_spec=RequestCostSpec(task_kind="qa_single")
        )
    except (InferenceTimeoutError, InferenceQueueFullError):
        cancelled_pre_exec = True
    cap = rt._max_concurrency + rt._max_queue

    def _w() -> None:
        try:
            rt._run_bounded(
                lambda: "w", timeout_s=4.0, lane="retrieval", cost_spec=RequestCostSpec(task_kind="retrieval_text")
            )
        except (InferenceQueueFullError, InferenceTimeoutError):
            return

    waiters = [threading.Thread(target=_w) for _ in range(max(1, cap - 1))]
    for tw in waiters:
        tw.start()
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
    return slot_held, cancelled_pre_exec, overflow_rejected


def check_failure_and_cancel_controls(rt: AIRuntime, torch_mod: Any) -> dict[str, Any]:
    """Test pre-exec timeout/cancel, mid-exec slot retention, overflow, injected OOM, and real GPU OOM."""
    started, release, timed_out = threading.Event(), threading.Event(), False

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
    slot_held, cancelled_pre_exec, overflow_rejected = _probe_queue_saturation_and_cancel(rt, started, release)
    injected_oom_caught, real_oom_caught, oom_recovered = _probe_oom_recovery(rt, torch_mod)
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
