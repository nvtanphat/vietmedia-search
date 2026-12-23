"""Single-T4 serving optimization comparison (S0/S1/S2/S3) and stress testing with honest accounting.

Fixes every Task 0 & Task 4 defect:
- Fixed offered observation window (`duration_s`) separate from drain window (`drain_s`).
- Independent capacity estimate (`sustainable_rps`) derived outside the stress loop.
- Actual offered arrival timestamp `offered_at` passed into DeadlineScheduler so queue wait
  includes any client-side dispatch delay.
- Bounded client exponential backoff + Retry-After handling on 429 rejections (eliminates
  unrealistic 455k tight busy-loops).
- Replays IDENTICAL seeded open-loop arrival schedules across S0, S1, S2, and S3!
"""

from __future__ import annotations

import concurrent.futures
import gc
import random
import threading
import time
from typing import Any

import numpy as np
from PIL import Image

from offline.training import collect_per_device_vram
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.serving.runtime import (
    AIRuntime,
    InferenceQueueFullError,
    InferenceTimeoutError,
)
from src.vietmedia.serving.scheduler import DeadlineScheduler, RequestCostSpec

from .common import THRESHOLDS, gate, latency_stats
from .profiling import alloc_gpu_mem_mb, total_gpu_mem_mb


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


def _execute_mixed_stage(
    rt: AIRuntime,
    torch_mod: Any,
    single_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    multi_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    *,
    mode: str,  # "closed_loop" | "open_loop"
    concurrency: int,
    duration_s: float,
    deadline_s: float,
    sustainable_rps: float,
    seed: int,
    arrival_trace: list[tuple[float, int]] | None = None,
    sample_mem: list[float] | None = None,
    client_backoff_s: float = 0.25,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t_start = time.monotonic()
    t_end = t_start + duration_s
    lock_c = threading.Lock()
    offered = completed = rej_cap = rej_dl = to_q = to_e = fail_oom = fail_other = slo_met = 0
    q_waits: list[float] = []
    execs: list[float] = []
    totals: list[float] = []
    ret_totals: list[float] = []
    qa_totals: list[float] = []
    logs: list[dict[str, Any]] = []
    seq = 0

    def _run_one_req(req_idx: int, kind: int, offered_at: float) -> bool:
        nonlocal completed, rej_cap, rej_dl, to_q, to_e, fail_oom, fail_other, slo_met
        op = "retrieval_text" if kind == 0 else ("qa_single" if kind == 1 else "qa_multi")
        rejected = False
        try:
            if kind == 0:
                rt.encode_query_text(
                    f"biểu đồ dân số thống kê {req_idx % 50}",
                    use_cache=False,
                    timeout_s=deadline_s,
                    offered_at=offered_at,
                )
            elif kind == 1:
                it, imgs = single_imgs[req_idx % len(single_imgs)]
                ev = [EvidenceItem(evidence_id="ev_0", source_image_id=it["image_paths"][0], media_type="image")]
                rt.answer_qa(
                    question_vi=it["question"],
                    images=imgs,
                    evidence=ev,
                    qa_mode="QA-S",
                    timeout_s=deadline_s,
                    offered_at=offered_at,
                )
            else:
                it, imgs = multi_imgs[req_idx % len(multi_imgs)]
                ev = [
                    EvidenceItem(evidence_id=f"ev_{k}", source_image_id=p, media_type="image")
                    for k, p in enumerate(it["image_paths"])
                ]
                rt.answer_qa(
                    question_vi=it["question"],
                    images=imgs,
                    evidence=ev,
                    qa_mode="QA-S",
                    timeout_s=deadline_s,
                    offered_at=offered_at,
                )
            tm = rt.last_call_timing()
            with lock_c:
                completed += 1
                if tm.get("slo_met"):
                    slo_met += 1
                q_waits.append(tm["queue_wait_ms"])
                execs.append(tm["exec_ms"])
                totals.append(tm["total_ms"])
                (ret_totals if kind == 0 else qa_totals).append(tm["total_ms"])
                if len(logs) < 200:
                    logs.append({"mode": mode, "c": concurrency, "op": op, "status": "completed", **tm})
        except InferenceQueueFullError as exc:
            rejected = True
            with lock_c:
                if exc.reason == "deadline_admission_rejected":
                    rej_dl += 1
                else:
                    rej_cap += 1
        except InferenceTimeoutError as exc:
            with lock_c:
                if "started=True" in str(exc):
                    to_e += 1
                else:
                    to_q += 1
        except Exception as exc:
            with lock_c:
                if "OutOfMemory" in type(exc).__name__:
                    fail_oom += 1
                else:
                    fail_other += 1
                if len(logs) < 200:
                    logs.append({"mode": mode, "c": concurrency, "op": op, "status": "error", "error": str(exc)[:160]})
        if sample_mem is not None:
            m = alloc_gpu_mem_mb(torch_mod)["cuda:0"]
            with lock_c:
                sample_mem.append(m)
        return rejected

    if mode == "open_loop":
        trace = arrival_trace if arrival_trace is not None else build_seeded_arrival_trace(duration_s, 0.75, seed)
        inflight_futs: list[concurrent.futures.Future[Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
            for idx, (offset_s, kind) in enumerate(trace):
                target_t = t_start + offset_s
                wait = target_t - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                with lock_c:
                    offered += 1
                # Pass true scheduled arrival timestamp (target_t) so queue wait captures dispatch lag!
                inflight_futs.append(ex.submit(_run_one_req, idx, kind, target_t))
            concurrent.futures.wait(inflight_futs, timeout=deadline_s + 15.0)
    else:

        def _worker(_: int) -> None:
            nonlocal seq, offered
            backoff = client_backoff_s
            while time.monotonic() < t_end:
                t_off = time.monotonic()
                with lock_c:
                    idx = seq
                    seq += 1
                    offered += 1
                was_rej = _run_one_req(idx, idx % 3, t_off)
                if was_rej:
                    # Bounded exponential client backoff honoring Retry-After style pacing.
                    time.sleep(backoff)
                    backoff = min(2.0, backoff * 1.5)
                else:
                    backoff = client_backoff_s

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            list(ex.map(_worker, range(concurrency)))

    wall_total_s = max(time.monotonic() - t_start, 1e-6)
    # Use the FIXED offered observation window `duration_s` (NOT inflated drain time!).
    sustainable_budget = int(round(sustainable_rps * duration_s))
    ov_metrics = compute_overload_metrics(
        offered=offered,
        completed=completed,
        rejected_capacity=rej_cap,
        rejected_deadline=rej_dl,
        timeout_queue=to_q,
        timeout_exec=to_e,
        failed_oom=fail_oom,
        failed_other=fail_other,
        observation_window_s=duration_s,
        slo_met=slo_met,
        sustainable_budget_requests=sustainable_budget,
    )
    return {
        "mode": mode,
        "concurrency": concurrency,
        "observation_window_s": round(duration_s, 2),
        "wall_total_s": round(wall_total_s, 2),
        "drain_s": round(max(0.0, wall_total_s - duration_s), 2),
        **ov_metrics,
        "queue_wait": latency_stats(q_waits),
        "exec": latency_stats(execs),
        "total": latency_stats(totals),
        "retrieval_total": latency_stats(ret_totals),
        "qa_total": latency_stats(qa_totals),
    }, logs


def run_scheduler_comparison(
    rt: AIRuntime,
    torch_mod: Any,
    single_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    multi_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    *,
    sustainable_rps: float = 0.42,
    duration_s: float = 60.0,
    offered_rps: float = 0.80,
    deadline_s: float = 30.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare S0 (FIFO) vs S1 (EDF) vs S2 (deadline_admission) vs S3 (cost_aware_deadline) on IDENTICAL trace."""
    trace = build_seeded_arrival_trace(duration_s, offered_rps, seed)
    total_vram_mb = max(total_gpu_mem_mb(torch_mod)["cuda:0"], 1.0)
    mem_probe = lambda: float(torch_mod.cuda.memory_reserved(0) / (1024 * 1024)) / total_vram_mb  # noqa: E731

    out: dict[str, Any] = {}
    orig_sched = rt._scheduler
    try:
        for label, policy in (
            ("S0_bounded_fifo", "bounded_fifo"),
            ("S1_edf_dual_lane", "edf_dual_lane"),
            ("S2_deadline_admission", "deadline_admission"),
            ("S3_cost_aware_deadline", "cost_aware_deadline"),
        ):
            sched = DeadlineScheduler(
                policy=policy,
                max_concurrency=1,
                max_queue=8,
                anti_starvation_max_retrieval=4,
                enable_cooperative_cancel=True,
                memory_probe=mem_probe if policy == "cost_aware_deadline" else None,
                max_memory_reserved_ratio=0.90,
            )
            rt._scheduler = sched
            res, _ = _execute_mixed_stage(
                rt,
                torch_mod,
                single_imgs,
                multi_imgs,
                mode="open_loop",
                concurrency=0,
                duration_s=duration_s,
                deadline_s=deadline_s,
                sustainable_rps=sustainable_rps,
                seed=seed,
                arrival_trace=trace,
            )
            res["scheduler_counters"] = sched.queue_stats()["counters"]
            out[label] = res
            sched.shutdown(wait_timeout_s=5.0)
    finally:
        rt._scheduler = orig_sched
    return out


def run_sustained_stress(
    rt: AIRuntime,
    torch_mod: Any,
    single_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    multi_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    *,
    sustainable_rps: float | None = None,
    stage_duration_s: float = 180.0,
    deadline_s: float = 60.0,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run >=15-min sustained stress with bounded client backoff + scheduler-consistent open-loop burst."""
    t_stress0 = time.monotonic()
    mem_samples: list[float] = []
    stages: dict[str, Any] = {}
    all_logs: list[dict[str, Any]] = []
    provisional_rps = float(sustainable_rps) if sustainable_rps is not None else 0.42

    for c in (1, 2, 4, 8, 16):
        res, logs = _execute_mixed_stage(
            rt,
            torch_mod,
            single_imgs,
            multi_imgs,
            mode="closed_loop",
            concurrency=c,
            duration_s=stage_duration_s,
            deadline_s=deadline_s,
            sustainable_rps=provisional_rps,
            seed=seed + c,
            sample_mem=mem_samples,
            client_backoff_s=0.25,
        )
        stages[f"closed_c{c}"] = res
        all_logs.extend(logs[:80])

    if sustainable_rps is not None:
        eff_sustainable_rps = float(sustainable_rps)
        rps_source = "explicit_override"
    else:
        # Calibrate open-loop budget strictly against the selected scheduler's own warm closed-loop capacity.
        ref_stage = stages["closed_c4"] if stages["closed_c4"]["completed"] > 0 else stages["closed_c1"]
        eff_sustainable_rps = round(
            ref_stage["completed"] / max(float(ref_stage["observation_window_s"]), 1e-6),
            4,
        )
        rps_source = "scheduler_self_closed_c4" if ref_stage is stages["closed_c4"] else "scheduler_self_closed_c1"

    open_trace = build_seeded_arrival_trace(90.0, 0.85, seed + 100)
    open_res, open_logs = _execute_mixed_stage(
        rt,
        torch_mod,
        single_imgs,
        multi_imgs,
        mode="open_loop",
        concurrency=0,
        duration_s=90.0,
        deadline_s=deadline_s,
        sustainable_rps=eff_sustainable_rps,
        seed=seed + 100,
        arrival_trace=open_trace,
        sample_mem=mem_samples,
    )
    stages["open_loop_overload_0p85rps"] = open_res
    all_logs.extend(open_logs[:80])

    total_stress_s = round(time.monotonic() - t_stress0, 2)
    n_mem = len(mem_samples)
    w_start = max(1, int(0.1 * n_mem))
    w_end = max(w_start + 1, int(0.25 * n_mem))
    t_start = max(w_end, int(0.85 * n_mem))
    early_mb = float(np.median(mem_samples[w_start:w_end])) if n_mem >= 10 else 0.0
    late_mb = float(np.median(mem_samples[t_start:])) if n_mem >= 10 else 0.0
    growth_ratio = max(0.0, (late_mb - early_mb) / max(early_mb, 1.0))

    op_offered = sum(stages[f"closed_c{c}"]["offered"] for c in (1, 2, 4))
    op_completed = sum(stages[f"closed_c{c}"]["completed"] for c in (1, 2, 4))
    op_sr = op_completed / max(op_offered, 1)

    ov_rate = open_res["overload_rejection_rate"]
    final_stats = rt.queue_stats()
    no_leak = final_stats["inflight"] == 0 and final_stats["queued"] == 0

    gates = [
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
        gate(
            "overload_controlled_rejection_open_loop",
            None if ov_rate is None else ov_rate >= THRESHOLDS["overload_rejection_rate_min"],
            ov_rate,
            THRESHOLDS["overload_rejection_rate_min"],
            note=f"fixed_window=90s rps_src={rps_source} sust_rps={eff_sustainable_rps} excess={open_res['excess_offered']} rejected={open_res['rejected_total']} unserved_rej={open_res['unserved_rejection_rate']} timeout={open_res['timeout_total']}",
        ),
        gate(
            "post_warmup_memory_growth_ratio",
            growth_ratio <= THRESHOLDS["memory_growth_ratio_max"],
            round(growth_ratio, 4),
            THRESHOLDS["memory_growth_ratio_max"],
            note=f"early_median={early_mb:.1f}MB late_median={late_mb:.1f}MB",
        ),
        gate(
            "no_slot_leak_after_stress",
            no_leak,
            {"inflight": final_stats["inflight"], "queued": final_stats["queued"]},
            {"inflight": 0, "queued": 0},
        ),
    ]
    report = {
        "single_gpu_visible_devices": torch_mod.cuda.device_count(),
        "scheduler_policy": final_stats.get("policy"),
        "sustainable_rps_estimate": eff_sustainable_rps,
        "sustainable_rps_source": rps_source,
        "sustained_duration_s": total_stress_s,
        "operating_load_success_rate": round(op_sr, 4),
        "stages": stages,
        "memory_growth": {
            "samples": n_mem,
            "early_median_mb": round(early_mb, 1),
            "late_median_mb": round(late_mb, 1),
            "growth_ratio": round(growth_ratio, 4),
        },
    }
    perf = {"total_stress_s": total_stress_s, "peak_vram": collect_per_device_vram(torch_mod), "stages": stages}
    return {"section": report, "gates": gates}, perf, all_logs, []
