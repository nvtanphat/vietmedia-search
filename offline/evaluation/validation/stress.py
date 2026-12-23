"""Single-T4 serving optimization comparison (S0/S1/S2/S3) and stress testing with honest accounting."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from PIL import Image

from offline.training import collect_per_device_vram
from src.vietmedia.serving.runtime import AIRuntime
from src.vietmedia.serving.scheduler import DeadlineScheduler

from .common import THRESHOLDS, gate
from .profiling import total_gpu_mem_mb
from .stress_controls import build_seeded_arrival_trace
from .stress_runner import execute_mixed_stage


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
    """Compare S0 (FIFO) vs S1 (EDF) vs S2 (deadline_admission) vs S3 (cost_aware_deadline) on identical trace."""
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
            res, _ = execute_mixed_stage(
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
        res, logs = execute_mixed_stage(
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
        ref_stage = stages["closed_c4"] if stages["closed_c4"]["completed"] > 0 else stages["closed_c1"]
        eff_sustainable_rps = round(ref_stage["completed"] / max(float(ref_stage["observation_window_s"]), 1e-6), 4)
        rps_source = "scheduler_self_closed_c4" if ref_stage is stages["closed_c4"] else "scheduler_self_closed_c1"

    open_trace = build_seeded_arrival_trace(90.0, 0.85, seed + 100)
    open_res, open_logs = execute_mixed_stage(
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
