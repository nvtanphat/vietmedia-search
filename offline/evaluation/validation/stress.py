"""Single-T4 serving optimization comparison (S0/S1/S2/S3) and stress testing with honest accounting."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from PIL import Image

from offline.training import collect_per_device_vram
from src.vietmedia.serving.runtime import AIRuntime
from src.vietmedia.serving.scheduler import DeadlineScheduler

from .profiling import total_gpu_mem_mb
from .stress_controls import assemble_stress_report, build_seeded_arrival_trace, build_stress_gates
from .stress_runner import execute_mixed_stage


def _build_policy_scheduler(policy: str, torch_mod: Any, total_vram_mb: float) -> DeadlineScheduler:
    def _mem_probe() -> float:
        return float(torch_mod.cuda.memory_reserved(0) / (1024 * 1024)) / total_vram_mb

    return DeadlineScheduler(
        policy=policy,
        max_concurrency=1,
        max_queue=8,
        anti_starvation_max_retrieval=4,
        enable_cooperative_cancel=True,
        memory_probe=_mem_probe if policy == "cost_aware_deadline" else None,
        max_memory_reserved_ratio=0.90,
    )


def _run_single_policy_trace(
    rt: AIRuntime,
    torch_mod: Any,
    policy: str,
    total_vram_mb: float,
    single_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    multi_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    cfg: tuple[float, float, float, int],
    trace: list[tuple[float, int]],
) -> dict[str, Any]:
    duration_s, deadline_s, sustainable_rps, seed = cfg
    sched = _build_policy_scheduler(policy, torch_mod, total_vram_mb)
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
    sched.shutdown(wait_timeout_s=5.0)
    return res


def run_scheduler_comparison(
    rt: AIRuntime,
    torch_mod: Any,
    single_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    multi_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    **kw: Any,
) -> dict[str, Any]:
    """Compare S0 (FIFO) vs S1 (EDF) vs S2 (deadline_admission) vs S3 (cost_aware_deadline) on identical trace."""
    duration_s, offered_rps = float(kw.get("duration_s", 60.0)), float(kw.get("offered_rps", 0.80))
    deadline_s, sustainable_rps = float(kw.get("deadline_s", 30.0)), float(kw.get("sustainable_rps", 0.42))
    seed = int(kw.get("seed", 42))
    trace = build_seeded_arrival_trace(duration_s, offered_rps, seed)
    total_vram_mb = max(total_gpu_mem_mb(torch_mod)["cuda:0"], 1.0)
    out, orig_sched = {}, rt._scheduler
    policies = (
        ("S0_bounded_fifo", "bounded_fifo"),
        ("S1_edf_dual_lane", "edf_dual_lane"),
        ("S2_deadline_admission", "deadline_admission"),
        ("S3_cost_aware_deadline", "cost_aware_deadline"),
    )
    try:
        for label, policy in policies:
            out[label] = _run_single_policy_trace(
                rt,
                torch_mod,
                policy,
                total_vram_mb,
                single_imgs,
                multi_imgs,
                (duration_s, deadline_s, sustainable_rps, seed),
                trace,
            )
    finally:
        rt._scheduler = orig_sched
    return out


def _compute_memory_growth(mem_samples: list[float]) -> tuple[float, float, float]:
    n_mem = len(mem_samples)
    if n_mem < 10:
        return 0.0, 0.0, 0.0
    w_start, w_end = max(1, int(0.1 * n_mem)), max(max(1, int(0.1 * n_mem)) + 1, int(0.25 * n_mem))
    t_start = max(w_end, int(0.85 * n_mem))
    early_mb, late_mb = float(np.median(mem_samples[w_start:w_end])), float(np.median(mem_samples[t_start:]))
    return early_mb, late_mb, max(0.0, (late_mb - early_mb) / max(early_mb, 1.0))


def _resolve_sustainable_rps(sustainable_rps: float | None, stages: dict[str, Any]) -> tuple[float, str]:
    if sustainable_rps is not None:
        return float(sustainable_rps), "explicit_override"
    ref = stages["closed_c4"] if stages["closed_c4"]["completed"] > 0 else stages["closed_c1"]
    rps = round(ref["completed"] / max(float(ref["observation_window_s"]), 1e-6), 4)
    return rps, ("scheduler_self_closed_c4" if ref is stages["closed_c4"] else "scheduler_self_closed_c1")


def _run_closed_stress_stages(
    rt: AIRuntime,
    torch_mod: Any,
    single_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    multi_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    prov_rps: float,
    stage_duration_s: float,
    deadline_s: float,
    seed: int,
    mem_samples: list[float],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    stages: dict[str, Any] = {}
    all_logs: list[dict[str, Any]] = []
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
            sustainable_rps=prov_rps,
            seed=seed + c,
            sample_mem=mem_samples,
            client_backoff_s=0.25,
        )
        stages[f"closed_c{c}"] = res
        all_logs.extend(logs[:80])
    return stages, all_logs


def _run_stress_stages(
    rt: AIRuntime,
    torch_mod: Any,
    single_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    multi_imgs: list[tuple[dict[str, Any], list[Image.Image]]],
    sustainable_rps: float | None,
    stage_duration_s: float,
    deadline_s: float,
    seed: int,
) -> tuple[dict[str, Any], list[float], list[dict[str, Any]], float, str, dict[str, Any]]:
    mem_samples: list[float] = []
    prov_rps = float(sustainable_rps) if sustainable_rps is not None else 0.42
    stages, all_logs = _run_closed_stress_stages(
        rt, torch_mod, single_imgs, multi_imgs, prov_rps, stage_duration_s, deadline_s, seed, mem_samples
    )
    eff_rps, rps_source = _resolve_sustainable_rps(sustainable_rps, stages)
    open_res, open_logs = execute_mixed_stage(
        rt,
        torch_mod,
        single_imgs,
        multi_imgs,
        mode="open_loop",
        concurrency=0,
        duration_s=90.0,
        deadline_s=deadline_s,
        sustainable_rps=eff_rps,
        seed=seed + 100,
        arrival_trace=build_seeded_arrival_trace(90.0, 0.85, seed + 100),
        sample_mem=mem_samples,
    )
    stages["open_loop_overload_0p85rps"] = open_res
    all_logs.extend(open_logs[:80])
    return stages, mem_samples, all_logs, eff_rps, rps_source, open_res


def _assemble_stress_outputs(
    rt: AIRuntime,
    torch_mod: Any,
    stages: dict[str, Any],
    mem_samples: list[float],
    all_logs: list[dict[str, Any]],
    eff_rps: float,
    rps_source: str,
    open_res: dict[str, Any],
    total_stress_s: float,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    early_mb, late_mb, growth_ratio = _compute_memory_growth(mem_samples)
    op_offered = sum(stages[f"closed_c{c}"]["offered"] for c in (1, 2, 4))
    op_completed = sum(stages[f"closed_c{c}"]["completed"] for c in (1, 2, 4))
    op_sr, final_stats = op_completed / max(op_offered, 1), rt.queue_stats()
    g_args = (total_stress_s, op_sr, op_completed, op_offered, open_res, rps_source, eff_rps)
    m_args = (early_mb, late_mb, growth_ratio, final_stats)
    gates = build_stress_gates(*g_args, *m_args)
    report = assemble_stress_report(
        torch_mod,
        final_stats,
        eff_rps,
        rps_source,
        total_stress_s,
        op_sr,
        stages,
        mem_samples,
        early_mb,
        late_mb,
        growth_ratio,
    )
    return (
        {"section": report, "gates": gates},
        {"total_stress_s": total_stress_s, "peak_vram": collect_per_device_vram(torch_mod), "stages": stages},
        all_logs,
        [],
    )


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
    stages, mem_samples, all_logs, eff_rps, rps_source, open_res = _run_stress_stages(
        rt, torch_mod, single_imgs, multi_imgs, sustainable_rps, stage_duration_s, deadline_s, seed
    )
    total_stress_s = round(time.monotonic() - t_stress0, 2)
    return _assemble_stress_outputs(
        rt, torch_mod, stages, mem_samples, all_logs, eff_rps, rps_source, open_res, total_stress_s
    )
