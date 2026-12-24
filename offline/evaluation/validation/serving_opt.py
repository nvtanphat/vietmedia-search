"""Single-T4 optimization profiling and sustained stress runner helpers."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from offline.evaluation import normalize_qa_items
from src.vietmedia.config import ReleaseLock
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.serving.runtime import AIRuntime

from .common import (
    THRESHOLDS,
    check_adapter_corruption_guards,
    check_invalid_inputs,
    find_input_file,
    gate,
    sha256_file,
)
from .profiling import (
    compute_independent_sustainable_rps,
    measure_shutdown_cleanup,
    run_request_cost_profiling,
    run_single_gpu_memory_profile,
)
from .stress import run_scheduler_comparison, run_sustained_stress
from .stress_controls import check_failure_and_cancel_controls


def load_qa_pil_samples(qa_root: Path, qa_items: list[dict[str, Any]]) -> tuple[list[Any], list[Any]]:
    """Load bounded single- and multi-image PIL samples for profiling and stress runs."""
    from PIL import Image

    singles = [
        (it, [Image.open(qa_root / p).convert("RGB") for p in it["image_paths"]])
        for it in qa_items
        if it["kind"] == "single"
    ][:10]
    multis = [
        (it, [Image.open(qa_root / p).convert("RGB") for p in it["image_paths"]])
        for it in qa_items
        if it["kind"] == "multi"
    ][:8]
    return singles, multis


def log_phase(label: str, t0: float) -> None:
    """Print elapsed seconds and Linux available memory for Kaggle phase logs."""
    ram_mb = 0.0
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemAvailable:"):
                ram_mb = round(int(ln.split()[1]) / 1024.0, 1)
                break
    except (OSError, ValueError):
        ram_mb = 0.0
    print(f"[phase] {label} elapsed_s={time.perf_counter() - t0:.1f} mem_avail_mb={ram_mb}", flush=True)


def all_failure_controls_passed(fc: dict[str, Any]) -> bool:
    """Return True iff every required failure, cancel, and real OOM recovery control passed."""
    return all(
        fc[k]
        for k in (
            "timeout_raised",
            "slot_held_until_exit",
            "cancelled_pre_exec",
            "queue_overflow_rejected",
            "injected_oom_caught",
            "real_gpu_oom_caught",
            "oom_recovered",
            "no_slot_leak",
        )
    )


def _build_single_t4_gates(
    mem_prof: dict[str, Any],
    cleanup: dict[str, Any],
    fc: dict[str, Any],
    cg: dict[str, bool],
    ic: dict[str, bool],
    tok_checks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    tok_parity_ok = bool(tok_checks) and all(
        c["exact_flag"] and c["delta_input"] == 0 and c["delta_visual"] == 0 for c in tok_checks
    )
    return [
        gate(
            "single_gpu_peak_vram_reserved_ratio",
            mem_prof["peak_reserved_ratio"] <= THRESHOLDS["peak_vram_reserved_ratio_max"],
            mem_prof["peak_reserved_ratio"],
            THRESHOLDS["peak_vram_reserved_ratio_max"],
        ),
        gate(
            "single_gpu_qa_p95_c1_ms",
            mem_prof["qa_c1_p95_ms"] <= THRESHOLDS["qa_c1_p95_ms_max"],
            mem_prof["qa_c1_p95_ms"],
            THRESHOLDS["qa_c1_p95_ms_max"],
        ),
        gate(
            "shutdown_freed_ratio",
            cleanup["shutdown_freed_ratio"] >= THRESHOLDS["shutdown_freed_ratio_min"],
            cleanup["shutdown_freed_ratio"],
            THRESHOLDS["shutdown_freed_ratio_min"],
        ),
        gate("failure_cancel_and_real_oom_recovery", all_failure_controls_passed(fc), fc, True),
        gate(
            "corruption_and_invalid_input_guards",
            all(cg.values()) and all(ic.values()),
            {"corruption": cg, "inputs": ic},
            True,
        ),
        gate("processor_token_estimate_parity", tok_parity_ok, tok_checks, "delta==0"),
    ]


def _load_cold_models(rt: AIRuntime, t0: float) -> tuple[float, float]:
    t_r0 = time.perf_counter()
    rt.retrieval_encoder()
    ret_cold_s = round(time.perf_counter() - t_r0, 2)
    log_phase(f"siglip2_loaded({ret_cold_s}s)", t0)
    t_q0 = time.perf_counter()
    rt.qa_adapter()
    qa_cold_s = round(time.perf_counter() - t_q0, 2)
    log_phase(f"qwen3_loaded({qa_cold_s}s)", t0)
    return ret_cold_s, qa_cold_s


def _build_t4_opt_outputs(
    frozen_qa: Path,
    ret_cold_s: float,
    qa_cold_s: float,
    fc: Any,
    cg: Any,
    ic: Any,
    cost_prof: dict[str, Any],
    indep_rps: float,
    mem_prof: dict[str, Any],
    sched_cmp: Any,
    cleanup: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    gates = _build_single_t4_gates(mem_prof, cleanup, fc, cg, ic, list(cost_prof.get("token_estimate_parity") or []))
    section = {
        "failure_controls": fc,
        "corruption_guards": cg,
        "invalid_inputs": ic,
        "independent_sustainable_rps": indep_rps,
        "scheduler_comparison": sched_cmp,
        "cleanup": cleanup,
    }
    perf = {
        "cold_start": {"siglip2_s": ret_cold_s, "qwen3_vl_s": qa_cold_s},
        "independent_sustainable_rps": indep_rps,
        "cost_profile_s1": cost_prof,
        **mem_prof,
        **cleanup,
    }
    return section, perf, gates, {"frozen_qa_json": sha256_file(frozen_qa)}


def run_single_t4_opt(
    rt: AIRuntime, torch_mod: Any, lock: ReleaseLock, base_dir: Path, workload_seed: int, t0: float
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    """Profile S1 request costs, compare S0-S3 schedulers, and verify failure/OOM controls."""
    frozen_qa = find_input_file("frozen_qa.json", "vms-viinfographic-test")
    qa_items = normalize_qa_items(json.loads(frozen_qa.read_text(encoding="utf-8")))
    singles, multis = load_qa_pil_samples(frozen_qa.parent, qa_items)
    ret_cold_s, qa_cold_s = _load_cold_models(rt, t0)
    fc, cg, ic = (
        check_failure_and_cancel_controls(rt, torch_mod),
        check_adapter_corruption_guards(lock, base_dir),
        check_invalid_inputs(),
    )
    cost_prof = run_request_cost_profiling(rt, singles, multis, repeats=3)
    indep_rps = compute_independent_sustainable_rps(cost_prof)
    prof_it, prof_imgs = singles[0]
    prof_ev = [EvidenceItem(evidence_id="ev_0", source_image_id=prof_it["image_paths"][0], media_type="image")]
    mem_prof = run_single_gpu_memory_profile(rt, torch_mod, prof_it["question"], prof_imgs[0], prof_ev)
    sched_cmp = run_scheduler_comparison(
        rt,
        torch_mod,
        singles,
        multis,
        sustainable_rps=indep_rps,
        duration_s=60.0,
        offered_rps=0.80,
        deadline_s=30.0,
        seed=workload_seed,
    )
    cleanup = measure_shutdown_cleanup(rt, torch_mod, mem_prof["alloc_dual_mb"])
    return _build_t4_opt_outputs(
        frozen_qa, ret_cold_s, qa_cold_s, fc, cg, ic, cost_prof, indep_rps, mem_prof, sched_cmp, cleanup
    )


def run_stress_mode(
    rt: AIRuntime, torch_mod: Any, workload_seed: int
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    """Run sustained closed-loop + open-loop stress suite with failure controls."""
    frozen_qa = find_input_file("frozen_qa.json", "vms-viinfographic-test")
    qa_items = normalize_qa_items(json.loads(frozen_qa.read_text(encoding="utf-8")))
    singles, multis = load_qa_pil_samples(frozen_qa.parent, qa_items)
    rt.retrieval_encoder()
    rt.qa_adapter()
    fc = check_failure_and_cancel_controls(rt, torch_mod)
    sust_raw = os.environ.get("VMS_SUSTAINABLE_RPS", "").strip()
    body, perf, preds, _ = run_sustained_stress(
        rt,
        torch_mod,
        singles,
        multis,
        sustainable_rps=float(sust_raw) if sust_raw else None,
        stage_duration_s=180.0,
        deadline_s=60.0,
        seed=workload_seed,
    )
    all_fc = all_failure_controls_passed(fc)
    gates = [*body["gates"], gate("failure_cancel_and_real_oom_recovery", all_fc, fc, True)]
    rt.shutdown()
    return {**body["section"], "failure_controls": fc}, perf, gates, preds, {"frozen_qa_json": sha256_file(frozen_qa)}
