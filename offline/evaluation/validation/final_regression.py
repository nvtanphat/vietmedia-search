"""Final focused production parity, integrity, feature, and scheduler regression runner."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from offline.evaluation import normalize_qa_items
from src.vietmedia.config import ReleaseLock
from src.vietmedia.serving.runtime import AIRuntime, ServingSettings

from .common import (
    check_adapter_corruption_guards,
    check_invalid_inputs,
    find_input_file,
    sha256_file,
)
from .parity.regression_ops import build_final_regression_gates, index_regression_gallery, score_regression_sample
from .profiling import alloc_gpu_mem_mb, measure_shutdown_cleanup, total_gpu_mem_mb
from .serving_opt import all_failure_controls_passed, load_qa_pil_samples, log_phase
from .stress_controls import build_seeded_arrival_trace, check_failure_and_cancel_controls
from .stress_runner import execute_mixed_stage


def _check_policy_fail_closed(lock_path: Path, base_dir: Path, out: Path) -> bool:
    try:
        AIRuntime(
            ServingSettings(
                release_lock_path=lock_path,
                runtime_policy_path=out / "does_not_exist_runtime_policy.json",
                release_base_dir=base_dir,
                ai_verify_adapter_files=False,
                ai_enable_local_load=False,
            )
        )
    except FileNotFoundError:
        return True
    return False


def _check_token_parity(rt: AIRuntime, singles: list[Any], multis: list[Any]) -> tuple[bool, list[dict[str, Any]]]:
    details: list[dict[str, Any]] = []
    ok = True
    for s_it, s_imgs in singles[:1] + multis[:1]:
        pr = f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {s_it['question']}"
        est = rt.qa_adapter().estimate_request_tokens(pr, s_imgs)
        _, _, actual = rt.generate_auxiliary_text(prompt=pr, images=s_imgs, max_new_tokens=16, use_adapter=True)
        di = int(est["input_tokens"]) - int(actual["input_tokens"])
        dv = int(est["visual_tokens"]) - int(actual["visual_tokens"])
        details.append(
            {"num_images": len(s_imgs), "exact": bool(est.get("exact")), "delta_input": di, "delta_visual": dv}
        )
        ok = ok and bool(est.get("exact")) and di == 0 and dv == 0
    return ok, details


def _eval_regression_samples(
    rt: AIRuntime,
    sample_qa: list[dict[str, Any]],
    qa_root: Path,
    uniq_rels: list[str],
    ocr_by_id: dict[str, str],
    bm25_idx: Any,
    gal_embs: Any,
    q_embs: Any,
    expected_keys: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[float], list[float], bool, bool, bool]:
    tok_checks, e2e_lats, verify_lats, qa_rows = [], [], [], []
    logprob_ok = vis_sig_ok = feature_keys_ok = True
    for idx, it in enumerate(sample_qa):
        scored, tc, total_ms, ver_ms, lp_ok, vs_ok, fk_ok = score_regression_sample(
            rt, idx, it, qa_root, uniq_rels, ocr_by_id, bm25_idx, gal_embs, q_embs, expected_keys
        )
        qa_rows.append(scored)
        tok_checks.append(tc)
        e2e_lats.append(total_ms)
        verify_lats.append(ver_ms)
        logprob_ok, vis_sig_ok, feature_keys_ok = logprob_ok and lp_ok, vis_sig_ok and vs_ok, feature_keys_ok and fk_ok
    return qa_rows, tok_checks, e2e_lats, verify_lats, logprob_ok, vis_sig_ok, feature_keys_ok


def _run_regression_scheduler_stages(
    rt: AIRuntime, torch_mod: Any, singles: list[Any], multis: list[Any], workload_seed: int
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    c4_stage, _ = execute_mixed_stage(
        rt,
        torch_mod,
        singles,
        multis,
        mode="closed_loop",
        concurrency=4,
        duration_s=30.0,
        deadline_s=60.0,
        sustainable_rps=0.5,
        seed=workload_seed,
    )
    self_rps = round(c4_stage["completed"] / max(float(c4_stage["observation_window_s"]), 1e-6), 4)
    open_stage, _ = execute_mixed_stage(
        rt,
        torch_mod,
        singles,
        multis,
        mode="open_loop",
        concurrency=0,
        duration_s=30.0,
        deadline_s=60.0,
        sustainable_rps=self_rps,
        seed=workload_seed + 100,
        arrival_trace=build_seeded_arrival_trace(30.0, 0.85, workload_seed + 100),
    )
    return c4_stage, self_rps, open_stage


def _build_gate_kw(ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        "fail_closed_ok": ctx["fail_closed_ok"],
        "policy_cfg_ok": ctx["policy_cfg_ok"],
        "cg": ctx["cg"],
        "ic": ctx["ic"],
        "uuid_prefix_hits": ctx["uuid_prefix_hits"],
        "gallery_size": len(ctx["uniq_rels"]),
        "logprob_ok": ctx["lp_ok"],
        "vis_sig_ok": ctx["vs_ok"],
        "feature_keys_ok": ctx["fk_ok"],
        "expected_keys": ctx["expected_keys"],
        "qa_rows": ctx["qa_rows"],
        "e2e_lats": ctx["e2e_lats"],
        "verify_lats": ctx["verify_lats"],
        "missing_ok": ctx["missing_ok"],
        "tok_delta_ok": ctx["tok_delta_ok"],
        "tok_parity_details": ctx["tok_parity_details"],
        "peak_res_ratio": ctx["peak_res_ratio"],
        "all_fc": all_failure_controls_passed(ctx["fc"]),
        "fc": ctx["fc"],
        "stats_after": ctx["stats_after"],
        "cleanup": ctx["cleanup"],
    }


def _assemble_regression_outputs(
    rt: AIRuntime, ctx: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    gates = build_final_regression_gates(rt, **_build_gate_kw(ctx))
    section = {
        "runtime_policy_id": rt.runtime_policy.policy_id if rt.runtime_policy else None,
        "runtime_policy_checksum": rt.runtime_policy.checksum() if rt.runtime_policy else None,
        "failure_controls": ctx["fc"],
        "corruption_guards": ctx["cg"],
        "invalid_inputs": ctx["ic"],
        "token_parity_details": ctx["tok_parity_details"],
        "token_estimate_checks": ctx["tok_checks"],
        "ocr_clean_gallery_size": len(ctx["uniq_rels"]),
        "ocr_uuid_prefix_hits": ctx["uuid_prefix_hits"],
        "scheduler_s3_self_calibrated_rps": ctx["self_rps"],
        "scheduler_s3_closed_c4": ctx["c4_stage"],
        "scheduler_s3_open_loop": ctx["open_stage"],
        "cleanup": ctx["cleanup"],
    }
    perf = {
        "cold_start": {"siglip2_s": ctx["ret_cold_s"], "qwen3_vl_s": ctx["qa_cold_s"]},
        "peak_reserved_ratio": ctx["peak_res_ratio"],
        "gpu_total_mb": ctx["total_mb"],
        "e2e_latency_ms": [round(x, 2) for x in ctx["e2e_lats"]],
        "verify_latency_ms": [round(x, 2) for x in ctx["verify_lats"]],
        **ctx["cleanup"],
    }
    hashes = {"frozen_qa_json": sha256_file(ctx["frozen_qa"]), "runtime_policy_json": sha256_file(ctx["rp_cand"])}
    return section, perf, gates, ctx["qa_rows"], hashes


def _measure_cold_loads(rt: AIRuntime, t0: float) -> tuple[float, float]:
    t_r0 = time.perf_counter()
    rt.retrieval_encoder()
    ret_cold_s = round(time.perf_counter() - t_r0, 2)
    t_q0 = time.perf_counter()
    rt.qa_adapter()
    qa_cold_s = round(time.perf_counter() - t_q0, 2)
    log_phase(f"models_loaded ret={ret_cold_s}s qa={qa_cold_s}s", t0)
    return ret_cold_s, qa_cold_s


def _policy_cfg_valid(rt: AIRuntime) -> bool:
    if rt.runtime_policy is None or rt.selective_policy is None:
        return False
    qe, eff = rt.runtime_policy.qa_effective, rt.effective_qa_config
    qa_match = all(
        getattr(eff, k) == getattr(qe, k)
        for k in (
            "patch_multiple",
            "total_pixel_budget",
            "per_image_min_pixels",
            "per_image_max_pixels",
            "max_new_tokens",
            "temperature",
            "response_strategy",
        )
    )
    return (
        rt.lock_spec.qa.patch_multiple == 28
        and eff.patch_multiple == 32
        and qa_match
        and rt.runtime_policy.retrieval.mode == "bm25"
    )


def _run_qa_regression_phase(rt: AIRuntime, frozen_qa: Path, sample_qa: list[dict[str, Any]]) -> dict[str, Any]:
    uniq_rels, _ocr, bm25_idx, gal_embs, q_embs, uuid_prefix_hits = index_regression_gallery(
        rt, frozen_qa.parent, sample_qa
    )
    expected_keys = list(rt.runtime_policy.selective.feature_schema) if rt.runtime_policy else []
    qa_rows, tok_checks, e2e_lats, verify_lats, lp_ok, vs_ok, fk_ok = _eval_regression_samples(
        rt, sample_qa, frozen_qa.parent, uniq_rels, _ocr, bm25_idx, gal_embs, q_embs, expected_keys
    )
    missing_ok = all(
        (r := rt.answer_qa(question_vi="không có bằng chứng", images=[], evidence=[], qa_mode="QA-C0")).status
        == "insufficient_evidence"
        and not r.cited_evidence_ids
        for _ in range(2)
    )
    return {
        "uniq_rels": uniq_rels,
        "uuid_prefix_hits": uuid_prefix_hits,
        "expected_keys": expected_keys,
        "qa_rows": qa_rows,
        "tok_checks": tok_checks,
        "e2e_lats": e2e_lats,
        "verify_lats": verify_lats,
        "lp_ok": lp_ok,
        "vs_ok": vs_ok,
        "fk_ok": fk_ok,
        "missing_ok": missing_ok,
    }


def _run_runtime_and_scheduler_checks(
    rt: AIRuntime, torch_mod: Any, singles: list[Any], multis: list[Any], workload_seed: int
) -> dict[str, Any]:
    tok_delta_ok, tok_parity_details = _check_token_parity(rt, singles, multis)
    fc = check_failure_and_cancel_controls(rt, torch_mod)
    c4_stage, self_rps, open_stage = _run_regression_scheduler_stages(rt, torch_mod, singles, multis, workload_seed)
    dual_alloc_mb, total_mb = alloc_gpu_mem_mb(torch_mod)["cuda:0"], total_gpu_mem_mb(torch_mod)["cuda:0"]
    peak_res_ratio = round((torch_mod.cuda.max_memory_reserved(0) / (1024 * 1024)) / max(total_mb, 1.0), 4)
    return {
        "tok_delta_ok": tok_delta_ok,
        "tok_parity_details": tok_parity_details,
        "fc": fc,
        "c4_stage": c4_stage,
        "self_rps": self_rps,
        "open_stage": open_stage,
        "total_mb": total_mb,
        "peak_res_ratio": peak_res_ratio,
        "stats_after": rt.queue_stats(),
        "cleanup": measure_shutdown_cleanup(rt, torch_mod, dual_alloc_mb),
    }


def run_final_regression(
    rt: AIRuntime,
    torch_mod: Any,
    lock: ReleaseLock,
    lock_path: Path,
    rp_cand: Path,
    base_dir: Path,
    out: Path,
    workload_seed: int,
    t0: float,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    """Run focused final parity, policy fail-closed, selective-feature, and scheduler regression."""
    frozen_qa = find_input_file("frozen_qa.json", "vms-viinfographic-test")
    qa_items = normalize_qa_items(json.loads(frozen_qa.read_text(encoding="utf-8")))
    singles, multis = load_qa_pil_samples(frozen_qa.parent, qa_items)
    sample_qa = qa_items[:3] + [it for it in qa_items if it["kind"] == "multi"][:2]
    fail_closed_ok, policy_cfg_ok = _check_policy_fail_closed(lock_path, base_dir, out), _policy_cfg_valid(rt)
    cg, ic = check_adapter_corruption_guards(lock, base_dir), check_invalid_inputs()
    ret_cold_s, qa_cold_s = _measure_cold_loads(rt, t0)
    qa_phase = _run_qa_regression_phase(rt, frozen_qa, sample_qa)
    sched_phase = _run_runtime_and_scheduler_checks(rt, torch_mod, singles, multis, workload_seed)
    ctx = {
        **qa_phase,
        **sched_phase,
        "fail_closed_ok": fail_closed_ok,
        "policy_cfg_ok": policy_cfg_ok,
        "cg": cg,
        "ic": ic,
        "ret_cold_s": ret_cold_s,
        "qa_cold_s": qa_cold_s,
        "frozen_qa": frozen_qa,
        "rp_cand": rp_cand,
    }
    return _assemble_regression_outputs(rt, ctx)
