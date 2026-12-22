"""Unified CLI entrypoint for Production AI Validation Suite on Kaggle Tesla T4.

Delegates all validation logic to `offline/evaluation/validation/` (packaged automatically
inside the deterministic core bundle). Modes via `VMS_VALIDATION_MODE`:
  - smoke:          fast isolation + corruption + retrieval sanity.
  - full_retrieval: FULL official OpenViIC (2,001/10,000) + MSVD-Vi (175/875) frozen tests.
  - rag_ablation:   STRICT 1x T4: R0-R4 + A0-A3 dev ablation with cached OCR (zero GT leakage).
  - rag_regression: STRICT 1x T4: observed frozen_50 regression (zero fitting, not blind test).
  - single_t4_opt:  STRICT 1x T4: S1 cost profile + S0/S2/S3 scheduler comparison + S4 controls.
  - stress:         STRICT 1x T4: >=15-min sustained closed-loop + open-loop stress on S3.
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_MODE = os.environ.get("VMS_VALIDATION_MODE", "smoke").strip().lower()
if _MODE in ("rag_ablation", "rag_regression", "single_t4_opt", "stress") or os.environ.get("VMS_SINGLE_GPU", "").strip() == "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from offline.evaluation.validation import (  # noqa: E402
    THRESHOLDS,
    check_adapter_corruption_guards,
    check_failure_and_cancel_controls,
    check_invalid_inputs,
    check_runtime_isolation,
    compute_independent_sustainable_rps,
    find_input_file,
    gate,
    run_full_retrieval,
    run_rag_ablation_suite,
    run_rag_regression_suite,
    run_request_cost_profiling,
    run_scheduler_comparison,
    run_single_gpu_memory_profile,
    run_sustained_stress,
    sha256_file,
    write_validation_bundle,
)
from offline.evaluation.validation.profiling import measure_shutdown_cleanup  # noqa: E402
from offline.evaluation import normalize_qa_items  # noqa: E402
from src.vietmedia.config import ReleaseLock  # noqa: E402
from src.vietmedia.grounding import EvidenceItem  # noqa: E402
from src.vietmedia.serving.runtime import AIRuntime, ServingSettings  # noqa: E402


def _install_deps(need_ocr: bool = False, need_paddle: bool = False) -> None:
    pkgs = [
        "transformers>=4.57.0",
        "bitsandbytes>=0.45.0",
        "accelerate>=1.0.0",
        "peft>=0.14.0",
        "sentencepiece",
        "pillow",
        "opencv-python-headless",
        "qwen-vl-utils",
        "fastapi",
        "pydantic",
        "httpx",
    ]
    if need_ocr:
        pkgs.append("easyocr")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    if need_paddle:
        # Install CPU paddlepaddle + paddleocr separately so PyTorch CUDA libs stay untouched.
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "paddlepaddle", "paddleocr"], check=False)


def _load_qa_pil_samples(qa_root: Path, qa_items: list[dict]) -> tuple[list, list]:
    from PIL import Image

    singles = [(it, [Image.open(qa_root / p).convert("RGB") for p in it["image_paths"]]) for it in qa_items if it["kind"] == "single"][:10]
    multis = [(it, [Image.open(qa_root / p).convert("RGB") for p in it["image_paths"]]) for it in qa_items if it["kind"] == "multi"][:8]
    return singles, multis


def _log_phase(label: str, t0: float) -> None:
    ram_mb = 0.0
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemAvailable:"):
                ram_mb = round(int(ln.split()[1]) / 1024.0, 1)
                break
    except Exception:
        pass
    print(f"[phase] {label} elapsed_s={time.perf_counter() - t0:.1f} mem_avail_mb={ram_mb}", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "serving-smoke")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    workload_seed = int(os.environ.get("VMS_WORKLOAD_SEED", "42"))
    policy = os.environ.get("VMS_SCHEDULER_POLICY", "cost_aware_deadline")
    mode = _MODE
    valid_modes = ("smoke", "full_retrieval", "rag_ablation", "rag_regression", "single_t4_opt", "stress")
    if mode not in valid_modes:
        raise ValueError(f"Unsupported VMS_VALIDATION_MODE={mode!r}; expected {valid_modes}")

    _install_deps(need_ocr=mode in ("rag_ablation", "rag_regression"), need_paddle=mode == "rag_ablation")
    _log_phase("deps_installed", t0)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Production Validation Suite requires CUDA GPU")

    isolation = check_runtime_isolation()
    lock_path = find_input_file("release_lock.json", "vms-g4-locked-adapters-private")
    base_dir = lock_path.parent
    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=base_dir)

    core_dir_env = os.environ.get("VMS_CORE_DIR", "").strip()
    rp_cand = (Path(core_dir_env) / "configs" / "releases" / "runtime_policy.json") if core_dir_env else Path("configs/releases/runtime_policy.json")
    rt = AIRuntime(
        ServingSettings(
            release_lock_path=lock_path,
            runtime_policy_path=rp_cand if rp_cand.is_file() else None,
            release_base_dir=base_dir,
            ai_device="cuda",
            ai_enable_local_load=True,
            ai_verify_adapter_files=True,
            ai_gpu_concurrency=1,
            ai_queue_max_size=1 if mode == "smoke" else 8,
            ai_inference_timeout_s=60.0,
            ai_scheduler_policy=policy,
        )
    )
    ds_hashes: dict[str, str] = {"release_lock_json": sha256_file(lock_path)}
    gates: list[dict] = [gate("runtime_isolation", isolation["ok"], isolation, {"ok": True})]
    section: dict = {}
    perf: dict = {}
    preds: list[dict] = []

    if mode in ("smoke", "full_retrieval"):
        body, perf, preds, h = run_full_retrieval(rt, torch, lock)
        section, ds_hashes = body["section"], {**ds_hashes, **h}
        gates.extend(body["gates"])
        rt.shutdown()
    elif mode == "rag_ablation":
        body, perf, preds, h = run_rag_ablation_suite(rt, torch, lock, out)
        section, ds_hashes = body["section"], {**ds_hashes, **h}
        gates.extend(body["gates"])
        rt.shutdown()
    elif mode == "rag_regression":
        body, perf, preds, h = run_rag_regression_suite(rt, torch, lock, out)
        section, ds_hashes = body["section"], {**ds_hashes, **h}
        gates.extend(body["gates"])
        rt.shutdown()
    elif mode == "single_t4_opt":
        frozen_qa = find_input_file("frozen_qa.json", "vms-viinfographic-test")
        ds_hashes["frozen_qa_json"] = sha256_file(frozen_qa)
        qa_items = normalize_qa_items(json.loads(frozen_qa.read_text(encoding="utf-8")))
        singles, multis = _load_qa_pil_samples(frozen_qa.parent, qa_items)
        t_r0 = time.perf_counter()
        rt.retrieval_encoder()
        ret_cold_s = round(time.perf_counter() - t_r0, 2)
        _log_phase(f"siglip2_loaded({ret_cold_s}s)", t0)
        t_q0 = time.perf_counter()
        rt.qa_adapter()
        qa_cold_s = round(time.perf_counter() - t_q0, 2)
        _log_phase(f"qwen3_loaded({qa_cold_s}s)", t0)

        fc = check_failure_and_cancel_controls(rt, torch)
        _log_phase("failure_controls_done", t0)
        cg = check_adapter_corruption_guards(lock, base_dir)
        ic = check_invalid_inputs()
        _log_phase("guards_done", t0)
        cost_prof = run_request_cost_profiling(rt, singles, multis, repeats=3)
        indep_rps = compute_independent_sustainable_rps(cost_prof)
        _log_phase(f"cost_prof_done(indep_rps={indep_rps})", t0)
        prof_it, prof_imgs = singles[0]
        prof_ev = [EvidenceItem(evidence_id="ev_0", source_image_id=prof_it["image_paths"][0], media_type="image")]
        mem_prof = run_single_gpu_memory_profile(rt, torch, prof_it["question"], prof_imgs[0], prof_ev)
        _log_phase("mem_prof_done", t0)
        sched_cmp = run_scheduler_comparison(rt, torch, singles, multis, sustainable_rps=indep_rps, duration_s=60.0, offered_rps=0.80, deadline_s=30.0, seed=workload_seed)
        _log_phase("sched_cmp_done", t0)
        cleanup = measure_shutdown_cleanup(rt, torch, mem_prof["alloc_dual_mb"])
        _log_phase("cleanup_done", t0)

        tok_checks = list(cost_prof.get("token_estimate_parity") or [])
        tok_parity_ok = bool(tok_checks) and all(c["exact_flag"] and c["delta_input"] == 0 and c["delta_visual"] == 0 for c in tok_checks)
        all_fc = all(fc[k] for k in ("timeout_raised", "slot_held_until_exit", "cancelled_pre_exec", "queue_overflow_rejected", "injected_oom_caught", "real_gpu_oom_caught", "oom_recovered", "no_slot_leak"))
        all_cg = all(cg.values()) and all(ic.values())
        gates.extend([
            gate("single_gpu_peak_vram_reserved_ratio", mem_prof["peak_reserved_ratio"] <= THRESHOLDS["peak_vram_reserved_ratio_max"], mem_prof["peak_reserved_ratio"], THRESHOLDS["peak_vram_reserved_ratio_max"]),
            gate("single_gpu_qa_p95_c1_ms", mem_prof["qa_c1_p95_ms"] <= THRESHOLDS["qa_c1_p95_ms_max"], mem_prof["qa_c1_p95_ms"], THRESHOLDS["qa_c1_p95_ms_max"]),
            gate("shutdown_freed_ratio", cleanup["shutdown_freed_ratio"] >= THRESHOLDS["shutdown_freed_ratio_min"], cleanup["shutdown_freed_ratio"], THRESHOLDS["shutdown_freed_ratio_min"]),
            gate("failure_cancel_and_real_oom_recovery", all_fc, fc, True),
            gate("corruption_and_invalid_input_guards", all_cg, {"corruption": cg, "inputs": ic}, True),
            gate("processor_token_estimate_parity", tok_parity_ok, tok_checks, "delta==0"),
        ])
        section = {"failure_controls": fc, "corruption_guards": cg, "invalid_inputs": ic, "independent_sustainable_rps": indep_rps, "scheduler_comparison": sched_cmp, "cleanup": cleanup}
        perf = {"cold_start": {"siglip2_s": ret_cold_s, "qwen3_vl_s": qa_cold_s}, "independent_sustainable_rps": indep_rps, "cost_profile_s1": cost_prof, **mem_prof, **cleanup}
    else:  # stress
        frozen_qa = find_input_file("frozen_qa.json", "vms-viinfographic-test")
        ds_hashes["frozen_qa_json"] = sha256_file(frozen_qa)
        qa_items = normalize_qa_items(json.loads(frozen_qa.read_text(encoding="utf-8")))
        singles, multis = _load_qa_pil_samples(frozen_qa.parent, qa_items)
        rt.retrieval_encoder()
        rt.qa_adapter()
        fc = check_failure_and_cancel_controls(rt, torch)
        sust_rps = float(os.environ.get("VMS_SUSTAINABLE_RPS", "0.3794"))
        body, perf, preds, _ = run_sustained_stress(rt, torch, singles, multis, sustainable_rps=sust_rps, stage_duration_s=180.0, deadline_s=60.0, seed=workload_seed)
        all_fc = all(fc[k] for k in ("timeout_raised", "slot_held_until_exit", "cancelled_pre_exec", "queue_overflow_rejected", "injected_oom_caught", "real_gpu_oom_caught", "oom_recovered", "no_slot_leak"))
        gates.extend(body["gates"])
        gates.append(gate("failure_cancel_and_real_oom_recovery", all_fc, fc, True))
        section = {**body["section"], "failure_controls": fc}
        rt.shutdown()

    gc.collect()
    torch.cuda.empty_cache()
    bench = write_validation_bundle(
        out,
        mode=mode,
        stage=stage,
        run_id=run_id,
        source_sha=source_sha,
        lock=lock,
        isolation=isolation,
        gates=gates,
        results=section,
        perf=perf,
        preds=preds,
        dataset_hashes=ds_hashes,
        workload_seed=workload_seed,
        elapsed_s=time.perf_counter() - t0,
        torch_mod=torch,
    )
    print(f"VALIDATION [{mode}] STATUS={bench['overall_status']} FAILED={[g['gate'] for g in gates if g['status']=='FAIL']} elapsed_s={bench['elapsed_s']}", flush=True)


if __name__ == "__main__":
    main()
