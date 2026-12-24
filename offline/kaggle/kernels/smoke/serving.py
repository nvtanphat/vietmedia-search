"""Unified CLI entrypoint for Production AI Validation Suite on Kaggle Tesla T4.

Delegates all validation logic to `offline/evaluation/validation/` (packaged automatically
inside the deterministic core bundle). Modes via `VMS_VALIDATION_MODE`:
  - smoke:            fast isolation + corruption + retrieval sanity.
  - full_retrieval:   FULL official OpenViIC + MSVD-Vi frozen tests.
  - rag_ablation:     STRICT 1x T4: R0-R4 + A0-A3 dev ablation with cached OCR.
  - rag_regression:   STRICT 1x T4: observed frozen_50 regression (zero fitting).
  - single_t4_opt:    STRICT 1x T4: S1 cost profile + S0-S3 comparison + S4 controls.
  - stress:           STRICT 1x T4: sustained closed-loop + open-loop stress on S3.
  - final_regression: STRICT 1x T4: focused parity, integrity, feature & scheduler checks.
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_VALID_MODES = (
    "smoke",
    "full_retrieval",
    "rag_ablation",
    "rag_regression",
    "single_t4_opt",
    "stress",
    "final_regression",
    "e0_vs_e2_parity",
    "multihop_ablation",
)
_SINGLE_GPU_MODES = (
    "rag_ablation",
    "rag_regression",
    "single_t4_opt",
    "stress",
    "final_regression",
    "e0_vs_e2_parity",
    "multihop_ablation",
)

_MODE = os.environ.get("VMS_VALIDATION_MODE", "smoke").strip().lower()
if _MODE in _SINGLE_GPU_MODES or os.environ.get("VMS_SINGLE_GPU", "").strip() == "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from offline.evaluation.validation import (  # noqa: E402
    check_runtime_isolation,
    find_input_file,
    gate,
    run_e0_vs_e2_parity_suite,
    run_full_retrieval,
    run_rag_ablation_suite,
    run_rag_regression_suite,
    sha256_file,
    write_validation_bundle,
)
from offline.evaluation.validation.final_regression import run_final_regression  # noqa: E402
from offline.evaluation.validation.serving_opt import log_phase, run_single_t4_opt, run_stress_mode  # noqa: E402
from src.vietmedia.config import ReleaseLock  # noqa: E402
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


def _dispatch_suite_mode(
    mode: str,
    rt: AIRuntime | None,
    torch_mod: Any,
    lock: ReleaseLock,
    lock_path: Path,
    rp_cand: Path,
    base_dir: Path,
    out: Path,
    workload_seed: int,
    t0: float,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    assert rt is not None
    if mode in ("smoke", "full_retrieval"):
        body, perf, preds, h = run_full_retrieval(rt, torch_mod, lock)
        rt.shutdown()
        return body["section"], perf, body["gates"], preds, h
    if mode == "rag_ablation":
        body, perf, preds, h = run_rag_ablation_suite(rt, torch_mod, lock, out)
        return body["section"], perf, body["gates"], preds, h
    if mode == "multihop_ablation":
        from offline.evaluation.validation.multihop import run_multihop_ablation_suite

        section, perf, mh_gates, preds, h = run_multihop_ablation_suite(rt, torch_mod, out)
        rt.shutdown()
        return section, perf, mh_gates, preds, h
    if mode == "rag_regression":
        body, perf, preds, h = run_rag_regression_suite(rt, torch_mod, lock, out)
        rt.shutdown()
        return body["section"], perf, body["gates"], preds, h
    return run_final_regression(rt, torch_mod, lock, lock_path, rp_cand, base_dir, out, workload_seed, t0)


def _dispatch_mode(
    mode: str,
    rt: AIRuntime | None,
    torch_mod: Any,
    lock: ReleaseLock,
    lock_path: Path,
    rp_cand: Path,
    base_dir: Path,
    out: Path,
    workload_seed: int,
    t0: float,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    if mode == "e0_vs_e2_parity":
        body, perf, preds, h = run_e0_vs_e2_parity_suite(rp_cand, lock_path, torch_mod, out, seed=workload_seed)
        return body["section"], perf, body["gates"], preds, h
    assert rt is not None
    if mode == "single_t4_opt":
        section, perf, t4_gates, h = run_single_t4_opt(rt, torch_mod, lock, base_dir, workload_seed, t0)
        return section, perf, t4_gates, [], h
    if mode == "stress":
        return run_stress_mode(rt, torch_mod, workload_seed)
    return _dispatch_suite_mode(mode, rt, torch_mod, lock, lock_path, rp_cand, base_dir, out, workload_seed, t0)


def _init_validation_runtime(
    mode: str,
    policy: str,
    lock_path: Path,
    base_dir: Path,
) -> tuple[ReleaseLock, Path, AIRuntime | None]:
    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=base_dir)
    core_dir_env = os.environ.get("VMS_CORE_DIR", "").strip()
    rp_cand = (
        (Path(core_dir_env) / "configs" / "releases" / "runtime_policy.json")
        if core_dir_env
        else Path("configs/releases/runtime_policy.json")
    )
    if mode == "e0_vs_e2_parity":
        return lock, rp_cand, None
    rt = AIRuntime(
        ServingSettings(
            release_lock_path=lock_path,
            runtime_policy_path=rp_cand,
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
    return lock, rp_cand, rt


def _finalize_validation(
    out: Path,
    lock: ReleaseLock,
    lock_path: Path,
    isolation: dict[str, Any],
    result: tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, str]],
    workload_seed: int,
    t0: float,
    torch_mod: Any,
) -> None:
    section, perf, mode_gates, preds, mode_hashes = result
    gates = [gate("runtime_isolation", isolation["ok"], isolation, {"ok": True}), *mode_gates]
    gc.collect()
    torch_mod.cuda.empty_cache()
    bench = write_validation_bundle(
        out,
        mode=_MODE,
        stage=os.environ.get("VMS_STAGE", "serving-smoke"),
        run_id=os.environ["VMS_RUN_ID"],
        source_sha=os.environ["VMS_SOURCE_SHA256"],
        lock=lock,
        isolation=isolation,
        gates=gates,
        results=section,
        perf=perf,
        preds=preds,
        dataset_hashes={"release_lock_json": sha256_file(lock_path), **mode_hashes},
        workload_seed=workload_seed,
        elapsed_s=time.perf_counter() - t0,
        torch_mod=torch_mod,
    )
    failed = [g["gate"] for g in gates if g["status"] == "FAIL"]
    print(
        f"VALIDATION [{_MODE}] STATUS={bench['overall_status']} FAILED={failed} elapsed_s={bench['elapsed_s']}",
        flush=True,
    )


def main() -> None:
    t0, out = time.perf_counter(), Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    workload_seed = int(os.environ.get("VMS_WORKLOAD_SEED", "42"))
    if _MODE not in _VALID_MODES:
        raise ValueError(f"Unsupported VMS_VALIDATION_MODE={_MODE!r}; expected {_VALID_MODES}")
    _install_deps(
        need_ocr=_MODE
        in ("rag_ablation", "rag_regression", "final_regression", "e0_vs_e2_parity", "multihop_ablation"),
        need_paddle=_MODE == "rag_ablation",
    )
    log_phase("deps_installed", t0)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Production Validation Suite requires CUDA GPU")
    isolation = check_runtime_isolation()
    lock_path = find_input_file("release_lock.json", "vms-g4-locked-adapters-private")
    lock, rp_cand, rt = _init_validation_runtime(
        _MODE, os.environ.get("VMS_SCHEDULER_POLICY", "cost_aware_deadline"), lock_path, lock_path.parent
    )
    result = _dispatch_mode(_MODE, rt, torch, lock, lock_path, rp_cand, lock_path.parent, out, workload_seed, t0)
    _finalize_validation(out, lock, lock_path, isolation, result, workload_seed, t0, torch)


if __name__ == "__main__":
    main()
