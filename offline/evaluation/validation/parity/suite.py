"""E0 vs E2 production-parity validation suite executed strictly through AIRuntime & serving API."""

from __future__ import annotations

import gc
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from offline.evaluation import write_json
from src.vietmedia.config import ReleaseLock
from src.vietmedia.serving.runtime import AIRuntime

from ..common import check_adapter_corruption_guards, check_invalid_inputs, sha256_file
from ..profiling import alloc_gpu_mem_mb, measure_shutdown_cleanup, total_gpu_mem_mb
from .audit_ops import (
    E2_EXPECTED_SHA256,
    build_activation_summary,
    collect_parity_gates,
    find_e2_adapter_weights,
    write_candidate_policy,
)
from .candidate_parity import (
    build_paired_bootstrap_summary,
    build_parity_perf_summary,
    encode_base_probe_texts,
    eval_e2_retrieval_and_isolation,
    load_parity_inputs,
)
from .checks import (
    check_policy_fail_closed,
    eval_e0_galleries,
    mean_cos,
    measure_retrieval_cache_latency,
    min_cos,
    mk_parity_settings,
)
from .qa_audit import build_parity_gates, run_e2_qa_and_selective_audit
from .selective_audit import check_serving_api_contract


def _run_e0_stage(
    lock: ReleaseLock,
    lock_path: Path,
    pol_e0_path: Path,
    base_dir: Path,
    probe_texts: list[str],
    inputs: dict[str, Any],
    torch_mod: Any,
) -> dict[str, Any]:
    rt_e0 = AIRuntime(mk_parity_settings(lock_path, pol_e0_path, base_dir))
    e0 = eval_e0_galleries(
        rt_e0,
        lock,
        probe_texts,
        *inputs["ov"],
        *inputs["ms"],
        inputs["vi_root"],
        inputs["d60_ids"],
        inputs["dev60_items"],
        inputs["f50_all"],
        inputs["f50_ids"],
        inputs["f50_items"],
    )
    rt_e0.shutdown()
    del rt_e0
    gc.collect()
    torch_mod.cuda.empty_cache()
    return e0


def _build_section_report(
    fail_closed: dict[str, bool],
    cg: dict[str, bool],
    ic: dict[str, bool],
    activation: dict[str, Any],
    api_contract: dict[str, Any],
    e0: dict[str, Any],
    e2_ret: dict[str, Any],
    qa: dict[str, Any],
    paired_cis: dict[str, Any],
    cleanup: dict[str, Any],
) -> dict[str, Any]:
    return {
        "fail_closed_guards": fail_closed,
        "corruption_guards": cg,
        "invalid_inputs": ic,
        "activation_and_parity": activation,
        "api_contract": api_contract,
        "openviic_test": {
            "E0": {"t2i": e0["ov_t2i"], "i2t": e0["ov_i2t"]},
            "E2": {"t2i": e2_ret["ov_t2i_e2"], "i2t": e2_ret["ov_i2t_e2"]},
        },
        "msvd_vi_test": {"E0": e0["ms_t2v"], "E2": e2_ret["ms_t2v_e2"]},
        "viinfo_dev60_visual_retrieval": {"E0": e0["d60_m"], "E2": e2_ret["d60_m_e2"]},
        "viinfo_frozen50_visual_retrieval": {"E0": e0["f50_m"], "E2": e2_ret["f50_m_e2"]},
        "viinfo_dev60_rag": qa["d60_rag"],
        "viinfo_frozen50_rag": qa["f50_rag"],
        "selective_dev60": qa["d60_sel"],
        "selective_frozen50": qa["f50_sel"],
        "paired_bootstrap_e2_minus_e0": paired_cis,
        "cleanup": cleanup,
    }


def _check_e2_api_and_cleanup(
    rt_e2: AIRuntime,
    lock_path: Path,
    pol_e2_path: Path,
    base_dir: Path,
    probe_text: str,
    inputs: dict[str, Any],
    qa: dict[str, Any],
    torch_mod: Any,
) -> tuple[dict[str, Any], float, float, dict[str, float]]:
    dual_alloc_mb, total_mb = alloc_gpu_mem_mb(torch_mod)["cuda:0"], total_gpu_mem_mb(torch_mod)["cuda:0"]
    peak_res = round((torch_mod.cuda.max_memory_reserved(0) / (1024 * 1024)) / max(total_mb, 1.0), 4)
    si = inputs["f50_items"][0]
    api_c = check_serving_api_contract(
        rt_e2,
        lock_path=lock_path,
        policy_path=pol_e2_path,
        base_dir=base_dir,
        probe_text=probe_text,
        probe_image_path=inputs["ov"][1][0],
        sample_item=si,
        sample_root=inputs["f50_root"],
        sample_ocr=qa["ocr_f50"].get(si["image_paths"][0], ""),
    )
    return api_c, peak_res, total_mb, measure_shutdown_cleanup(rt_e2, torch_mod, dual_alloc_mb)


def _run_e2_qa_and_api(
    rt_e2: AIRuntime,
    lock_path: Path,
    pol_e2_path: Path,
    base_dir: Path,
    probe_texts: list[str],
    inputs: dict[str, Any],
    e0: dict[str, Any],
    e2_ret: dict[str, Any],
    torch_mod: Any,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], float, float, dict[str, float]]:
    qa = run_e2_qa_and_selective_audit(
        rt_e2,
        dev60_items=inputs["dev60_items"],
        f50_items=inputs["f50_items"],
        d60_ids=inputs["d60_ids"],
        f50_ids=inputs["f50_ids"],
        vi_root=inputs["vi_root"],
        f50_root=inputs["f50_root"],
        e0=e0,
        d60_txt_e2=e2_ret["d60_txt_e2"],
        d60_pq_e2=e2_ret["d60_pq_e2"],
        f50_txt_e2=e2_ret["f50_txt_e2"],
        f50_pq_e2=e2_ret["f50_pq_e2"],
        seed=seed,
    )
    api_c, peak_res, total_mb, cleanup = _check_e2_api_and_cleanup(
        rt_e2, lock_path, pol_e2_path, base_dir, probe_texts[0], inputs, qa, torch_mod
    )
    return qa, api_c, peak_res, total_mb, cleanup


def _assemble_parity_outputs(
    ctx: dict[str, Any],
    e2_ret: dict[str, Any],
    activation: dict[str, Any],
    qa: dict[str, Any],
    api_contract: dict[str, Any],
    peak_res_ratio: float,
    total_mb: float,
    cleanup: dict[str, float],
    ret_cold_e2_s: float,
    uncached_ms: list[float],
    warm_ms: list[float],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    e0, inputs = ctx["e0"], ctx["inputs"]
    paired_cis = build_paired_bootstrap_summary(e0, e2_ret, qa, ctx["seed"])
    gates = collect_parity_gates(build_parity_gates, ctx, activation, qa, e2_ret, api_contract, peak_res_ratio, cleanup)
    section = _build_section_report(
        ctx["fail_closed"], ctx["cg"], ctx["ic"], activation, api_contract, e0, e2_ret, qa, paired_cis, cleanup
    )
    perf = build_parity_perf_summary(
        e0, ret_cold_e2_s, qa, uncached_ms, warm_ms, peak_res_ratio, total_mb, cleanup, time.perf_counter() - ctx["t0"]
    )
    per_q = {
        "viinfo_dev60": {"E0": e0["d60_pq"], "E2": e2_ret["d60_pq_e2"]},
        "viinfo_frozen50": {"E0": e0["f50_pq"], "E2": e2_ret["f50_pq_e2"]},
    }
    write_json(ctx["out_dir"] / "retrieval_per_query_e0_e2.json", per_q)
    return {"section": section, "gates": gates}, perf, qa["d60_preds"] + qa["f50_preds"], inputs["ds_hashes"]


def _run_e2_and_collect_results(
    ctx: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    lock, lock_path, pol_e2_path, base_dir = ctx["lock"], ctx["lock_path"], ctx["pol_e2_path"], ctx["base_dir"]
    probe_texts, inputs, e0, torch_mod = ctx["probe_texts"], ctx["inputs"], ctx["e0"], ctx["torch_mod"]
    rt_e2 = AIRuntime(mk_parity_settings(lock_path, pol_e2_path, base_dir))
    t_r2 = time.perf_counter()
    rt_e2.retrieval_encoder()
    ret_cold_e2_s = round(time.perf_counter() - t_r2, 2)
    e2_ret = eval_e2_retrieval_and_isolation(rt_e2, lock, base_dir, probe_texts, inputs, e0)
    uncached_ms, warm_ms = measure_retrieval_cache_latency(rt_e2, inputs["ov"][3], e0["ov_img"], inputs["ov"][0])
    activation = build_activation_summary(e0, e2_ret, ctx["base_probe_t"], mean_cos, min_cos)
    qa, api_contract, peak_res_ratio, total_mb, cleanup = _run_e2_qa_and_api(
        rt_e2, lock_path, pol_e2_path, base_dir, probe_texts, inputs, e0, e2_ret, torch_mod, ctx["seed"]
    )
    return _assemble_parity_outputs(
        ctx,
        e2_ret,
        activation,
        qa,
        api_contract,
        peak_res_ratio,
        total_mb,
        cleanup,
        ret_cold_e2_s,
        uncached_ms,
        warm_ms,
    )


def _init_parity_policies(
    base_pol_raw: dict[str, Any], tmp_dir: Path, e0_ad_path: Path, e0_sha: str, e2_ad_path: Path, e2_sha: str
) -> tuple[Path, Path]:
    pol_e0 = write_candidate_policy(
        base_pol_raw,
        tmp_dir / "policy_e0.json",
        policy_id="parity-e0-locked",
        adapter_path=e0_ad_path,
        adapter_sha256=e0_sha,
        generation_tag="siglip2_r2_e0_ba3d0cee",
    )
    pol_e2 = write_candidate_policy(
        base_pol_raw,
        tmp_dir / "policy_e2.json",
        policy_id="parity-e2-candidate",
        adapter_path=e2_ad_path,
        adapter_sha256=e2_sha,
        generation_tag="siglip2_r2_info_e2_88334f52",
    )
    return pol_e0, pol_e2


def _prepare_parity_context(
    base_policy_path: Path, lock_path: Path, torch_mod: Any, out_dir: Path, seed: int, tmp_dir: Path, t0: float
) -> dict[str, Any]:
    base_dir = lock_path.parent
    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=base_dir)
    base_pol_raw = json.loads(base_policy_path.read_text(encoding="utf-8"))
    e0_ad_path, e0_sha = lock.retrieval.adapter.verify_on_disk(base_dir), lock.retrieval.adapter.sha256
    e2_ad_path = find_e2_adapter_weights()
    e2_sha = sha256_file(e2_ad_path)
    if e2_sha != E2_EXPECTED_SHA256:
        raise RuntimeError(f"Unexpected E2 adapter SHA-256: {e2_sha} != {E2_EXPECTED_SHA256}")
    inputs = load_parity_inputs(lock, lock_path, base_policy_path, e0_sha, e2_sha)
    pol_e0, pol_e2 = _init_parity_policies(base_pol_raw, tmp_dir, e0_ad_path, e0_sha, e2_ad_path, e2_sha)
    probe_texts = inputs["ov"][3][:16]
    return {
        "lock": lock,
        "lock_path": lock_path,
        "pol_e2_path": pol_e2,
        "base_dir": base_dir,
        "probe_texts": probe_texts,
        "inputs": inputs,
        "e0": _run_e0_stage(lock, lock_path, pol_e0, base_dir, probe_texts, inputs, torch_mod),
        "base_probe_t": encode_base_probe_texts(lock, base_dir, probe_texts, torch_mod),
        "fail_closed": check_policy_fail_closed(lock, lock_path, base_dir, pol_e2, tmp_dir),
        "cg": check_adapter_corruption_guards(lock, base_dir),
        "ic": check_invalid_inputs(),
        "e0_sha": e0_sha,
        "e2_sha": e2_sha,
        "torch_mod": torch_mod,
        "out_dir": out_dir,
        "seed": seed,
        "t0": t0,
    }


def run_e0_vs_e2_parity_suite(
    base_policy_path: Path, lock_path: Path, torch_mod: Any, out_dir: Path, *, seed: int = 42
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    """Execute full E0 vs E2 parity & regression suite strictly via AIRuntime and serving API."""
    t0 = time.perf_counter()
    tmp_dir = Path(tempfile.mkdtemp(prefix="vms_parity_pol_"))
    try:
        ctx = _prepare_parity_context(base_policy_path, lock_path, torch_mod, out_dir, seed, tmp_dir, t0)
        return _run_e2_and_collect_results(ctx)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
