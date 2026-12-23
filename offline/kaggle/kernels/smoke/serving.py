"""Unified CLI entrypoint for Production AI Validation Suite on Kaggle Tesla T4.

Delegates all validation logic to `offline/evaluation/validation/` (packaged automatically
inside the deterministic core bundle). Modes via `VMS_VALIDATION_MODE`:
  - smoke:          fast isolation + corruption + retrieval sanity.
  - full_retrieval: FULL official OpenViIC (2,001/10,000) + MSVD-Vi (175/875) frozen tests.
  - rag_ablation:   STRICT 1x T4: R0-R4 + A0-A3 dev ablation with cached OCR (zero GT leakage).
  - rag_regression: STRICT 1x T4: observed frozen_50 regression (zero fitting, not blind test).
  - single_t4_opt:  STRICT 1x T4: S1 cost profile + S0/S2/S3 scheduler comparison + S4 controls.
  - stress:         STRICT 1x T4: >=15-min sustained closed-loop + open-loop stress on S3.
  - final_regression: STRICT 1x T4: focused final parity, integrity, feature & scheduler regression.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_MODE = os.environ.get("VMS_VALIDATION_MODE", "smoke").strip().lower()
if (
    _MODE
    in (
        "rag_ablation",
        "rag_regression",
        "single_t4_opt",
        "stress",
        "final_regression",
        "e0_vs_e2_parity",
        "multihop_ablation",
    )
    or os.environ.get("VMS_SINGLE_GPU", "").strip() == "1"
):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from offline.evaluation import normalize_qa_items, score_qa_prediction  # noqa: E402
from offline.evaluation.validation import (  # noqa: E402
    THRESHOLDS,
    check_adapter_corruption_guards,
    check_failure_and_cancel_controls,
    check_invalid_inputs,
    check_runtime_isolation,
    compute_independent_sustainable_rps,
    find_input_file,
    gate,
    run_e0_vs_e2_parity_suite,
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
from offline.evaluation.validation.profiling import alloc_gpu_mem_mb, measure_shutdown_cleanup, total_gpu_mem_mb  # noqa: E402
from offline.evaluation.validation.stress import _execute_mixed_stage, build_seeded_arrival_trace  # noqa: E402
from src.vietmedia.config import ReleaseLock  # noqa: E402
from src.vietmedia.grounding import EvidenceItem  # noqa: E402
from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context  # noqa: E402
from src.vietmedia.qa import SelectiveAnswerPolicy, build_ocr_bm25_index  # noqa: E402
from src.vietmedia.retrieval import chunked_exact_topk, validate_and_normalize_embeddings  # noqa: E402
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


def _log_phase(label: str, t0: float) -> None:
    ram_mb = 0.0
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemAvailable:"):
                ram_mb = round(int(ln.split()[1]) / 1024.0, 1)
                break
    except (OSError, ValueError):
        ram_mb = 0.0
    print(f"[phase] {label} elapsed_s={time.perf_counter() - t0:.1f} mem_avail_mb={ram_mb}", flush=True)


def _run_single_t4_opt(
    rt: AIRuntime,
    torch: Any,
    lock: ReleaseLock,
    base_dir: Path,
    workload_seed: int,
    t0: float,
) -> tuple[dict, dict, list[dict], dict[str, str]]:
    frozen_qa = find_input_file("frozen_qa.json", "vms-viinfographic-test")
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
    cg = check_adapter_corruption_guards(lock, base_dir)
    ic = check_invalid_inputs()
    cost_prof = run_request_cost_profiling(rt, singles, multis, repeats=3)
    indep_rps = compute_independent_sustainable_rps(cost_prof)
    prof_it, prof_imgs = singles[0]
    prof_ev = [EvidenceItem(evidence_id="ev_0", source_image_id=prof_it["image_paths"][0], media_type="image")]
    mem_prof = run_single_gpu_memory_profile(rt, torch, prof_it["question"], prof_imgs[0], prof_ev)
    sched_cmp = run_scheduler_comparison(
        rt,
        torch,
        singles,
        multis,
        sustainable_rps=indep_rps,
        duration_s=60.0,
        offered_rps=0.80,
        deadline_s=30.0,
        seed=workload_seed,
    )
    cleanup = measure_shutdown_cleanup(rt, torch, mem_prof["alloc_dual_mb"])

    tok_checks = list(cost_prof.get("token_estimate_parity") or [])
    tok_parity_ok = bool(tok_checks) and all(
        c["exact_flag"] and c["delta_input"] == 0 and c["delta_visual"] == 0 for c in tok_checks
    )
    all_fc = all(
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
    all_cg = all(cg.values()) and all(ic.values())
    gates = [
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
        gate("failure_cancel_and_real_oom_recovery", all_fc, fc, True),
        gate("corruption_and_invalid_input_guards", all_cg, {"corruption": cg, "inputs": ic}, True),
        gate("processor_token_estimate_parity", tok_parity_ok, tok_checks, "delta==0"),
    ]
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


def _run_stress_mode(
    rt: AIRuntime, torch: Any, workload_seed: int
) -> tuple[dict, dict, list[dict], list[dict], dict[str, str]]:
    frozen_qa = find_input_file("frozen_qa.json", "vms-viinfographic-test")
    qa_items = normalize_qa_items(json.loads(frozen_qa.read_text(encoding="utf-8")))
    singles, multis = _load_qa_pil_samples(frozen_qa.parent, qa_items)
    rt.retrieval_encoder()
    rt.qa_adapter()
    fc = check_failure_and_cancel_controls(rt, torch)
    sust_raw = os.environ.get("VMS_SUSTAINABLE_RPS", "").strip()
    body, perf, preds, _ = run_sustained_stress(
        rt,
        torch,
        singles,
        multis,
        sustainable_rps=float(sust_raw) if sust_raw else None,
        stage_duration_s=180.0,
        deadline_s=60.0,
        seed=workload_seed,
    )
    all_fc = all(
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
    gates = [*body["gates"], gate("failure_cancel_and_real_oom_recovery", all_fc, fc, True)]
    rt.shutdown()
    return {**body["section"], "failure_controls": fc}, perf, gates, preds, {"frozen_qa_json": sha256_file(frozen_qa)}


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


def _run_final_regression(
    rt: AIRuntime,
    torch: Any,
    lock: ReleaseLock,
    lock_path: Path,
    rp_cand: Path,
    base_dir: Path,
    out: Path,
    workload_seed: int,
    t0: float,
) -> tuple[dict, dict, list[dict], list[dict], dict[str, str]]:
    import math

    from PIL import Image

    frozen_qa = find_input_file("frozen_qa.json", "vms-viinfographic-test")
    qa_root = frozen_qa.parent
    qa_items = normalize_qa_items(json.loads(frozen_qa.read_text(encoding="utf-8")))
    singles, multis = _load_qa_pil_samples(qa_root, qa_items)
    sample_qa = qa_items[:3] + [it for it in qa_items if it["kind"] == "multi"][:2]

    fail_closed_ok = _check_policy_fail_closed(lock_path, base_dir, out)
    cg = check_adapter_corruption_guards(lock, base_dir)
    ic = check_invalid_inputs()
    policy_cfg_ok = (
        rt.lock_spec.qa.patch_multiple == 28
        and rt.effective_qa_config.patch_multiple == 32
        and rt.runtime_policy is not None
        and rt.runtime_policy.retrieval.get("mode") == "bm25"
        and rt.selective_policy is not None
    )

    t_r0 = time.perf_counter()
    rt.retrieval_encoder()
    ret_cold_s = round(time.perf_counter() - t_r0, 2)
    t_q0 = time.perf_counter()
    rt.qa_adapter()
    qa_cold_s = round(time.perf_counter() - t_q0, 2)
    _log_phase(f"models_loaded ret={ret_cold_s}s qa={qa_cold_s}s", t0)

    uniq_rels = list(dict.fromkeys(rel for it in sample_qa for rel in it["image_paths"]))
    for p in sorted((qa_root / "images").rglob("*")):
        if len(uniq_rels) >= 12:
            break
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            rel = p.relative_to(qa_root).as_posix()
            if rel not in uniq_rels:
                uniq_rels.append(rel)

    ocr_cfg = rt.runtime_policy.ocr if rt.runtime_policy else {}
    ocr_adapter = VietnameseOCRAdapter(lang="vi", backend=str(ocr_cfg.get("backend", "easyocr")))
    ocr_adapter.load()
    ocr_by_id: dict[str, str] = {}
    uuid_prefix_hits = 0
    for rel in uniq_rels:
        txt = format_ocr_context(
            ocr_adapter.extract_text(qa_root / rel),
            source_image_id=None,
            min_confidence=float(ocr_cfg.get("min_confidence", 0.25)),
            max_chars=int(ocr_cfg.get("max_chars", 2400)),
        )
        uuid_prefix_hits += int(txt.startswith("["))
        ocr_by_id[rel] = txt
    del ocr_adapter
    bm25_idx = build_ocr_bm25_index(ocr_by_id)
    gal_embs = validate_and_normalize_embeddings(
        rt.retrieval_encoder().encode_images([qa_root / rel for rel in uniq_rels]), expected_dim=rt.embedding_dim
    )
    q_embs = validate_and_normalize_embeddings(
        rt.retrieval_encoder().encode_texts([it["question"] for it in sample_qa]), expected_dim=rt.embedding_dim
    )

    expected_keys = list((rt.runtime_policy.selective if rt.runtime_policy else {}).get("feature_schema") or [])
    tok_checks, e2e_lats, verify_lats, qa_rows = [], [], [], []
    logprob_ok = vis_sig_ok = feature_keys_ok = True
    for idx, it in enumerate(sample_qa):
        t_req0 = time.perf_counter()
        bm_hits = bm25_idx.search(it["question"], top_k=3)
        g_ids, g_sc = chunked_exact_topk(q_embs[idx : idx + 1], gal_embs, uniq_rels, top_k=2)
        top1_vis = float(g_sc[0][0]) if g_sc[0] else 0.0
        vis_margin = float(g_sc[0][0] - g_sc[0][1]) if len(g_sc[0]) > 1 else 0.0
        bm25_top1 = float(bm_hits[0][1]) if bm_hits else 0.0
        ret_ms = (time.perf_counter() - t_req0) * 1000.0
        vis_sig_ok = vis_sig_ok and math.isfinite(top1_vis) and top1_vis > 0.0
        chosen_ids = [doc_id for doc_id, _ in bm_hits[:3]] or list(g_ids[0][:3])
        t_m0 = time.perf_counter()
        imgs = [Image.open(qa_root / rel).convert("RGB") for rel in chosen_ids]
        ev = [
            EvidenceItem(
                evidence_id=f"ev_{k}", source_image_id=rel, media_type="image", ocr_text=ocr_by_id.get(rel) or None
            )
            for k, rel in enumerate(chosen_ids)
        ]
        media_ms = (time.perf_counter() - t_m0) * 1000.0
        prompt = f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {it['question']}"
        est = rt.qa_adapter().estimate_request_tokens(prompt, imgs)
        resp = rt.answer_qa(question_vi=it["question"], images=imgs, evidence=ev, qa_mode="QA-C0", return_logprobs=True)
        if resp.status == "answered" and (resp.mean_logprob is None or not math.isfinite(resp.mean_logprob)):
            logprob_ok = False
        sel = rt.evaluate_selective_gate(
            question_vi=it["question"],
            candidate_answer=resp.answer_vi,
            images=imgs,
            ocr_snippets=[e.ocr_text or "" for e in ev],
            retrieval_signals={"top1_visual": top1_vis, "visual_margin": vis_margin, "bm25_top1": bm25_top1},
            mean_logprob=resp.mean_logprob,
        )
        ver_ms = float(sel.get("verify_latency_ms") or 0.0)
        total_ms = (time.perf_counter() - t_req0) * 1000.0
        e2e_lats.append(total_ms)
        verify_lats.append(ver_ms)
        feature_keys_ok = feature_keys_ok and not (
            set(expected_keys) - set(SelectiveAnswerPolicy.featurize(sel.get("signal") or {}).keys())
        )
        tok_checks.append(
            {
                "question_id": str(it["question_id"]),
                "exact_flag": bool(est.get("exact")),
                "est_input_tokens": int(est["input_tokens"]),
                "est_visual_tokens": int(est["visual_tokens"]),
                "spatial_factor": int(est["spatial_factor"]),
            }
        )
        scored = score_qa_prediction(
            it,
            pred_answer=resp.answer_vi,
            status=resp.status,
            latency_ms=total_ms,
            validation_error=resp.validation_error,
            citation_reference_valid=bool(resp.grounding_audit.citation_reference_valid)
            if resp.grounding_audit
            else False,
            citation_complete=bool(resp.grounding_audit.citation_complete) if resp.grounding_audit else False,
            semantic_claim_support_status="unannotated_not_evaluated",
        )
        scored.update(
            {
                "suite_group": "final_regression_qa_c0",
                "supplied_images": chosen_ids,
                "mean_logprob": resp.mean_logprob,
                "top1_visual": round(top1_vis, 4),
                "visual_margin": round(vis_margin, 4),
                "bm25_top1": round(bm25_top1, 4),
                "selective_score": sel.get("score"),
                "selective_should_answer": sel.get("should_answer"),
                "latency_breakdown_ms": {
                    "retrieval_ms": round(ret_ms, 2),
                    "media_load_ms": round(media_ms, 2),
                    "qa_inference_ms": round(float(resp.latency_ms), 2),
                    "selective_verify_ms": round(ver_ms, 2),
                    "total_ms": round(total_ms, 2),
                },
            }
        )
        qa_rows.append(scored)

    missing_ok = all(
        (r := rt.answer_qa(question_vi="không có bằng chứng", images=[], evidence=[], qa_mode="QA-C0")).status
        == "insufficient_evidence"
        and not r.cited_evidence_ids
        for _ in range(2)
    )
    tok_parity_details = []
    tok_delta_ok = True
    for s_it, s_imgs in singles[:1] + multis[:1]:
        pr = f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {s_it['question']}"
        est = rt.qa_adapter().estimate_request_tokens(pr, s_imgs)
        _, _, actual = rt.generate_auxiliary_text(prompt=pr, images=s_imgs, max_new_tokens=16, use_adapter=True)
        di, dv = (
            int(est["input_tokens"]) - int(actual["input_tokens"]),
            int(est["visual_tokens"]) - int(actual["visual_tokens"]),
        )
        tok_parity_details.append(
            {"num_images": len(s_imgs), "exact": bool(est.get("exact")), "delta_input": di, "delta_visual": dv}
        )
        tok_delta_ok = tok_delta_ok and bool(est.get("exact")) and di == 0 and dv == 0

    fc = check_failure_and_cancel_controls(rt, torch)
    c4_stage, _ = _execute_mixed_stage(
        rt,
        torch,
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
    open_stage, _ = _execute_mixed_stage(
        rt,
        torch,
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
    dual_alloc_mb, total_mb = alloc_gpu_mem_mb(torch)["cuda:0"], total_gpu_mem_mb(torch)["cuda:0"]
    peak_res_ratio = round((torch.cuda.max_memory_reserved(0) / (1024 * 1024)) / max(total_mb, 1.0), 4)
    stats_after = rt.queue_stats()
    cleanup = measure_shutdown_cleanup(rt, torch, dual_alloc_mb)
    all_fc = all(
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
    all_cg = all(cg.values()) and all(ic.values())
    gates = [
        gate(
            "runtime_policy_fail_closed_and_effective_cfg",
            fail_closed_ok and policy_cfg_ok,
            {
                "fail_closed_ok": fail_closed_ok,
                "policy_cfg_ok": policy_cfg_ok,
                "lock_patch": rt.lock_spec.qa.patch_multiple,
                "effective_patch": rt.effective_qa_config.patch_multiple,
                "retrieval_mode": rt.runtime_policy.retrieval.get("mode") if rt.runtime_policy else None,
            },
            True,
        ),
        gate("corruption_and_invalid_input_guards", all_cg, {"corruption": cg, "inputs": ic}, True),
        gate(
            "clean_ocr_bm25_no_uuid_prefix",
            uuid_prefix_hits == 0,
            {"uuid_prefix_hits": uuid_prefix_hits, "gallery_size": len(uniq_rels)},
            {"uuid_prefix_hits": 0},
        ),
        gate(
            "selective_feature_parity_logprob_and_visual",
            logprob_ok and vis_sig_ok and feature_keys_ok,
            {
                "logprob_ok": logprob_ok,
                "vis_sig_ok": vis_sig_ok,
                "feature_keys_ok": feature_keys_ok,
                "expected_keys": expected_keys,
            },
            True,
        ),
        gate(
            "e2e_latency_includes_verify",
            all(
                r["latency_breakdown_ms"]["total_ms"]
                >= r["latency_breakdown_ms"]["qa_inference_ms"]
                + r["latency_breakdown_ms"]["selective_verify_ms"] * 0.99
                for r in qa_rows
            )
            and any(v > 0.0 for v in verify_lats),
            {
                "e2e_avg_ms": round(sum(e2e_lats) / max(len(e2e_lats), 1), 1),
                "verify_avg_ms": round(sum(verify_lats) / max(len(verify_lats), 1), 1),
            },
            True,
        ),
        gate("missing_evidence_refused_cleanly", missing_ok, missing_ok, True),
        gate("processor_token_estimate_parity", tok_delta_ok, tok_parity_details, "delta==0"),
        gate(
            "single_gpu_peak_vram_reserved_ratio",
            peak_res_ratio <= THRESHOLDS["peak_vram_reserved_ratio_max"],
            peak_res_ratio,
            THRESHOLDS["peak_vram_reserved_ratio_max"],
        ),
        gate(
            "failure_cancel_and_real_oom_recovery",
            all_fc and stats_after["inflight"] == 0 and stats_after["queued"] == 0,
            {**fc, "stats_after": stats_after},
            True,
        ),
        gate(
            "shutdown_freed_ratio",
            cleanup["shutdown_freed_ratio"] >= THRESHOLDS["shutdown_freed_ratio_min"],
            cleanup["shutdown_freed_ratio"],
            THRESHOLDS["shutdown_freed_ratio_min"],
        ),
    ]
    section = {
        "runtime_policy_id": rt.runtime_policy.policy_id if rt.runtime_policy else None,
        "runtime_policy_checksum": rt.runtime_policy.checksum() if rt.runtime_policy else None,
        "failure_controls": fc,
        "corruption_guards": cg,
        "invalid_inputs": ic,
        "token_parity_details": tok_parity_details,
        "token_estimate_checks": tok_checks,
        "ocr_clean_gallery_size": len(uniq_rels),
        "ocr_uuid_prefix_hits": uuid_prefix_hits,
        "scheduler_s3_self_calibrated_rps": self_rps,
        "scheduler_s3_closed_c4": c4_stage,
        "scheduler_s3_open_loop": open_stage,
        "cleanup": cleanup,
    }
    perf = {
        "cold_start": {"siglip2_s": ret_cold_s, "qwen3_vl_s": qa_cold_s},
        "peak_reserved_ratio": peak_res_ratio,
        "gpu_total_mb": total_mb,
        "e2e_latency_ms": [round(x, 2) for x in e2e_lats],
        "verify_latency_ms": [round(x, 2) for x in verify_lats],
        **cleanup,
    }
    return (
        section,
        perf,
        gates,
        qa_rows,
        {"frozen_qa_json": sha256_file(frozen_qa), "runtime_policy_json": sha256_file(rp_cand)},
    )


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
    valid_modes = (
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
    if mode not in valid_modes:
        raise ValueError(f"Unsupported VMS_VALIDATION_MODE={mode!r}; expected {valid_modes}")

    _install_deps(
        need_ocr=mode in ("rag_ablation", "rag_regression", "final_regression", "e0_vs_e2_parity", "multihop_ablation"),
        need_paddle=mode == "rag_ablation",
    )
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
    rp_cand = (
        (Path(core_dir_env) / "configs" / "releases" / "runtime_policy.json")
        if core_dir_env
        else Path("configs/releases/runtime_policy.json")
    )
    rt: AIRuntime | None = None
    if mode != "e0_vs_e2_parity":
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
    elif mode == "multihop_ablation":
        from offline.evaluation.validation.multihop_rag import run_multihop_ablation_suite

        section, perf, mh_gates, preds, h = run_multihop_ablation_suite(rt, torch, out)
        ds_hashes = {**ds_hashes, **h}
        gates.extend(mh_gates)
        rt.shutdown()
    elif mode == "rag_regression":
        body, perf, preds, h = run_rag_regression_suite(rt, torch, lock, out)
        section, ds_hashes = body["section"], {**ds_hashes, **h}
        gates.extend(body["gates"])
        rt.shutdown()
    elif mode == "single_t4_opt":
        section, perf, t4_gates, h = _run_single_t4_opt(rt, torch, lock, base_dir, workload_seed, t0)
        ds_hashes = {**ds_hashes, **h}
        gates.extend(t4_gates)
    elif mode == "stress":
        section, perf, st_gates, preds, h = _run_stress_mode(rt, torch, workload_seed)
        ds_hashes = {**ds_hashes, **h}
        gates.extend(st_gates)
    elif mode == "e0_vs_e2_parity":
        body, perf, preds, h = run_e0_vs_e2_parity_suite(rp_cand, lock_path, torch, out, seed=workload_seed)
        section, ds_hashes = body["section"], {**ds_hashes, **h}
        gates.extend(body["gates"])
    else:
        section, perf, reg_gates, preds, h = _run_final_regression(
            rt, torch, lock, lock_path, rp_cand, base_dir, out, workload_seed, t0
        )
        ds_hashes = {**ds_hashes, **h}
        gates.extend(reg_gates)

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
    print(
        f"VALIDATION [{mode}] STATUS={bench['overall_status']} FAILED={[g['gate'] for g in gates if g['status'] == 'FAIL']} elapsed_s={bench['elapsed_s']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
