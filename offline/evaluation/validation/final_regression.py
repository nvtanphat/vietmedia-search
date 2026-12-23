"""Final focused production parity, integrity, feature, and scheduler regression runner."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from offline.evaluation import normalize_qa_items, score_qa_prediction
from src.vietmedia.config import ReleaseLock
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context
from src.vietmedia.qa import SelectiveAnswerPolicy, build_ocr_bm25_index
from src.vietmedia.retrieval import chunked_exact_topk, validate_and_normalize_embeddings
from src.vietmedia.serving.runtime import AIRuntime, ServingSettings

from .common import (
    THRESHOLDS,
    check_adapter_corruption_guards,
    check_invalid_inputs,
    find_input_file,
    gate,
    sha256_file,
)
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


def _index_regression_gallery(
    rt: AIRuntime,
    qa_root: Path,
    sample_qa: list[dict[str, Any]],
) -> tuple[list[str], dict[str, str], Any, Any, Any, int]:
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
    return uniq_rels, ocr_by_id, bm25_idx, gal_embs, q_embs, uuid_prefix_hits


def _score_regression_sample(
    rt: AIRuntime,
    idx: int,
    it: dict[str, Any],
    qa_root: Path,
    uniq_rels: list[str],
    ocr_by_id: dict[str, str],
    bm25_idx: Any,
    gal_embs: Any,
    q_embs: Any,
    expected_keys: list[str],
) -> tuple[dict[str, Any], dict[str, Any], float, float, bool, bool, bool]:
    from PIL import Image

    t_req0 = time.perf_counter()
    bm_hits = bm25_idx.search(it["question"], top_k=3)
    g_ids, g_sc = chunked_exact_topk(q_embs[idx : idx + 1], gal_embs, uniq_rels, top_k=2)
    top1_vis = float(g_sc[0][0]) if g_sc[0] else 0.0
    vis_margin = float(g_sc[0][0] - g_sc[0][1]) if len(g_sc[0]) > 1 else 0.0
    bm25_top1 = float(bm_hits[0][1]) if bm_hits else 0.0
    ret_ms = (time.perf_counter() - t_req0) * 1000.0
    vis_ok = math.isfinite(top1_vis) and top1_vis > 0.0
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
    logprob_ok = resp.status != "answered" or (resp.mean_logprob is not None and math.isfinite(resp.mean_logprob))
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
    keys_ok = not (set(expected_keys) - set(SelectiveAnswerPolicy.featurize(sel.get("signal") or {}).keys()))
    tok_check = {
        "question_id": str(it["question_id"]),
        "exact_flag": bool(est.get("exact")),
        "est_input_tokens": int(est["input_tokens"]),
        "est_visual_tokens": int(est["visual_tokens"]),
        "spatial_factor": int(est["spatial_factor"]),
    }
    scored = score_qa_prediction(
        it,
        pred_answer=resp.answer_vi,
        status=resp.status,
        latency_ms=total_ms,
        validation_error=resp.validation_error,
        citation_reference_valid=bool(resp.grounding_audit.citation_reference_valid) if resp.grounding_audit else False,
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
    return scored, tok_check, total_ms, ver_ms, logprob_ok, vis_ok, keys_ok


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
    qa_root = frozen_qa.parent
    qa_items = normalize_qa_items(json.loads(frozen_qa.read_text(encoding="utf-8")))
    singles, multis = load_qa_pil_samples(qa_root, qa_items)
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
    log_phase(f"models_loaded ret={ret_cold_s}s qa={qa_cold_s}s", t0)

    uniq_rels, ocr_by_id, bm25_idx, gal_embs, q_embs, uuid_prefix_hits = _index_regression_gallery(
        rt, qa_root, sample_qa
    )
    expected_keys = list((rt.runtime_policy.selective if rt.runtime_policy else {}).get("feature_schema") or [])
    tok_checks, e2e_lats, verify_lats, qa_rows = [], [], [], []
    logprob_ok = vis_sig_ok = feature_keys_ok = True
    for idx, it in enumerate(sample_qa):
        scored, tc, total_ms, ver_ms, lp_ok, vs_ok, fk_ok = _score_regression_sample(
            rt, idx, it, qa_root, uniq_rels, ocr_by_id, bm25_idx, gal_embs, q_embs, expected_keys
        )
        qa_rows.append(scored)
        tok_checks.append(tc)
        e2e_lats.append(total_ms)
        verify_lats.append(ver_ms)
        logprob_ok, vis_sig_ok, feature_keys_ok = logprob_ok and lp_ok, vis_sig_ok and vs_ok, feature_keys_ok and fk_ok

    missing_ok = all(
        (r := rt.answer_qa(question_vi="không có bằng chứng", images=[], evidence=[], qa_mode="QA-C0")).status
        == "insufficient_evidence"
        and not r.cited_evidence_ids
        for _ in range(2)
    )
    tok_delta_ok, tok_parity_details = _check_token_parity(rt, singles, multis)
    fc = check_failure_and_cancel_controls(rt, torch_mod)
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
    dual_alloc_mb, total_mb = alloc_gpu_mem_mb(torch_mod)["cuda:0"], total_gpu_mem_mb(torch_mod)["cuda:0"]
    peak_res_ratio = round((torch_mod.cuda.max_memory_reserved(0) / (1024 * 1024)) / max(total_mb, 1.0), 4)
    stats_after = rt.queue_stats()
    cleanup = measure_shutdown_cleanup(rt, torch_mod, dual_alloc_mb)
    all_fc = all_failure_controls_passed(fc)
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
