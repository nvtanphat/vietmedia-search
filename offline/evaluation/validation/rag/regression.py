"""Zero-tuning RAG regression suite against the locked RuntimePolicy on observed frozen_50."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from offline.evaluation import normalize_qa_items, summarize_qa_predictions
from src.vietmedia.config import ReleaseLock, RuntimePolicy
from src.vietmedia.grounding import EvidenceCandidate
from src.vietmedia.qa import compute_ece_and_brier, compute_risk_coverage
from src.vietmedia.serving.runtime import AIRuntime

from ..common import (
    G4_REF,
    THRESHOLDS,
    compute_paired_bootstrap_ci,
    find_input_file,
    gate,
    latency_stats,
    sha256_file,
)
from .candidates import (
    _evaluate_candidate_rankings,
    _select_verified_negatives,
    enrich_answer_sources_from_raw,
    select_candidates_by_policy,
)
from .scoring import _collect_verification_signals, _eval_v0_qa, _prepare_gallery_and_rankings


def run_rag_regression_suite(
    rt: AIRuntime,
    torch_mod: Any,
    lock: ReleaseLock,
    work_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    """Run strictly zero-tuning regression on frozen_50 using the locked RuntimePolicy."""
    frozen_qa = find_input_file("frozen_qa.json", "vms-viinfographic-test")
    items = normalize_qa_items(json.loads(frozen_qa.read_text(encoding="utf-8")))
    items = enrich_answer_sources_from_raw(items, frozen_qa.parent)
    ds_hashes = {"frozen_50_json": sha256_file(frozen_qa)}

    rp: RuntimePolicy | None = rt.runtime_policy
    ret_cfg = (rp.retrieval if rp is not None else {}) or {}
    ocr_cfg = (rp.ocr if rp is not None else {}) or {}
    sel_mode = str(ret_cfg.get("strategy", "r2_rrf"))
    sel_pol = str(ret_cfg.get("selection_policy", "fixed_top_k"))
    top_k = int(ret_cfg.get("top_k", 3))
    ocr_backend = str(ocr_cfg.get("backend", "easyocr"))

    prep = _prepare_gallery_and_rankings(
        rt,
        items,
        frozen_qa.parent,
        work_dir / f"ocr_cache_v3_frozen_50_{ocr_backend}.json",
        ocr_backend=ocr_backend,
        max_gallery_images=250,
        gallery_seed=42,
        rrf_k=int(ret_cfg.get("rrf_k", 60)),
        bm25_top_k=int(ret_cfg.get("bm25_top_k", 20)),
        visual_weight=float(ret_cfg.get("visual_weight", 1.0)),
        bm25_weight=float(ret_cfg.get("bm25_weight", 1.0)),
    )
    path_by_rel = prep["path_by_rel"]
    ocr_by_id = prep["ocr_by_id"]

    ranked_map = {
        "r0_global_visual": prep["r0_cands"],
        "r1_ocr_bm25": prep["r1_cands"],
        "r2_rrf": prep["r2_cands"],
        "r2_rrf_hybrid": prep["r2_cands"],
    }
    chosen_ranked = ranked_map.get(sel_mode, prep["r2_cands"])
    active_feed = [
        select_candidates_by_policy(
            c,
            it["question"],
            policy=sel_pol,
            top_k=top_k,
            ocr_by_id=ocr_by_id,
            score_ratio_threshold=float(ret_cfg.get("score_ratio_threshold", 0.85)),
        )
        for c, it in zip(chosen_ranked, items)
    ]
    r0_k3 = [c[:3] for c in prep["r0_cands"]]

    oracle_cands = [
        [
            EvidenceCandidate(
                evidence_id=p,
                source_id=p,
                score=1.0,
                rank=r,
                modality="oracle",
                parent_id=p,
                text_snippet=ocr_by_id.get(p, "")[:200],
            )
            for r, p in enumerate(it["image_paths"], start=1)
        ]
        for it in items
    ]
    oracle_preds, oracle_meta = _eval_v0_qa(
        rt, items, oracle_cands, path_by_rel, frozen_qa.parent, group_name="oracle_qa_s", qa_mode="QA-S"
    )
    oracle_by_qid = {r["question_id"]: r["anls"] for r in oracle_preds}
    v0_r0_preds, v0_r0_meta = _eval_v0_qa(
        rt,
        items,
        r0_k3,
        path_by_rel,
        frozen_qa.parent,
        group_name="v0_r0_global_k3",
        qa_mode="QA-C0",
        oracle_by_qid=oracle_by_qid,
    )
    active_preds, active_meta = _eval_v0_qa(
        rt,
        items,
        active_feed,
        path_by_rel,
        frozen_qa.parent,
        group_name=f"v0_frozen_{sel_mode}_{sel_pol}",
        qa_mode="QA-C1",
        oracle_by_qid=oracle_by_qid,
    )

    neg_pairs = _select_verified_negatives(
        items, prep["q_embs"], prep["gallery_embs"], prep["gallery_ids"], ocr_by_id, max_items=10
    )
    neg_items = [x[0] for x in neg_pairs]
    neg_cands = [[x[1]] for x in neg_pairs]
    neg_preds, _ = _eval_v0_qa(
        rt, neg_items, neg_cands, path_by_rel, frozen_qa.parent, group_name="negative_verified", qa_mode="QA-C1"
    )

    missing_refused = 0
    for _ in range(5):
        rm = rt.answer_qa(question_vi="không có bằng chứng", images=[], evidence=[], qa_mode="QA-C1")
        if rm.status == "insufficient_evidence" and not rm.cited_evidence_ids:
            missing_refused += 1

    # Apply frozen RuntimePolicy selective gate ZERO-TUNING!
    need_vlm = bool(rp and (rp.selective or {}).get("variant", "a2_full") != "a2_fast")
    pos_sigs, a1_lats, a2_lats = _collect_verification_signals(
        rt,
        items,
        active_feed,
        active_preds,
        prep["vis_top1"],
        prep["bm25_top1"],
        ocr_by_id,
        path_by_rel,
        frozen_qa.parent,
        run_vlm_verify=need_vlm,
    )
    neg_vis = [(m["visual_sim"], 0.0) for _, _, m in neg_pairs]
    neg_bm25 = [float((prep["bm25_index"].search(it["question"], top_k=1) or [("", 0.0)])[0][1]) for it in neg_items]
    neg_sigs, _, _ = _collect_verification_signals(
        rt,
        neg_items,
        neg_cands,
        neg_preds,
        neg_vis,
        neg_bm25,
        ocr_by_id,
        path_by_rel,
        frozen_qa.parent,
        run_vlm_verify=need_vlm,
    )
    sel_report: dict[str, Any] = {
        "calibration_mode": "frozen_runtime_policy_zero_tuning",
        "missing_refusal": round(missing_refused / 5.0, 4),
    }
    if rt.selective_policy is not None:
        pos_probs = [rt.selective_policy.score(s) for s in pos_sigs]
        neg_probs = [rt.selective_policy.score(s) for s in neg_sigs]
        thr = rt.selective_policy.threshold
        pos_ans = [p >= thr for p in pos_probs]
        neg_rej = [p < thr for p in neg_probs]
        cov = sum(1 for ok in pos_ans if ok) / max(len(pos_ans), 1)
        neg_ref = sum(1 for ok in neg_rej if ok) / max(len(neg_rej), 1)
        comb_ref = (sum(1 for ok in neg_rej if ok) + missing_refused) / max(len(neg_rej) + 5, 1)
        all_p = pos_probs + neg_probs
        all_y = [1] * len(pos_probs) + [0] * len(neg_probs)
        all_l = [1.0 if float(r["anls"]) < 0.5 else 0.0 for r in active_preds] + [1.0] * len(neg_probs)
        rc = compute_risk_coverage(all_p, all_l)
        sel_report.update(
            {
                "policy_id": rp.policy_id if rp else None,
                "policy_sha256": rp.selective.get("policy_sha256") if rp else None,
                "variant": rp.selective.get("variant") if rp else None,
                "threshold": thr,
                "answerable_coverage": round(cov, 4),
                "verified_neg_refusal": round(neg_ref, 4),
                "combined_refusal": round(comb_ref, 4),
                "risk_coverage_bin": rc,
                "calibration": compute_ece_and_brier(all_p, all_y),
                "a1_verify_latency": latency_stats(a1_lats),
                "a2_verify_latency": latency_stats(a2_lats),
            }
        )
    else:
        cov = 1.0
        comb_ref = missing_refused / max(len(neg_sigs) + 5, 1)

    oracle_sum = summarize_qa_predictions(oracle_preds)
    r0_sum = summarize_qa_predictions(v0_r0_preds)
    active_sum = summarize_qa_predictions(active_preds)
    ret_active = _evaluate_candidate_rankings(items, chosen_ranked, active_feed)
    paired_vs_r0 = compute_paired_bootstrap_ci(
        [r["anls"] for r in active_preds], [r["anls"] for r in v0_r0_preds], seed=42
    )

    gates = [
        gate(
            "evidence_recall_at_5_frozen",
            ret_active["recall_at_5"] >= THRESHOLDS["evidence_recall5_min"],
            ret_active["recall_at_5"],
            THRESHOLDS["evidence_recall5_min"],
        ),
        gate(
            "rag_anls_min",
            active_sum["overall"]["ANLS"] >= THRESHOLDS["rag_anls_min"],
            active_sum["overall"]["ANLS"],
            THRESHOLDS["rag_anls_min"],
            note=f"policy={sel_mode}/{sel_pol} vs R0_k3={r0_sum['overall']['ANLS']} delta={paired_vs_r0['mean_delta']:+.4f} CI95=[{paired_vs_r0['ci_low']:+.4f},{paired_vs_r0['ci_high']:+.4f}]",
        ),
        gate(
            "oracle_qa_anls_vs_g4",
            oracle_sum["overall"]["ANLS"] >= G4_REF["oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"],
            oracle_sum["overall"]["ANLS"],
            round(G4_REF["oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"], 4),
        ),
        gate(
            "verified_negative_refusal_accuracy",
            comb_ref >= THRESHOLDS["refusal_acc_min"],
            round(comb_ref, 4),
            THRESHOLDS["refusal_acc_min"],
        ),
        gate(
            "answerable_coverage_min",
            cov >= THRESHOLDS["answerable_coverage_min"],
            round(cov, 4),
            THRESHOLDS["answerable_coverage_min"],
        ),
        gate(
            "rag_schema_valid_rate",
            active_sum["overall"]["schema_valid_rate"] >= THRESHOLDS["schema_valid_min"],
            active_sum["overall"]["schema_valid_rate"],
            THRESHOLDS["schema_valid_min"],
        ),
        gate(
            "semantic_claim_support",
            None,
            "unannotated_not_evaluated",
            None,
            note="ViInfographicVQA lacks claim-level span annotations.",
        ),
    ]
    section = {
        "split_label": "frozen_50_observed_regression_only",
        "is_regression_only_observed": True,
        "runtime_policy_id": rp.policy_id if rp else None,
        "effective_config": {
            "strategy": sel_mode,
            "selection_policy": sel_pol,
            "top_k": top_k,
            "ocr_backend": ocr_backend,
            "patch_multiple": rt.effective_qa_config.patch_multiple,
        },
        "gallery_images_used": len(prep["gallery_ids"]),
        "ocr_cache": prep["ocr_meta"],
        "retrieval_metrics_active": ret_active,
        "oracle_qa_s": oracle_sum,
        "rag_v0_r0_baseline": r0_sum,
        "rag_active": active_sum,
        "active_meta": active_meta,
        "v0_r0_meta": v0_r0_meta,
        "oracle_meta": oracle_meta,
        "paired_bootstrap_vs_r0": paired_vs_r0,
        "error_taxonomy": dict(Counter(r["error_type"] for r in active_preds)),
        "selective_answering": sel_report,
        "missing_evidence_refused": f"{missing_refused}/5",
    }
    perf = {
        "gallery_images": len(prep["gallery_ids"]),
        "global_index_s": prep["global_index_s"],
        "ocr_index_s": prep["ocr_meta"]["index_time_s"],
        "query_retrieval_latency": latency_stats(prep["q_lats_ms"]),
    }
    return {"section": section, "gates": gates}, perf, oracle_preds + v0_r0_preds + active_preds + neg_preds, ds_hashes
