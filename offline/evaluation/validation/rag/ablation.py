"""RAG parity ablation suite on dev_60 (OCR head-to-head, same-V0 R0/R1/R2, counterfactuals, A0-A3)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from offline.evaluation import normalize_qa_items, summarize_qa_predictions
from src.vietmedia.config import ReleaseLock
from src.vietmedia.grounding import EvidenceCandidate
from src.vietmedia.serving.runtime import AIRuntime

from ..common import (
    THRESHOLDS,
    compute_paired_bootstrap_ci,
    find_input_file,
    gate,
    latency_stats,
    sha256_file,
)
from ..counterfactual import attribute_counterfactual_gaps, run_ocr_backend_benchmark
from ..protocol import DEV_REF
from .ablation_stages import run_counterfactual_stage, run_selective_stage, select_dev_winner
from .candidates import _evaluate_candidate_rankings, enrich_answer_sources_from_raw
from .scoring import _eval_v0_qa, _prepare_gallery_and_rankings


def run_rag_ablation_suite(
    rt: AIRuntime,
    torch_mod: Any,
    lock: ReleaseLock,
    work_dir: Path,
    *,
    dataset_substr: str = "vms-qlora-corpus-v2",
    split_filename: str = "dev_60.jsonl",
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    """Run Task 1 + Task 2 (OCR) + Task 3 counterfactuals strictly on dev_60."""
    data_file = find_input_file(split_filename, dataset_substr)
    items = normalize_qa_items(
        [json.loads(ln) for ln in data_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    )
    items = enrich_answer_sources_from_raw(items, data_file.parent)
    ds_hashes = {"dev_60_jsonl": sha256_file(data_file)}

    prep = _prepare_gallery_and_rankings(
        rt,
        items,
        data_file.parent,
        work_dir / "ocr_cache_v3_dev_60_easyocr.json",
        ocr_backend="easyocr",
        max_gallery_images=250,
        gallery_seed=42,
    )
    print(
        f"[rag] gallery_and_easyocr_done imgs={len(prep['gallery_ids'])} ocr_s={prep['ocr_meta']['index_time_s']} siglip_s={prep['global_index_s']}",
        flush=True,
    )
    gallery_ids, path_by_rel, ocr_by_id = prep["gallery_ids"], prep["path_by_rel"], prep["ocr_by_id"]
    r0_cands, r1_cands, r2_cands = prep["r0_cands"], prep["r1_cands"], prep["r2_cands"]

    gt_union = sorted({p for it in items for p in it["image_paths"] if p in path_by_rel})
    ocr_bench = run_ocr_backend_benchmark(
        gt_union,
        path_by_rel,
        items,
        work_dir,
        easyocr_texts=ocr_by_id,
        easyocr_lats_ms=prep["ocr_lats_ms"][: len(gt_union)] if prep["ocr_lats_ms"] else [],
        easyocr_device="cuda",
    )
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
    oracle_preds, _ = _eval_v0_qa(
        rt, items, oracle_cands, path_by_rel, data_file.parent, group_name="oracle_qa_s", qa_mode="QA-S"
    )
    oracle_by_qid = {r["question_id"]: r["anls"] for r in oracle_preds}

    r0_k3, r1_k3, r2_k3 = [c[:3] for c in r0_cands], [c[:3] for c in r1_cands], [c[:3] for c in r2_cands]
    v0_r0 = _eval_v0_qa(
        rt,
        items,
        r0_k3,
        path_by_rel,
        data_file.parent,
        group_name="v0_r0_global_k3",
        qa_mode="QA-C0",
        oracle_by_qid=oracle_by_qid,
    )
    v0_r1 = _eval_v0_qa(
        rt,
        items,
        r1_k3,
        path_by_rel,
        data_file.parent,
        group_name="v0_r1_bm25_k3",
        qa_mode="QA-C1",
        oracle_by_qid=oracle_by_qid,
    )
    v0_r2 = _eval_v0_qa(
        rt,
        items,
        r2_k3,
        path_by_rel,
        data_file.parent,
        group_name="v0_r2_rrf_k3",
        qa_mode="QA-C1",
        oracle_by_qid=oracle_by_qid,
    )
    ret_ablation = {
        "R0_global_visual_k3": _evaluate_candidate_rankings(items, r0_cands, r0_k3),
        "R1_ocr_bm25_k3": _evaluate_candidate_rankings(items, r1_cands, r1_k3),
        "R2_rrf_hybrid_k3": _evaluate_candidate_rankings(items, r2_cands, r2_k3),
    }

    (
        winner_strat,
        winner_mode,
        winner_sel_pol,
        winner_top_k,
        active_cands,
        active_preds,
        active_meta,
        selection_table,
        sel_policies,
    ) = select_dev_winner(
        items,
        r0_k3,
        r1_k3,
        r2_k3,
        r2_cands,
        v0_r0,
        v0_r1,
        v0_r2,
        ret_ablation,
        rt,
        path_by_rel,
        data_file.parent,
        ocr_by_id,
        oracle_by_qid,
    )
    rel_only_preds, res_low_preds, res_low_meta, res_high_preds, res_high_meta = run_counterfactual_stage(
        rt, items, active_cands, active_preds, oracle_preds, oracle_by_qid, path_by_rel, data_file.parent
    )
    sel = run_selective_stage(
        rt, lock, items, active_cands, active_preds, prep, path_by_rel, data_file.parent, work_dir
    )
    cf_report = attribute_counterfactual_gaps(
        items,
        oracle_preds=oracle_preds,
        rag_preds=active_preds,
        rel_only_preds=rel_only_preds,
        res_low_preds=res_low_preds,
        res_high_preds=res_high_preds,
        selective_flags=sel["sel_flags_all"],
        cands_by_q=active_cands,
    )

    oracle_sum = summarize_qa_predictions(oracle_preds)
    r0_sum = summarize_qa_predictions(v0_r0[0])
    r1_sum = summarize_qa_predictions(v0_r1[0])
    r2_k3_sum = summarize_qa_predictions(v0_r2[0])
    active_sum = summarize_qa_predictions(active_preds)
    paired_vs_r0 = compute_paired_bootstrap_ci(
        [r["anls"] for r in active_preds], [r["anls"] for r in v0_r0[0]], seed=42
    )
    paired_r2_vs_r0 = compute_paired_bootstrap_ci([r["anls"] for r in v0_r2[0]], [r["anls"] for r in v0_r0[0]], seed=42)
    paired_rel_vs_active = compute_paired_bootstrap_ci(
        [r["anls"] for r in rel_only_preds], [r["anls"] for r in active_preds], seed=42
    )
    active_ret_key = {
        "r0_global_visual": "R0_global_visual_k3",
        "r1_ocr_bm25": "R1_ocr_bm25_k3",
        "r2_rrf_hybrid": "R2_rrf_hybrid_k3" if winner_sel_pol == "fixed_k3" else f"R2_{winner_sel_pol}",
    }[winner_strat]
    active_ret, chosen_sel_rep, chosen_sel_export = (
        ret_ablation[active_ret_key],
        sel["chosen_sel_rep"],
        sel["chosen_sel_export"],
    )
    gates = [
        gate(
            "evidence_recall_at_5_active",
            active_ret["recall_at_5"] >= THRESHOLDS["evidence_recall5_min"],
            active_ret["recall_at_5"],
            THRESHOLDS["evidence_recall5_min"],
            note=f"strategy={winner_strat}/{winner_sel_pol} key={active_ret_key}",
        ),
        gate(
            "rag_anls_min",
            active_sum["overall"]["ANLS"] >= THRESHOLDS["rag_anls_min"],
            active_sum["overall"]["ANLS"],
            THRESHOLDS["rag_anls_min"],
            note=f"winner={winner_strat}/{winner_sel_pol} vs R0_k3={r0_sum['overall']['ANLS']} delta={paired_vs_r0['mean_delta']:+.4f}",
        ),
        gate(
            "oracle_qa_anls_vs_ref",
            oracle_sum["overall"]["ANLS"] >= DEV_REF["dev60_oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"],
            oracle_sum["overall"]["ANLS"],
            round(DEV_REF["dev60_oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"], 4),
        ),
        gate(
            "verified_negative_refusal_accuracy",
            chosen_sel_rep["eval_combined_refusal"] >= THRESHOLDS["refusal_acc_min"],
            chosen_sel_rep["eval_combined_refusal"],
            THRESHOLDS["refusal_acc_min"],
        ),
        gate(
            "answerable_coverage_min",
            chosen_sel_rep["eval_answerable_coverage"] >= THRESHOLDS["answerable_coverage_min"],
            chosen_sel_rep["eval_answerable_coverage"],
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
        "split_label": "dev_60_disjoint",
        "is_regression_only_observed": False,
        "qwen3_vl_spatial_factor": rt.qa_adapter().grid_spec.spatial_factor,
        "gallery_images_used": len(gallery_ids),
        "gallery_images_available": prep["total_avail"],
        "ocr_cache": prep["ocr_meta"],
        "ocr_backend_benchmark": ocr_bench,
        "retrieval_ablation": ret_ablation,
        "same_v0_strategy_comparison": {
            "R0_global_visual_k3": {
                "summary": r0_sum["overall"],
                "single": r0_sum["single"]["ANLS"],
                "multi": r0_sum["multi"]["ANLS"],
                "meta": v0_r0[1],
            },
            "R1_ocr_bm25_k3": {
                "summary": r1_sum["overall"],
                "single": r1_sum["single"]["ANLS"],
                "multi": r1_sum["multi"]["ANLS"],
                "meta": v0_r1[1],
            },
            "R2_rrf_hybrid_k3": {
                "summary": r2_k3_sum["overall"],
                "single": r2_k3_sum["single"]["ANLS"],
                "multi": r2_k3_sum["multi"]["ANLS"],
                "meta": v0_r2[1],
            },
            "paired_r2_k3_vs_r0_k3": paired_r2_vs_r0,
        },
        "selection_policy_comparison_r2": selection_table,
        "selected_winner": {
            "strategy": winner_strat,
            "mode": winner_mode,
            "selection_policy": winner_sel_pol,
            "top_k": winner_top_k,
            "ocr_backend": ocr_bench["recommended_backend"],
            "meta": active_meta,
        },
        "resolution_budget_ablation": {
            "budget_0p8m": {"summary": summarize_qa_predictions(res_low_preds)["overall"], "meta": res_low_meta},
            "budget_1p2m": {"summary": active_sum["overall"], "meta": active_meta},
            "budget_1p8m": {"summary": summarize_qa_predictions(res_high_preds)["overall"], "meta": res_high_meta},
        },
        "counterfactual_analysis": cf_report,
        "paired_rel_only_vs_active": paired_rel_vs_active,
        "oracle_qa_s": oracle_sum,
        "rag_v0_r0_baseline": r0_sum,
        "rag_active": active_sum,
        "paired_bootstrap_vs_r0": paired_vs_r0,
        "error_taxonomy": dict(Counter(r["error_type"] for r in active_preds)),
        "selective_answering": {
            "split_sizes": sel["split_sizes"],
            "A0_always_answer_risk_bin": round(sum(sel["eval_cand_bin"]) / max(len(sel["eval_cand_bin"]), 1), 4),
            "A1_single_conf_aurc_bin": sel["a1_rc"]["aurc"],
            "A2_fast": sel["a2_fast_rep"],
            "A2_full": sel["a2_full_rep"],
            "recommended_variant": chosen_sel_export["variant"],
            "recommended_policy_sha256": chosen_sel_export["policy_sha256"],
            "a1_verify_latency": latency_stats(sel["a1_lats"]),
            "a2_verify_latency": latency_stats(sel["a2_lats"]),
        },
        "missing_evidence_refused": f"{sel['missing_refused']}/5",
    }
    perf = {
        "gallery_images": len(gallery_ids),
        "global_index_s": prep["global_index_s"],
        "ocr_index_s": prep["ocr_meta"]["index_time_s"],
        "query_retrieval_latency": latency_stats(prep["q_lats_ms"]),
    }
    all_preds = (
        oracle_preds
        + v0_r0[0]
        + v0_r1[0]
        + active_preds
        + rel_only_preds
        + res_low_preds
        + res_high_preds
        + sel["neg_preds"]
    )
    for pol, (_f, p_rows, _m) in sel_policies.items():
        if pol != winner_sel_pol:
            all_preds.extend(p_rows)
    return {"section": section, "gates": gates}, perf, all_preds, ds_hashes
