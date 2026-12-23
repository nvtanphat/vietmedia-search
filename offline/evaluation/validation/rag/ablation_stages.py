"""Counterfactual diagnostic and selective-answering stage helpers for dev_60 RAG ablation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from offline.evaluation import summarize_qa_predictions
from src.vietmedia.config import ReleaseLock
from src.vietmedia.grounding import EvidenceCandidate
from src.vietmedia.qa import SelectiveAnswerPolicy, compute_risk_coverage
from src.vietmedia.serving.runtime import AIRuntime

from ..common import THRESHOLDS, build_connected_component_splits
from .candidates import (
    _FAST_FEATURE_KEYS,
    _FULL_FEATURE_KEYS,
    _evaluate_candidate_rankings,
    _select_verified_negatives,
    select_candidates_by_policy,
)
from .scoring import _collect_verification_signals, _eval_v0_qa, _evaluate_selective_variant


def select_dev_winner(
    items: list[dict[str, Any]],
    r0_k3: list[list[EvidenceCandidate]],
    r1_k3: list[list[EvidenceCandidate]],
    r2_k3: list[list[EvidenceCandidate]],
    r2_cands: list[list[EvidenceCandidate]],
    v0_r0: tuple[list[dict[str, Any]], dict[str, Any]],
    v0_r1: tuple[list[dict[str, Any]], dict[str, Any]],
    v0_r2: tuple[list[dict[str, Any]], dict[str, Any]],
    ret_ablation: dict[str, Any],
    rt: AIRuntime,
    path_by_rel: dict[str, Path],
    data_root: Path,
    ocr_by_id: dict[str, str],
    oracle_by_qid: dict[str, float],
) -> tuple[
    str,
    str,
    str,
    int,
    list[list[EvidenceCandidate]],
    list[dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    """Select winning retrieval strategy and evidence-selection policy on dev_60 only."""
    sel_policies: dict[str, tuple[list[list[EvidenceCandidate]], list[dict[str, Any]], dict[str, Any]]] = {
        "fixed_k3": (r2_k3, v0_r2[0], v0_r2[1])
    }
    for pol in ("fixed_k2", "fixed_k4", "adaptive_score_ratio", "relevance_aware_rrf"):
        feed = [
            select_candidates_by_policy(c, it["question"], policy=pol, ocr_by_id=ocr_by_id)
            for c, it in zip(r2_cands, items)
        ]
        p_rows, p_meta = _eval_v0_qa(
            rt,
            items,
            feed,
            path_by_rel,
            data_root,
            group_name=f"v0_r2_{pol}",
            qa_mode="QA-C1",
            oracle_by_qid=oracle_by_qid,
        )
        sel_policies[pol] = (feed, p_rows, p_meta)
        ret_ablation[f"R2_{pol}"] = _evaluate_candidate_rankings(items, r2_cands, feed)
        print(f"[rag] sel_policy_done {pol} anls={summarize_qa_predictions(p_rows)['overall']['ANLS']}", flush=True)

    selection_table: dict[str, Any] = {}
    for pol, (feed, p_rows, p_meta) in sel_policies.items():
        sm = summarize_qa_predictions(p_rows)
        rk = "R2_rrf_hybrid_k3" if pol == "fixed_k3" else f"R2_{pol}"
        selection_table[pol] = {
            "overall": sm["overall"],
            "single_ANLS": sm["single"]["ANLS"],
            "multi_ANLS": sm["multi"]["ANLS"],
            "avg_images": round(sum(len(f) for f in feed) / max(len(feed), 1), 2),
            "all_required_recall_at_feed": ret_ablation[rk]["all_required_recall_at_feed"],
            "evidence_precision_at_feed": ret_ablation[rk]["evidence_precision_at_feed"],
            "meta": p_meta,
        }
    winner_pol = max(
        selection_table.keys(),
        key=lambda k: (
            selection_table[k]["overall"]["ANLS"],
            selection_table[k]["all_required_recall_at_feed"],
            -selection_table[k]["avg_images"],
        ),
    )
    active_cands, active_preds, active_meta = sel_policies[winner_pol]
    strategy_candidates = {
        "r0_global_visual": (r0_k3, v0_r0[0], v0_r0[1], "fixed_k3", "dense"),
        "r1_ocr_bm25": (r1_k3, v0_r1[0], v0_r1[1], "fixed_k3", "bm25"),
        "r2_rrf_hybrid": (active_cands, active_preds, active_meta, winner_pol, "hybrid"),
    }
    winner_strat = max(
        strategy_candidates.keys(), key=lambda s: summarize_qa_predictions(strategy_candidates[s][1])["overall"]["ANLS"]
    )
    active_cands, active_preds, active_meta, winner_sel_pol, winner_mode = strategy_candidates[winner_strat]
    winner_top_k = 2 if winner_sel_pol == "fixed_k2" else (4 if winner_sel_pol == "fixed_k4" else 3)
    return (
        winner_strat,
        winner_mode,
        winner_sel_pol,
        winner_top_k,
        active_cands,
        active_preds,
        active_meta,
        selection_table,
        sel_policies,
    )


def run_counterfactual_stage(
    rt: AIRuntime,
    items: list[dict[str, Any]],
    active_cands: list[list[EvidenceCandidate]],
    active_preds: list[dict[str, Any]],
    oracle_preds: list[dict[str, Any]],
    oracle_by_qid: dict[str, float],
    path_by_rel: dict[str, Path],
    data_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run distractor-removed and resolution-budget counterfactual checks on dev_60."""
    rel_only_preds: list[dict[str, Any]] = []
    rel_eval_idx: list[int] = []
    rel_eval_items: list[dict[str, Any]] = []
    rel_eval_cands: list[list[EvidenceCandidate]] = []
    for i, (it, cands) in enumerate(zip(items, active_cands)):
        gt_set = set(it["image_paths"])
        rel = [c for c in cands if c.source_id in gt_set]
        if not rel:
            rel_only_preds.append({**active_preds[i], "suite_group": "cf_rel_only_empty_miss"})
        elif {c.source_id for c in rel} == gt_set:
            rel_only_preds.append({**oracle_preds[i], "suite_group": "cf_rel_only_reused_oracle"})
        elif len(rel) == len(cands):
            rel_only_preds.append({**active_preds[i], "suite_group": "cf_rel_only_reused_active"})
        else:
            rel_only_preds.append({})
            rel_eval_idx.append(i)
            rel_eval_items.append(it)
            rel_eval_cands.append(rel)
    if rel_eval_items:
        new_rel_preds, _ = _eval_v0_qa(
            rt,
            rel_eval_items,
            rel_eval_cands,
            path_by_rel,
            data_root,
            group_name="cf_rel_only_no_distractors",
            qa_mode="QA-S",
            oracle_by_qid=oracle_by_qid,
        )
        for pos, row in zip(rel_eval_idx, new_rel_preds):
            rel_only_preds[pos] = row

    res_low_preds, res_low_meta = _eval_v0_qa(
        rt,
        items,
        active_cands,
        path_by_rel,
        data_root,
        group_name="cf_res_0p8m",
        qa_mode="QA-C1",
        total_pixel_budget=800_000,
        oracle_by_qid=oracle_by_qid,
        return_logprobs=False,
    )
    res_high_preds, res_high_meta = _eval_v0_qa(
        rt,
        items,
        active_cands,
        path_by_rel,
        data_root,
        group_name="cf_res_1p8m",
        qa_mode="QA-C1",
        total_pixel_budget=1_800_000,
        oracle_by_qid=oracle_by_qid,
        return_logprobs=False,
    )
    print(
        f"[rag] counterfactuals_done res0p8={summarize_qa_predictions(res_low_preds)['overall']['ANLS']} res1p8={summarize_qa_predictions(res_high_preds)['overall']['ANLS']}",
        flush=True,
    )
    return rel_only_preds, res_low_preds, res_low_meta, res_high_preds, res_high_meta


def run_selective_stage(
    rt: AIRuntime,
    lock: ReleaseLock,
    items: list[dict[str, Any]],
    active_cands: list[list[EvidenceCandidate]],
    active_preds: list[dict[str, Any]],
    prep: dict[str, Any],
    path_by_rel: dict[str, Path],
    data_root: Path,
    work_dir: Path,
) -> dict[str, Any]:
    """Run verified negative checks, fit A2_fast/A2_full on disjoint dev_60, and export policy."""
    gallery_ids, ocr_by_id = prep["gallery_ids"], prep["ocr_by_id"]
    neg_pairs = _select_verified_negatives(
        items, prep["q_embs"], prep["gallery_embs"], gallery_ids, ocr_by_id, max_items=10
    )
    neg_items = [x[0] for x in neg_pairs]
    neg_cands = [[x[1]] for x in neg_pairs]
    neg_preds, _ = _eval_v0_qa(
        rt, neg_items, neg_cands, path_by_rel, data_root, group_name="negative_verified", qa_mode="QA-C1"
    )
    for row, (_, _, meta) in zip(neg_preds, neg_pairs):
        row["negative_verification"] = meta

    missing_refused = 0
    for _ in range(5):
        rm = rt.answer_qa(question_vi="không có bằng chứng", images=[], evidence=[], qa_mode="QA-C1")
        if rm.status == "insufficient_evidence" and not rm.cited_evidence_ids:
            missing_refused += 1

    pos_sigs, a1_lats, a2_lats = _collect_verification_signals(
        rt,
        items,
        active_cands,
        active_preds,
        prep["vis_top1"],
        prep["bm25_top1"],
        ocr_by_id,
        path_by_rel,
        data_root,
        run_vlm_verify=True,
    )
    neg_vis = [(m["visual_sim"], 0.0) for _, _, m in neg_pairs]
    neg_bm25 = [float((prep["bm25_index"].search(it["question"], top_k=1) or [("", 0.0)])[0][1]) for it in neg_items]
    neg_sigs, _, _ = _collect_verification_signals(
        rt, neg_items, neg_cands, neg_preds, neg_vis, neg_bm25, ocr_by_id, path_by_rel, data_root, run_vlm_verify=True
    )
    for r, s in zip(active_preds, pos_sigs):
        r["signals"] = s
    for r, s in zip(neg_preds, neg_sigs):
        r["signals"] = s

    fit_idx, cal_idx, eval_idx = build_connected_component_splits(items, fractions=(0.4, 0.3, 0.3), seed=42)
    n_neg = len(neg_sigs)
    n_fit_neg, n_cal_neg = max(1, n_neg // 3), max(1, n_neg // 3)
    fit_sigs = [pos_sigs[i] for i in fit_idx] + neg_sigs[:n_fit_neg]
    fit_y = [1] * len(fit_idx) + [0] * n_fit_neg
    cal_sigs = [pos_sigs[i] for i in cal_idx] + neg_sigs[n_fit_neg : n_fit_neg + n_cal_neg]
    cal_y = [1] * len(cal_idx) + [0] * n_cal_neg
    cal_rows = [active_preds[i] for i in cal_idx] + neg_preds[n_fit_neg : n_fit_neg + n_cal_neg]
    eval_sigs = [pos_sigs[i] for i in eval_idx] + neg_sigs[n_fit_neg + n_cal_neg :]
    eval_y = [1] * len(eval_idx) + [0] * (n_neg - n_fit_neg - n_cal_neg)
    eval_rows = [active_preds[i] for i in eval_idx] + neg_preds[n_fit_neg + n_cal_neg :]

    eval_cand_bin = [1.0 if (y == 0 or float(r["anls"]) < 0.5) else 0.0 for y, r in zip(eval_y, eval_rows)]
    a1_eval_confs = [0.5 * s["ocr_overlap"] + 0.5 * max(0.0, s["top1_visual"]) for s in eval_sigs]
    a1_rc = compute_risk_coverage(a1_eval_confs, eval_cand_bin)

    a2_fast_rep, a2_fast_export = _evaluate_selective_variant(
        "a2_fast",
        _FAST_FEATURE_KEYS,
        fit_sigs,
        fit_y,
        cal_sigs,
        cal_y,
        cal_rows,
        eval_sigs,
        eval_y,
        eval_rows,
        missing_refused,
        lock=lock,
        fit_split_label="dev_60_disjoint_fit",
    )
    a2_full_rep, a2_full_export = _evaluate_selective_variant(
        "a2_full",
        _FULL_FEATURE_KEYS,
        fit_sigs,
        fit_y,
        cal_sigs,
        cal_y,
        cal_rows,
        eval_sigs,
        eval_y,
        eval_rows,
        missing_refused,
        lock=lock,
        fit_split_label="dev_60_disjoint_fit",
    )
    fast_ok = (
        a2_fast_rep["eval_combined_refusal"] >= THRESHOLDS["refusal_acc_min"]
        and a2_fast_rep["eval_answerable_coverage"] >= THRESHOLDS["answerable_coverage_min"]
    )
    chosen_sel_rep, chosen_sel_export = (a2_fast_rep, a2_fast_export) if fast_ok else (a2_full_rep, a2_full_export)
    sel_policy_obj = SelectiveAnswerPolicy(
        weights=chosen_sel_export["weights"], bias=chosen_sel_export["bias"], threshold=chosen_sel_export["threshold"]
    )
    sel_flags_all = [sel_policy_obj.should_answer(s)[0] for s in pos_sigs]
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "selective_policy_export.json").write_text(
        json.dumps(
            {"recommended": chosen_sel_export, "a2_fast": a2_fast_export, "a2_full": a2_full_export},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {
        "neg_preds": neg_preds,
        "missing_refused": missing_refused,
        "sel_flags_all": sel_flags_all,
        "chosen_sel_rep": chosen_sel_rep,
        "chosen_sel_export": chosen_sel_export,
        "a2_fast_rep": a2_fast_rep,
        "a2_full_rep": a2_full_rep,
        "a1_rc": a1_rc,
        "eval_cand_bin": eval_cand_bin,
        "a1_lats": a1_lats,
        "a2_lats": a2_lats,
        "split_sizes": {
            "fit_pos": len(fit_idx),
            "cal_pos": len(cal_idx),
            "eval_pos": len(eval_idx),
            "fit_neg": n_fit_neg,
            "cal_neg": n_cal_neg,
            "eval_neg": n_neg - n_fit_neg - n_cal_neg,
        },
    }
