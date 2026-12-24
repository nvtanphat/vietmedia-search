"""Counterfactual diagnostic and selective-answering stage helpers for dev_60 RAG ablation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from offline.evaluation import summarize_qa_predictions
from src.vietmedia.grounding import EvidenceCandidate
from src.vietmedia.serving.runtime import AIRuntime

from ..common import build_connected_component_splits
from .candidates import (
    _evaluate_candidate_rankings,
    select_candidates_by_policy,
)
from .scoring import _eval_v0_qa


def _summarize_selection_policies(
    sel_policies: dict[str, tuple[list[list[EvidenceCandidate]], list[dict[str, Any]], dict[str, Any]]],
    ret_ablation: dict[str, Any],
) -> dict[str, Any]:
    table: dict[str, Any] = {}
    for pol, (feed, p_rows, p_meta) in sel_policies.items():
        sm = summarize_qa_predictions(p_rows)
        rk = "R2_rrf_hybrid_k3" if pol == "fixed_k3" else f"R2_{pol}"
        table[pol] = {
            "overall": sm["overall"],
            "single_ANLS": sm["single"]["ANLS"],
            "multi_ANLS": sm["multi"]["ANLS"],
            "avg_images": round(sum(len(f) for f in feed) / max(len(feed), 1), 2),
            "all_required_recall_at_feed": ret_ablation[rk]["all_required_recall_at_feed"],
            "evidence_precision_at_feed": ret_ablation[rk]["evidence_precision_at_feed"],
            "meta": p_meta,
        }
    return table


def _pick_winning_strategy(
    r0_k3: list[list[EvidenceCandidate]],
    r1_k3: list[list[EvidenceCandidate]],
    v0_r0: tuple[list[dict[str, Any]], dict[str, Any]],
    v0_r1: tuple[list[dict[str, Any]], dict[str, Any]],
    sel_policies: dict[str, tuple[list[list[EvidenceCandidate]], list[dict[str, Any]], dict[str, Any]]],
    selection_table: dict[str, Any],
) -> tuple[str, str, str, int, list[list[EvidenceCandidate]], list[dict[str, Any]], dict[str, Any]]:
    winner_pol = max(
        selection_table.keys(),
        key=lambda k: (
            selection_table[k]["overall"]["ANLS"],
            selection_table[k]["all_required_recall_at_feed"],
            -selection_table[k]["avg_images"],
        ),
    )
    active_cands, active_preds, active_meta = sel_policies[winner_pol]
    candidates = {
        "r0_global_visual": (r0_k3, v0_r0[0], v0_r0[1], "fixed_k3", "dense"),
        "r1_ocr_bm25": (r1_k3, v0_r1[0], v0_r1[1], "fixed_k3", "bm25"),
        "r2_rrf_hybrid": (active_cands, active_preds, active_meta, winner_pol, "hybrid"),
    }
    winner_strat = max(candidates.keys(), key=lambda s: summarize_qa_predictions(candidates[s][1])["overall"]["ANLS"])
    cands, preds, meta, w_pol, w_mode = candidates[winner_strat]
    topk = 2 if w_pol == "fixed_k2" else (4 if w_pol == "fixed_k4" else 3)
    return winner_strat, w_mode, w_pol, topk, cands, preds, meta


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
) -> tuple[Any, ...]:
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
    selection_table = _summarize_selection_policies(sel_policies, ret_ablation)
    win = _pick_winning_strategy(r0_k3, r1_k3, v0_r0, v0_r1, sel_policies, selection_table)
    return (*win, selection_table, sel_policies)


def _build_rel_only_predictions(
    rt: AIRuntime,
    items: list[dict[str, Any]],
    active_cands: list[list[EvidenceCandidate]],
    active_preds: list[dict[str, Any]],
    oracle_preds: list[dict[str, Any]],
    oracle_by_qid: dict[str, float],
    path_by_rel: dict[str, Path],
    data_root: Path,
) -> list[dict[str, Any]]:
    rel_only_preds, rel_eval_idx, rel_eval_items, rel_eval_cands = [], [], [], []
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
        new_rel, _ = _eval_v0_qa(
            rt,
            rel_eval_items,
            rel_eval_cands,
            path_by_rel,
            data_root,
            group_name="cf_rel_only_no_distractors",
            qa_mode="QA-S",
            oracle_by_qid=oracle_by_qid,
        )
        for pos, row in zip(rel_eval_idx, new_rel):
            rel_only_preds[pos] = row
    return rel_only_preds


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
    rel_only_preds = _build_rel_only_predictions(
        rt, items, active_cands, active_preds, oracle_preds, oracle_by_qid, path_by_rel, data_root
    )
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
    return rel_only_preds, res_low_preds, res_low_meta, res_high_preds, res_high_meta


def _count_missing_refused(rt: AIRuntime) -> int:
    refused = 0
    for _ in range(5):
        rm = rt.answer_qa(question_vi="không có bằng chứng", images=[], evidence=[], qa_mode="QA-C1")
        if rm.status == "insufficient_evidence" and not rm.cited_evidence_ids:
            refused += 1
    return refused


def _partition_selective_splits(
    items: list[dict[str, Any]],
    pos_sigs: list[dict[str, Any]],
    active_preds: list[dict[str, Any]],
    neg_sigs: list[dict[str, Any]],
    neg_preds: list[dict[str, Any]],
) -> dict[str, Any]:
    fit_idx, cal_idx, eval_idx = build_connected_component_splits(items, fractions=(0.4, 0.3, 0.3), seed=42)
    n_neg = len(neg_sigs)
    n_fit_neg, n_cal_neg = max(1, n_neg // 3), max(1, n_neg // 3)
    return {
        "fit_sigs": [pos_sigs[i] for i in fit_idx] + neg_sigs[:n_fit_neg],
        "fit_y": [1] * len(fit_idx) + [0] * n_fit_neg,
        "cal_sigs": [pos_sigs[i] for i in cal_idx] + neg_sigs[n_fit_neg : n_fit_neg + n_cal_neg],
        "cal_y": [1] * len(cal_idx) + [0] * n_cal_neg,
        "cal_rows": [active_preds[i] for i in cal_idx] + neg_preds[n_fit_neg : n_fit_neg + n_cal_neg],
        "eval_sigs": [pos_sigs[i] for i in eval_idx] + neg_sigs[n_fit_neg + n_cal_neg :],
        "eval_y": [1] * len(eval_idx) + [0] * (n_neg - n_fit_neg - n_cal_neg),
        "eval_rows": [active_preds[i] for i in eval_idx] + neg_preds[n_fit_neg + n_cal_neg :],
        "split_sizes": {
            "fit_pos": len(fit_idx),
            "cal_pos": len(cal_idx),
            "eval_pos": len(eval_idx),
            "fit_neg": n_fit_neg,
            "cal_neg": n_cal_neg,
            "eval_neg": n_neg - n_fit_neg - n_cal_neg,
        },
    }


from .selective_stage import run_selective_stage  # noqa: E402,F401
