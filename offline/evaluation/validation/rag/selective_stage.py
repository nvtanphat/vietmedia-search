"""Selective answering calibration and negative verification stage for dev_60."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.vietmedia.config import ReleaseLock, canonical_json_sha256
from src.vietmedia.grounding import EvidenceCandidate
from src.vietmedia.qa import (
    SelectiveAnswerPolicy,
    compute_ece_and_brier,
    compute_risk_coverage,
    fit_conformal_risk_threshold,
)
from src.vietmedia.serving.runtime import AIRuntime

from ..common import THRESHOLDS
from .ablation_stages import _count_missing_refused
from .candidates import _FAST_FEATURE_KEYS, _FULL_FEATURE_KEYS, _select_verified_negatives
from .scoring import (
    _binary_losses,
    _collect_verification_signals,
    _compute_selective_eval_stats,
    _continuous_losses,
    _eval_v0_qa,
)


def _build_selective_report(
    label: str,
    feature_keys: list[str],
    thr: float,
    policy: SelectiveAnswerPolicy,
    crc: dict[str, Any],
    eval_probs: list[float],
    eval_y: list[int],
    eval_rows: list[dict[str, Any]],
    missing_refused: int,
) -> dict[str, Any]:
    return {
        "variant": label,
        "feature_keys": feature_keys,
        "threshold_used": round(float(thr), 4),
        "fit_threshold": policy.threshold,
        "crc": crc,
        "calibration": compute_ece_and_brier(eval_probs, eval_y),
        "risk_coverage_bin": compute_risk_coverage(eval_probs, _binary_losses(eval_y, eval_rows)),
        "risk_coverage_cont": compute_risk_coverage(eval_probs, _continuous_losses(eval_y, eval_rows)),
        **_compute_selective_eval_stats(eval_probs, eval_y, eval_rows, thr, missing_refused),
    }


def _evaluate_selective_variant(
    label: str,
    feature_keys: list[str],
    splits: dict[str, Any],
    missing_refused: int,
    *,
    lock: ReleaseLock,
    fit_split_label: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    policy = SelectiveAnswerPolicy.fit_logistic_calibrated(
        splits["fit_sigs"],
        splits["fit_y"],
        feature_keys=feature_keys,
        min_coverage=THRESHOLDS["answerable_coverage_min"],
        target_refusal_rate=THRESHOLDS["refusal_acc_min"],
    )
    cal_probs = [policy.score(s) for s in splits["cal_sigs"]]
    eval_probs = [policy.score(s) for s in splits["eval_sigs"]]
    crc = fit_conformal_risk_threshold(
        cal_probs, _binary_losses(splits["cal_y"], splits["cal_rows"]), alpha=0.25, bound_b=1.0
    )
    thr = crc["threshold"] if crc["feasible"] else policy.threshold
    report = _build_selective_report(
        label, feature_keys, thr, policy, crc, eval_probs, splits["eval_y"], splits["eval_rows"], missing_refused
    )
    sel_payload: dict[str, Any] = {
        "enabled": True,
        "variant": label,
        "fit_split": fit_split_label,
        "threshold": round(float(thr), 4),
        "bias": policy.bias,
        "feature_schema": list(feature_keys),
        "weights": policy.weights,
        "model_revision": lock.qa.model_revision,
        "adapter_sha256": lock.qa.adapter.sha256 if lock.qa.adapter else None,
    }
    sel_payload["policy_sha256"] = canonical_json_sha256(sel_payload)
    return report, sel_payload


def _write_selective_export(
    work_dir: Path, chosen_sel_export: dict[str, Any], a2_fast_export: dict[str, Any], a2_full_export: dict[str, Any]
) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    payload = {"recommended": chosen_sel_export, "a2_fast": a2_fast_export, "a2_full": a2_full_export}
    (work_dir / "selective_policy_export.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _export_selective_policy_variants(
    splits: dict[str, Any], missing_refused: int, lock: ReleaseLock, pos_sigs: list[dict[str, Any]], work_dir: Path
) -> dict[str, Any]:
    eval_cand_bin = [
        1.0 if (y == 0 or float(r["anls"]) < 0.5) else 0.0 for y, r in zip(splits["eval_y"], splits["eval_rows"])
    ]
    a1_rc = compute_risk_coverage(
        [0.5 * s["ocr_overlap"] + 0.5 * max(0.0, s["top1_visual"]) for s in splits["eval_sigs"]], eval_cand_bin
    )
    a2_fast_rep, a2_fast_export = _evaluate_selective_variant(
        "a2_fast", _FAST_FEATURE_KEYS, splits, missing_refused, lock=lock, fit_split_label="dev_60_disjoint_fit"
    )
    a2_full_rep, a2_full_export = _evaluate_selective_variant(
        "a2_full", _FULL_FEATURE_KEYS, splits, missing_refused, lock=lock, fit_split_label="dev_60_disjoint_fit"
    )
    fast_ok = (
        a2_fast_rep["eval_combined_refusal"] >= THRESHOLDS["refusal_acc_min"]
        and a2_fast_rep["eval_answerable_coverage"] >= THRESHOLDS["answerable_coverage_min"]
    )
    chosen_sel_rep, chosen_sel_export = (a2_fast_rep, a2_fast_export) if fast_ok else (a2_full_rep, a2_full_export)
    sel_policy_obj = SelectiveAnswerPolicy(
        weights=chosen_sel_export["weights"], bias=chosen_sel_export["bias"], threshold=chosen_sel_export["threshold"]
    )
    _write_selective_export(work_dir, chosen_sel_export, a2_fast_export, a2_full_export)
    return {
        "a1_rc": a1_rc,
        "eval_cand_bin": eval_cand_bin,
        "a2_fast_rep": a2_fast_rep,
        "a2_full_rep": a2_full_rep,
        "chosen_sel_rep": chosen_sel_rep,
        "chosen_sel_export": chosen_sel_export,
        "sel_flags_all": [sel_policy_obj.should_answer(s)[0] for s in pos_sigs],
    }


def _collect_pos_neg_signals(
    rt: AIRuntime,
    items: list[dict[str, Any]],
    active_cands: list[list[EvidenceCandidate]],
    active_preds: list[dict[str, Any]],
    neg_pairs: list[Any],
    neg_items: list[dict[str, Any]],
    neg_cands: list[list[EvidenceCandidate]],
    neg_preds: list[dict[str, Any]],
    prep: dict[str, Any],
    path_by_rel: dict[str, Path],
    data_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[float], list[float]]:
    pos_sigs, a1_lats, a2_lats = _collect_verification_signals(
        rt,
        items,
        active_cands,
        active_preds,
        prep["vis_top1"],
        prep["bm25_top1"],
        prep["ocr_by_id"],
        path_by_rel,
        data_root,
        run_vlm_verify=True,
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
        prep["ocr_by_id"],
        path_by_rel,
        data_root,
        run_vlm_verify=True,
    )
    return pos_sigs, neg_sigs, a1_lats, a2_lats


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
    from .ablation_stages import _partition_selective_splits

    neg_pairs = _select_verified_negatives(
        items, prep["q_embs"], prep["gallery_embs"], prep["gallery_ids"], prep["ocr_by_id"], max_items=10
    )
    neg_items, neg_cands = [x[0] for x in neg_pairs], [[x[1]] for x in neg_pairs]
    neg_preds, _ = _eval_v0_qa(
        rt, neg_items, neg_cands, path_by_rel, data_root, group_name="negative_verified", qa_mode="QA-C1"
    )
    for row, (_, _, meta) in zip(neg_preds, neg_pairs):
        row["negative_verification"] = meta
    missing_refused = _count_missing_refused(rt)
    pos_sigs, neg_sigs, a1_lats, a2_lats = _collect_pos_neg_signals(
        rt, items, active_cands, active_preds, neg_pairs, neg_items, neg_cands, neg_preds, prep, path_by_rel, data_root
    )
    for r, s in zip(active_preds + neg_preds, pos_sigs + neg_sigs):
        r["signals"] = s
    splits = _partition_selective_splits(items, pos_sigs, active_preds, neg_sigs, neg_preds)
    exported = _export_selective_policy_variants(splits, missing_refused, lock, pos_sigs, work_dir)
    return {
        "neg_preds": neg_preds,
        "missing_refused": missing_refused,
        "a1_lats": a1_lats,
        "a2_lats": a2_lats,
        "split_sizes": splits["split_sizes"],
        **exported,
    }
