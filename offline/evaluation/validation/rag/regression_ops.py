"""Frozen regression selective scoring and report/gate builders."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from src.vietmedia.config import RuntimePolicy
from src.vietmedia.config.policy import OCRPolicyConfig, RetrievalPolicyConfig
from src.vietmedia.grounding import EvidenceCandidate
from src.vietmedia.qa import compute_ece_and_brier, compute_risk_coverage
from src.vietmedia.serving.runtime import AIRuntime

from ..common import G4_REF, THRESHOLDS, gate, latency_stats
from .candidates import _select_verified_negatives
from .scoring import _collect_verification_signals, _eval_v0_qa


def _compute_frozen_selective_summary(
    rt: AIRuntime,
    rp: RuntimePolicy | None,
    pos_sigs: list[dict[str, Any]],
    neg_sigs: list[dict[str, Any]],
    active_preds: list[dict[str, Any]],
    missing_refused: int,
    a1_lats: list[float],
    a2_lats: list[float],
) -> tuple[dict[str, Any], float, float]:
    sel_report: dict[str, Any] = {
        "calibration_mode": "frozen_runtime_policy_zero_tuning",
        "missing_refusal": round(missing_refused / 5.0, 4),
    }
    if rt.selective_policy is None:
        return sel_report, 1.0, missing_refused / max(len(neg_sigs) + 5, 1)
    thr = rt.selective_policy.threshold
    pos_p, neg_p = [rt.selective_policy.score(s) for s in pos_sigs], [rt.selective_policy.score(s) for s in neg_sigs]
    cov = sum(p >= thr for p in pos_p) / max(len(pos_p), 1)
    neg_ref_n = sum(p < thr for p in neg_p)
    comb_ref = (neg_ref_n + missing_refused) / max(len(neg_p) + 5, 1)
    all_p = pos_p + neg_p
    all_l = [1.0 if float(r["anls"]) < 0.5 else 0.0 for r in active_preds] + [1.0] * len(neg_p)
    sel_meta = (
        {"policy_id": rp.policy_id, "policy_sha256": rp.selective.policy_sha256, "variant": rp.selective.variant}
        if rp
        else {"policy_id": None, "policy_sha256": None, "variant": None}
    )
    sel_report.update(
        **sel_meta,
        threshold=thr,
        answerable_coverage=round(cov, 4),
        verified_neg_refusal=round(neg_ref_n / max(len(neg_p), 1), 4),
        combined_refusal=round(comb_ref, 4),
        risk_coverage_bin=compute_risk_coverage(all_p, all_l),
        calibration=compute_ece_and_brier(all_p, [1] * len(pos_p) + [0] * len(neg_p)),
        a1_verify_latency=latency_stats(a1_lats),
        a2_verify_latency=latency_stats(a2_lats),
    )
    return sel_report, cov, comb_ref


def _eval_frozen_negatives(
    rt: AIRuntime, items: list[dict[str, Any]], prep: dict[str, Any], frozen_root: Path
) -> tuple[list[tuple[Any, ...]], list[dict[str, Any]], list[list[EvidenceCandidate]], list[dict[str, Any]], int]:
    neg_pairs = _select_verified_negatives(
        items, prep["q_embs"], prep["gallery_embs"], prep["gallery_ids"], prep["ocr_by_id"], max_items=10
    )
    neg_items, neg_cands = [x[0] for x in neg_pairs], [[x[1]] for x in neg_pairs]
    neg_preds, _ = _eval_v0_qa(
        rt, neg_items, neg_cands, prep["path_by_rel"], frozen_root, group_name="negative_verified", qa_mode="QA-C1"
    )
    missing_refused = sum(
        1
        for _ in range(5)
        if rt.answer_qa(question_vi="không có bằng chứng", images=[], evidence=[], qa_mode="QA-C1").status
        == "insufficient_evidence"
    )
    return neg_pairs, neg_items, neg_cands, neg_preds, missing_refused


def _collect_frozen_neg_signals(
    rt: AIRuntime,
    neg_pairs: list[tuple[Any, ...]],
    neg_items: list[dict[str, Any]],
    neg_cands: list[list[EvidenceCandidate]],
    neg_preds: list[dict[str, Any]],
    prep: dict[str, Any],
    frozen_root: Path,
    need_vlm: bool,
) -> list[dict[str, Any]]:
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
        prep["path_by_rel"],
        frozen_root,
        run_vlm_verify=need_vlm,
    )
    return neg_sigs


def _score_frozen_selective(
    rt: AIRuntime,
    rp: RuntimePolicy | None,
    items: list[dict[str, Any]],
    active_feed: list[list[EvidenceCandidate]],
    active_preds: list[dict[str, Any]],
    prep: dict[str, Any],
    frozen_root: Path,
) -> tuple[dict[str, Any], float, float, list[dict[str, Any]]]:
    neg_pairs, neg_items, neg_cands, neg_preds, missing_refused = _eval_frozen_negatives(rt, items, prep, frozen_root)
    need_vlm = bool(rp and rp.selective.variant != "a2_fast")
    pos_sigs, a1_l, a2_l = _collect_verification_signals(
        rt,
        items,
        active_feed,
        active_preds,
        prep["vis_top1"],
        prep["bm25_top1"],
        prep["ocr_by_id"],
        prep["path_by_rel"],
        frozen_root,
        run_vlm_verify=need_vlm,
    )
    neg_sigs = _collect_frozen_neg_signals(rt, neg_pairs, neg_items, neg_cands, neg_preds, prep, frozen_root, need_vlm)
    sel_report, cov, comb_ref = _compute_frozen_selective_summary(
        rt, rp, pos_sigs, neg_sigs, active_preds, missing_refused, a1_l, a2_l
    )
    return sel_report, cov, comb_ref, neg_preds


def _frozen_gate_rows(
    sel_mode: str,
    sel_pol: str,
    ret_active: dict[str, Any],
    active_sum: dict[str, Any],
    r0_sum: dict[str, Any],
    oracle_sum: dict[str, Any],
    paired_vs_r0: dict[str, Any],
    comb_ref: float,
    cov: float,
) -> list[tuple[str, bool | None, Any, Any, str]]:
    ora_ref = round(G4_REF["oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"], 4)
    rag_note = f"policy={sel_mode}/{sel_pol} vs R0_k3={r0_sum['overall']['ANLS']} delta={paired_vs_r0['mean_delta']:+.4f} CI95=[{paired_vs_r0['ci_low']:+.4f},{paired_vs_r0['ci_high']:+.4f}]"
    rec5, rag_anls = ret_active["recall_at_5"], active_sum["overall"]["ANLS"]
    ora_anls, sch_rate = oracle_sum["overall"]["ANLS"], active_sum["overall"]["schema_valid_rate"]
    specs = [
        ("evidence_recall_at_5_frozen", rec5, THRESHOLDS["evidence_recall5_min"], ""),
        ("rag_anls_min", rag_anls, THRESHOLDS["rag_anls_min"], rag_note),
        ("oracle_qa_anls_vs_g4", ora_anls, ora_ref, ""),
        ("verified_negative_refusal_accuracy", round(comb_ref, 4), THRESHOLDS["refusal_acc_min"], ""),
        ("answerable_coverage_min", round(cov, 4), THRESHOLDS["answerable_coverage_min"], ""),
        ("rag_schema_valid_rate", sch_rate, THRESHOLDS["schema_valid_min"], ""),
    ]
    rows: list[tuple[str, bool | None, Any, Any, str]] = [(n, v >= t, v, t, note) for n, v, t, note in specs]
    rows.append(
        (
            "semantic_claim_support",
            None,
            "unannotated_not_evaluated",
            None,
            "ViInfographicVQA lacks claim-level span annotations.",
        )
    )
    return rows


def _build_frozen_gates(
    sel_mode: str,
    sel_pol: str,
    ret_active: dict[str, Any],
    active_sum: dict[str, Any],
    r0_sum: dict[str, Any],
    oracle_sum: dict[str, Any],
    paired_vs_r0: dict[str, Any],
    comb_ref: float,
    cov: float,
) -> list[dict[str, Any]]:
    rows = _frozen_gate_rows(sel_mode, sel_pol, ret_active, active_sum, r0_sum, oracle_sum, paired_vs_r0, comb_ref, cov)
    return [gate(n, ok, val, thr, note=note) for n, ok, val, thr, note in rows]


def _build_frozen_section(
    rt: AIRuntime,
    rp: RuntimePolicy | None,
    ret_cfg: RetrievalPolicyConfig,
    ocr_cfg: OCRPolicyConfig,
    **kw: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    prep, sel_report = kw["prep"], kw["sel_report"]
    section = {
        "split_label": "frozen_50_observed_regression_only",
        "is_regression_only_observed": True,
        "runtime_policy_id": rp.policy_id if rp else None,
        "effective_config": {
            "strategy": ret_cfg.strategy,
            "selection_policy": ret_cfg.selection_policy,
            "top_k": ret_cfg.top_k,
            "ocr_backend": ocr_cfg.backend,
            "patch_multiple": rt.effective_qa_config.patch_multiple,
        },
        "gallery_images_used": len(prep["gallery_ids"]),
        "ocr_cache": prep["ocr_meta"],
        "retrieval_metrics_active": kw["ret_active"],
        "oracle_qa_s": kw["oracle_sum"],
        "rag_v0_r0_baseline": kw["r0_sum"],
        "rag_active": kw["active_sum"],
        "active_meta": kw["active_meta"],
        "v0_r0_meta": kw["v0_r0_meta"],
        "oracle_meta": kw["oracle_meta"],
        "paired_bootstrap_vs_r0": kw["paired_vs_r0"],
        "error_taxonomy": dict(Counter(r["error_type"] for r in kw["active_preds"])),
        "selective_answering": sel_report,
        "missing_evidence_refused": f"{round(sel_report['missing_refusal'] * 5)}/5",
    }
    perf = {
        "gallery_images": len(prep["gallery_ids"]),
        "global_index_s": prep["global_index_s"],
        "ocr_index_s": prep["ocr_meta"]["index_time_s"],
        "query_retrieval_latency": latency_stats(prep["q_lats_ms"]),
    }
    return section, perf
