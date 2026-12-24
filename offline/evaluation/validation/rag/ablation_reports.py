"""Gate and report section assembly for the dev_60 RAG ablation suite."""

from __future__ import annotations

from collections import Counter
from typing import Any

from offline.evaluation import summarize_qa_predictions
from src.vietmedia.serving.runtime import AIRuntime

from ..common import THRESHOLDS, compute_paired_bootstrap_ci, gate, latency_stats
from ..protocol import DEV_REF


def _ablation_gate_rows(kw: dict[str, Any]) -> list[tuple[str, bool | None, Any, Any, str]]:
    ws, wp, ark, ar = kw["winner_strat"], kw["winner_sel_pol"], kw["active_ret_key"], kw["active_ret"]
    asum, r0s, osum, csel, pvr = (
        kw["active_sum"],
        kw["r0_sum"],
        kw["oracle_sum"],
        kw["chosen_sel_rep"],
        kw["paired_vs_r0"],
    )
    ora_ref = round(DEV_REF["dev60_oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"], 4)
    rag_note = f"winner={ws}/{wp} vs R0_k3={r0s['overall']['ANLS']} delta={pvr['mean_delta']:+.4f}"
    r5, aanls, oanls = ar["recall_at_5"], asum["overall"]["ANLS"], osum["overall"]["ANLS"]
    cref, acov, sch = (
        csel["eval_combined_refusal"],
        csel["eval_answerable_coverage"],
        asum["overall"]["schema_valid_rate"],
    )
    specs = [
        ("evidence_recall_at_5_active", r5, THRESHOLDS["evidence_recall5_min"], f"strategy={ws}/{wp} key={ark}"),
        ("rag_anls_min", aanls, THRESHOLDS["rag_anls_min"], rag_note),
        ("oracle_qa_anls_vs_ref", oanls, ora_ref, ""),
        ("verified_negative_refusal_accuracy", cref, THRESHOLDS["refusal_acc_min"], ""),
        ("answerable_coverage_min", acov, THRESHOLDS["answerable_coverage_min"], ""),
        ("rag_schema_valid_rate", sch, THRESHOLDS["schema_valid_min"], ""),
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


def build_ablation_gates(**kw: Any) -> list[dict[str, Any]]:
    """Build dev_60 RAG ablation acceptance gates."""
    return [gate(n, ok, val, thr, note=note) for n, ok, val, thr, note in _ablation_gate_rows(kw)]


def _build_strategy_comparison(
    r0_sum: dict[str, Any],
    r1_sum: dict[str, Any],
    r2_k3_sum: dict[str, Any],
    v0_r0: Any,
    v0_r1: Any,
    v0_r2: Any,
    paired_r2_vs_r0: dict[str, Any],
) -> dict[str, Any]:
    return {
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
    }


def _build_selective_section(sel: dict[str, Any]) -> dict[str, Any]:
    return {
        "split_sizes": sel["split_sizes"],
        "A0_always_answer_risk_bin": round(sum(sel["eval_cand_bin"]) / max(len(sel["eval_cand_bin"]), 1), 4),
        "A1_single_conf_aurc_bin": sel["a1_rc"]["aurc"],
        "A2_fast": sel["a2_fast_rep"],
        "A2_full": sel["a2_full_rep"],
        "recommended_variant": sel["chosen_sel_export"]["variant"],
        "recommended_policy_sha256": sel["chosen_sel_export"]["policy_sha256"],
        "a1_verify_latency": latency_stats(sel["a1_lats"]),
        "a2_verify_latency": latency_stats(sel["a2_lats"]),
    }


def _build_res_budget_dict(
    res_low: tuple[list[dict[str, Any]], dict[str, Any]],
    res_high: tuple[list[dict[str, Any]], dict[str, Any]],
    active_sum: dict[str, Any],
    active_meta: dict[str, Any],
) -> dict[str, Any]:
    return {
        "budget_0p8m": {"summary": summarize_qa_predictions(res_low[0])["overall"], "meta": res_low[1]},
        "budget_1p2m": {"summary": active_sum["overall"], "meta": active_meta},
        "budget_1p8m": {"summary": summarize_qa_predictions(res_high[0])["overall"], "meta": res_high[1]},
    }


def _build_ablation_section_core(
    rt: AIRuntime, kw: dict[str, Any], summaries: dict[str, Any], paired: dict[str, Any], sel_win: dict[str, Any]
) -> dict[str, Any]:
    prep, ocr_bench, sel = kw["prep"], kw["ocr_bench"], kw["sel"]
    strat_cmp = _build_strategy_comparison(
        summaries["r0"], summaries["r1"], summaries["r2"], kw["v0_r0"], kw["v0_r1"], kw["v0_r2"], paired["r2_vs_r0"]
    )
    active_preds, active_meta = kw["winner"][5], kw["winner"][6]
    return {
        "split_label": "dev_60_disjoint",
        "is_regression_only_observed": False,
        "qwen3_vl_spatial_factor": rt.qa_adapter().grid_spec.spatial_factor,
        "gallery_images_used": len(prep["gallery_ids"]),
        "gallery_images_available": prep["total_avail"],
        "ocr_cache": prep["ocr_meta"],
        "ocr_backend_benchmark": ocr_bench,
        "retrieval_ablation": kw["ret_ablation"],
        "same_v0_strategy_comparison": strat_cmp,
        "selection_policy_comparison_r2": kw["selection_table"],
        "selected_winner": sel_win,
        "resolution_budget_ablation": _build_res_budget_dict(
            kw["res_low"], kw["res_high"], summaries["active"], active_meta
        ),
        "counterfactual_analysis": kw["cf_report"],
        "paired_rel_only_vs_active": paired["rel"],
        "oracle_qa_s": summaries["oracle"],
        "rag_v0_r0_baseline": summaries["r0"],
        "rag_active": summaries["active"],
        "paired_bootstrap_vs_r0": paired["vs_r0"],
        "error_taxonomy": dict(Counter(r["error_type"] for r in active_preds)),
        "selective_answering": _build_selective_section(sel),
        "missing_evidence_refused": f"{sel['missing_refused']}/5",
    }


def _assemble_ablation_dicts(
    rt: AIRuntime, kw: dict[str, Any], summaries: dict[str, Any], paired: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    w_strat, w_mode, w_pol, w_topk, _, _, active_meta = kw["winner"]
    prep, ocr_bench = kw["prep"], kw["ocr_bench"]
    sel_win = {
        "strategy": w_strat,
        "mode": w_mode,
        "selection_policy": w_pol,
        "top_k": w_topk,
        "ocr_backend": ocr_bench["recommended_backend"],
        "meta": active_meta,
    }
    section = _build_ablation_section_core(rt, kw, summaries, paired, sel_win)
    perf = {
        "gallery_images": len(prep["gallery_ids"]),
        "global_index_s": prep["global_index_s"],
        "ocr_index_s": prep["ocr_meta"]["index_time_s"],
        "query_retrieval_latency": latency_stats(prep["q_lats_ms"]),
    }
    return section, perf


def build_ablation_section(rt: AIRuntime, **kw: Any) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Assemble ablation report section, gates, and performance summary."""
    w_strat, _, w_pol, _, _, active_preds, _ = kw["winner"]
    v0_r0, v0_r1, v0_r2 = kw["v0_r0"], kw["v0_r1"], kw["v0_r2"]
    summaries = {
        "oracle": summarize_qa_predictions(kw["oracle_preds"]),
        "r0": summarize_qa_predictions(v0_r0[0]),
        "r1": summarize_qa_predictions(v0_r1[0]),
        "r2": summarize_qa_predictions(v0_r2[0]),
        "active": summarize_qa_predictions(active_preds),
    }
    paired = {
        "vs_r0": compute_paired_bootstrap_ci([r["anls"] for r in active_preds], [r["anls"] for r in v0_r0[0]], seed=42),
        "r2_vs_r0": compute_paired_bootstrap_ci([r["anls"] for r in v0_r2[0]], [r["anls"] for r in v0_r0[0]], seed=42),
        "rel": compute_paired_bootstrap_ci(
            [r["anls"] for r in kw["rel_only_preds"]], [r["anls"] for r in active_preds], seed=42
        ),
    }
    ret_keys = {
        "r0_global_visual": "R0_global_visual_k3",
        "r1_ocr_bm25": "R1_ocr_bm25_k3",
        "r2_rrf_hybrid": "R2_rrf_hybrid_k3" if w_pol == "fixed_k3" else f"R2_{w_pol}",
    }
    active_ret_key = ret_keys[w_strat]
    gates = build_ablation_gates(
        winner_strat=w_strat,
        winner_sel_pol=w_pol,
        active_ret_key=active_ret_key,
        active_ret=kw["ret_ablation"][active_ret_key],
        active_sum=summaries["active"],
        r0_sum=summaries["r0"],
        oracle_sum=summaries["oracle"],
        chosen_sel_rep=kw["sel"]["chosen_sel_rep"],
        paired_vs_r0=paired["vs_r0"],
    )
    section, perf = _assemble_ablation_dicts(rt, kw, summaries, paired)
    return section, perf, gates
