"""Report and gate builders for the multi-hop Multimodal RAG ablation suite."""

from __future__ import annotations

import time
from typing import Any

from ..common import G4_REF, THRESHOLDS, gate
from .suite_ops import _CONFIGS, _MULTI_ANLS_MIN


def _build_quality_gates(
    leakage: dict[str, int], w_hold: dict[str, Any], sel_eval: dict[str, Any]
) -> list[dict[str, Any]]:
    l_sel, r_sel = sel_eval.get("frozen_a2_to_holdout"), sel_eval["refit_a2_cal_to_holdout"]
    cov_min, ref_min = THRESHOLDS["answerable_coverage_min"], THRESHOLDS["refusal_acc_min"]
    l_cov = (l_sel["answerable_coverage"] >= cov_min) if l_sel else None
    l_ref = (l_sel["verified_neg_refusal"] >= ref_min) if l_sel else None
    l_note = "Locked production selective policy (frozen_a2) transferred without tuning."
    return [
        gate("val300_leakage_zero", all(v == 0 for v in leakage.values()), leakage, 0),
        gate(
            "holdout_evidence_recall5",
            w_hold["retrieval"]["recall_at_5"] >= THRESHOLDS["evidence_recall5_min"],
            w_hold["retrieval"]["recall_at_5"],
            THRESHOLDS["evidence_recall5_min"],
        ),
        gate(
            "holdout_overall_rag_anls",
            w_hold["ANLS"] >= THRESHOLDS["rag_anls_min"],
            w_hold["ANLS"],
            THRESHOLDS["rag_anls_min"],
        ),
        gate("holdout_multi_rag_anls", w_hold["multi_anls"] >= _MULTI_ANLS_MIN, w_hold["multi_anls"], _MULTI_ANLS_MIN),
        gate(
            "holdout_locked_a2_coverage", l_cov, l_sel["answerable_coverage"] if l_sel else None, cov_min, note=l_note
        ),
        gate(
            "holdout_locked_a2_refusal", l_ref, l_sel["verified_neg_refusal"] if l_sel else None, ref_min, note=l_note
        ),
        gate(
            "holdout_refit_a2_coverage",
            r_sel["answerable_coverage"] >= cov_min,
            r_sel["answerable_coverage"],
            cov_min,
            note="Diagnostic candidate refit calibrated on val_300 calibration (n=60).",
        ),
    ]


def _build_multihop_gates(
    leakage: dict[str, int],
    w_hold: dict[str, Any],
    sel_eval: dict[str, Any],
    f50_orc_anls: float,
    winner_name: str,
    winner_peak_ratio: float,
    suite_peak_ratio: float,
) -> list[dict[str, Any]]:
    ora_floor = round(G4_REF["oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"], 4)
    return [
        *_build_quality_gates(leakage, w_hold, sel_eval),
        gate(
            "holdout_citation_ref_validity",
            w_hold["citation_reference_validity"] >= THRESHOLDS["ref_valid_min"],
            w_hold["citation_reference_validity"],
            THRESHOLDS["ref_valid_min"],
        ),
        gate(
            "holdout_qa_e2e_p95_ms",
            w_hold["latency"]["p95_ms"] <= THRESHOLDS["qa_c1_p95_ms_max"],
            w_hold["latency"]["p95_ms"],
            THRESHOLDS["qa_c1_p95_ms_max"],
        ),
        gate(
            "winner_peak_vram_ratio",
            winner_peak_ratio <= THRESHOLDS["peak_vram_reserved_ratio_max"],
            winner_peak_ratio,
            THRESHOLDS["peak_vram_reserved_ratio_max"],
            note=f"Scoped to winner {winner_name}; suite_peak_ratio={suite_peak_ratio}.",
        ),
        gate("frozen50_oracle_no_regression", f50_orc_anls >= ora_floor, f50_orc_anls, ora_floor),
    ]


def _build_multihop_perf(
    ctx: dict[str, Any],
    w_hold: dict[str, Any],
    win_peak: int,
    suite_peak: int,
    win_ratio: float,
    suite_ratio: float,
    total_vram: int,
) -> dict[str, Any]:
    return {
        "elapsed_s": round(time.perf_counter() - ctx["t_suite"], 2),
        "winner_peak_vram_reserved_ratio": win_ratio,
        "winner_peak_vram_reserved_mb": round(win_peak / (1024**2), 1),
        "suite_peak_vram_reserved_ratio": suite_ratio,
        "suite_peak_vram_reserved_mb": round(suite_peak / (1024**2), 1),
        "total_vram_mb": round(total_vram / (1024**2), 1),
        "winner_holdout_latency": w_hold["latency"],
        "winner_holdout_throughput_qps": w_hold["throughput_qps"],
        "qa_cache_entries": len(ctx["qa_cache"]),
        "r3_cache_entries": len(ctx["r3_cache"]),
    }


def assemble_multihop_output(
    ctx: dict[str, Any], torch_mod: Any
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    """Assemble final multihop ablation report, performance metrics, and gates."""
    total_vram = torch_mod.cuda.get_device_properties(0).total_memory if torch_mod.cuda.is_available() else 1
    win, w_hold, data = ctx["winner_name"], ctx["hold_results"][ctx["winner_name"]], ctx["data"]
    win_peak = max(
        int(ctx["sel_results"][win]["meta"]["peak_vram_reserved_bytes"]),
        int(w_hold["meta"]["peak_vram_reserved_bytes"]),
    )
    suite_peak = max(ctx["sel_peak"], ctx["hold_peak"], int(ctx["hold_orc_meta"]["peak_vram_reserved_bytes"]))
    win_ratio, suite_ratio = round(win_peak / max(total_vram, 1), 4), round(suite_peak / max(total_vram, 1), 4)
    gates = _build_multihop_gates(
        data["leakage"], w_hold, ctx["sel_eval"], ctx["f50_orc_summ"]["ANLS"], win, win_ratio, suite_ratio
    )
    splits = {
        "selection": len(data["sel_items"]),
        "calibration": len(data["cal_items"]),
        "holdout": len(data["hold_items"]),
        "val_gallery": len(data["val_gallery_ids"]),
        "frozen50_gallery": len(ctx["f50_bundle"]["ocr"]),
    }
    results = {
        "winner_selected_on_val300_sel": win,
        "winner_config": _CONFIGS[win],
        "leakage_audit": data["leakage"],
        "splits": splits,
        "ocr_meta": {"val_300": ctx["val_bundle"]["ocr_meta"], "frozen_50": ctx["f50_bundle"]["ocr_meta"]},
        "r1_decomp_stats": ctx["val_bundle"]["decomp_stats"],
        "val300_selection": ctx["sel_results"],
        "val300_holdout": ctx["hold_results"],
        "paired_bootstrap_holdout": ctx["paired_hold"],
        "selective_answering": ctx["sel_eval"],
        "frozen50_regression": ctx["f50_res"],
        "val300_holdout_oracle_gap": round(w_hold["ANLS"] - ctx["hold_orc_summ"]["ANLS"], 4),
    }
    perf = _build_multihop_perf(ctx, w_hold, win_peak, suite_peak, win_ratio, suite_ratio, total_vram)
    return results, perf, gates, ctx["preds_out"], ctx["ds_hashes"]
