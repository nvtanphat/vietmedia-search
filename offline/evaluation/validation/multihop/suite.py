"""Multi-hop Multimodal RAG ablation suite orchestrator (B0 -> B3 + selective + frozen_50)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from PIL import ImageFile

from src.vietmedia.qa import SelectiveAnswerPolicy
from src.vietmedia.serving.runtime import AIRuntime

from ..common import G4_REF, THRESHOLDS, compute_paired_bootstrap_ci, gate
from .eval_ops import eval_plan, eval_selective_on_split, score_selective_policy
from .ocr_plans import locate_image_map
from .suite_ops import _CONFIGS, _MULTI_ANLS_MIN, _audit_and_split_val300, _build_gallery_bundle, _evaluate_configs


def _build_multihop_gates(
    leakage: dict[str, int],
    w_hold: dict[str, Any],
    sel_eval: dict[str, Any],
    f50_orc_anls: float,
    winner_name: str,
    winner_peak_ratio: float,
    suite_peak_ratio: float,
) -> list[dict[str, Any]]:
    locked_sel = sel_eval.get("frozen_a2_to_holdout")
    refit_sel = sel_eval["refit_a2_cal_to_holdout"]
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
            "holdout_locked_a2_coverage",
            (locked_sel["answerable_coverage"] >= THRESHOLDS["answerable_coverage_min"]) if locked_sel else None,
            locked_sel["answerable_coverage"] if locked_sel else None,
            THRESHOLDS["answerable_coverage_min"],
            note="Locked production selective policy (frozen_a2) transferred without tuning.",
        ),
        gate(
            "holdout_locked_a2_refusal",
            (locked_sel["verified_neg_refusal"] >= THRESHOLDS["refusal_acc_min"]) if locked_sel else None,
            locked_sel["verified_neg_refusal"] if locked_sel else None,
            THRESHOLDS["refusal_acc_min"],
            note="Locked production selective policy (frozen_a2) on verified negatives.",
        ),
        gate(
            "holdout_refit_a2_coverage",
            refit_sel["answerable_coverage"] >= THRESHOLDS["answerable_coverage_min"],
            refit_sel["answerable_coverage"],
            THRESHOLDS["answerable_coverage_min"],
            note="Diagnostic candidate refit calibrated on val_300 calibration (n=60).",
        ),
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
        gate(
            "frozen50_oracle_no_regression",
            f50_orc_anls >= G4_REF["oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"],
            f50_orc_anls,
            round(G4_REF["oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"], 4),
        ),
    ]


def run_multihop_ablation_suite(
    rt: AIRuntime,
    torch_mod: Any,
    out_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    """Execute full B0->B3 + LOO + selective + frozen_50 regression on 1x Tesla T4."""
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    t_suite = time.perf_counter()

    data, ds_hashes, f50_p, f50_ocr_p = _audit_and_split_val300()
    ret_enc = rt.retrieval_encoder()
    rt.qa_adapter()
    if not (ret_enc.adapter_active and rt._qa is not None and rt._qa.adapter_active):
        raise RuntimeError("Locked adapters must be active before multihop ablation")

    from huggingface_hub import snapshot_download

    val_gallery_ids: list[str] = data["val_gallery_ids"]
    vi_root = Path(
        snapshot_download(
            repo_id="duytranus/ViInfographicVQA",
            repo_type="dataset",
            revision=rt.lock_spec.dataset_revisions["viinfographicvqa"],
            allow_patterns=val_gallery_ids,
        )
    )
    val_img_map = {gid: vi_root / gid for gid in val_gallery_ids}
    missing = [gid for gid in val_gallery_ids if not val_img_map[gid].is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} val_300 images under {vi_root}: {missing[:5]}")

    val_bundle = _build_gallery_bundle(
        rt,
        ret_enc,
        data["val_items"],
        val_gallery_ids,
        val_img_map,
        out_dir / "ocr_cache_val300_easyocr.json",
        tag="val_300",
    )
    qa_cache: dict[tuple[Any, ...], tuple[dict[str, Any], dict[str, Any]]] = {}
    r3_cache: dict[tuple[Any, ...], tuple[dict[str, Any], dict[str, Any]]] = {}
    preds_out: list[dict[str, Any]] = []

    sel_results, _, sel_peak = _evaluate_configs(
        rt,
        data["sel_items"],
        val_bundle,
        val_img_map,
        list(_CONFIGS),
        split_tag="val300_sel",
        qa_cache=qa_cache,
        r3_cache=r3_cache,
        preds_out=preds_out,
        torch_mod=torch_mod,
    )
    eligible = [k for k in _CONFIGS if sel_results[k]["latency"]["p95_ms"] <= THRESHOLDS["qa_c1_p95_ms_max"]] or list(
        _CONFIGS
    )
    winner_name = max(
        eligible,
        key=lambda k: (sel_results[k]["ANLS"], sel_results[k]["multi_anls"], -sel_results[k]["latency"]["p95_ms"]),
    )
    winner_cfg = _CONFIGS[winner_name]

    hold_orc_sids = [list(it["image_paths"]) for it in data["hold_items"]]
    _, hold_orc_summ, hold_orc_meta = eval_plan(
        rt,
        data["hold_items"],
        "oracle",
        sel_ids_by_q=hold_orc_sids,
        ranked_by_q=hold_orc_sids,
        extra_lat_ms_by_q=[0.0] * len(data["hold_items"]),
        img_map=val_img_map,
        use_r3=False,
        qa_cache=qa_cache,
        r3_cache=r3_cache,
        preds_out=preds_out,
        split_tag="val300_hold",
        torch_mod=torch_mod,
    )
    hold_results, hold_rows_map, hold_peak = _evaluate_configs(
        rt,
        data["hold_items"],
        val_bundle,
        val_img_map,
        list(_CONFIGS),
        split_tag="val300_hold",
        qa_cache=qa_cache,
        r3_cache=r3_cache,
        preds_out=preds_out,
        torch_mod=torch_mod,
    )
    hold_results["oracle"] = {**hold_orc_summ, "meta": hold_orc_meta}
    suite_peak_bytes = max(sel_peak, hold_peak, int(hold_orc_meta["peak_vram_reserved_bytes"]))

    paired_hold = {
        f"{k}_minus_B0": compute_paired_bootstrap_ci(
            [r["anls"] for r in hold_rows_map[k]], [r["anls"] for r in hold_rows_map["B0_bm25_k3"]]
        )
        for k in _CONFIGS
        if k != "B0_bm25_k3"
    }

    cal_res, cal_rows_map, _ = _evaluate_configs(
        rt,
        data["cal_items"],
        val_bundle,
        val_img_map,
        [winner_name],
        split_tag="val300_cal",
        qa_cache=qa_cache,
        r3_cache=r3_cache,
        preds_out=preds_out,
        torch_mod=torch_mod,
    )
    del cal_res
    cal_ps, cal_pl, cal_ns, cal_nl = eval_selective_on_split(
        rt,
        data["cal_items"],
        cal_rows_map[winner_name],
        vis_ranked_by_q=val_bundle["vis_ranked"],
        vis_scores_by_q=val_bundle["vis_scores"],
        bm25_idx=val_bundle["bm25"],
        ocr_by_id=val_bundle["ocr"],
        img_map=val_img_map,
    )
    h_ps, _, h_ns, _ = eval_selective_on_split(
        rt,
        data["hold_items"],
        hold_rows_map[winner_name],
        vis_ranked_by_q=val_bundle["vis_ranked"],
        vis_scores_by_q=val_bundle["vis_scores"],
        bm25_idx=val_bundle["bm25"],
        ocr_by_id=val_bundle["ocr"],
        img_map=val_img_map,
    )
    refit_pol = SelectiveAnswerPolicy.fit_logistic_calibrated(
        cal_ps + cal_ns, cal_pl + cal_nl, min_coverage=0.85, target_refusal_rate=0.90
    )
    hold_anls_vec = [r["anls"] for r in hold_rows_map[winner_name]]
    sel_eval: dict[str, Any] = {
        "refit_a2_cal_to_holdout": score_selective_policy(refit_pol, h_ps, hold_anls_vec, h_ns),
        "refit_policy_params": {
            "weights": {k: round(v, 6) for k, v in refit_pol.weights.items()},
            "bias": round(refit_pol.bias, 6),
            "threshold": refit_pol.threshold,
        },
    }
    if rt.selective_policy is not None:
        sel_eval["frozen_a2_to_holdout"] = score_selective_policy(rt.selective_policy, h_ps, hold_anls_vec, h_ns)

    f50_img_map = locate_image_map(f50_p.parent)
    f50_gallery_ids = sorted(f50_img_map)
    f50_bundle = _build_gallery_bundle(
        rt, ret_enc, data["f50_items"], f50_gallery_ids, f50_img_map, f50_ocr_p, tag="frozen_50"
    )
    f50_orc_sids = [list(it["image_paths"]) for it in data["f50_items"]]
    _, f50_orc_summ, _ = eval_plan(
        rt,
        data["f50_items"],
        "oracle",
        sel_ids_by_q=f50_orc_sids,
        ranked_by_q=f50_orc_sids,
        extra_lat_ms_by_q=[0.0] * len(data["f50_items"]),
        img_map=f50_img_map,
        use_r3=False,
        qa_cache={},
        r3_cache={},
        preds_out=preds_out,
        split_tag="frozen50_reg",
        torch_mod=torch_mod,
    )
    f50_res, _, _ = _evaluate_configs(
        rt,
        data["f50_items"],
        f50_bundle,
        f50_img_map,
        list(dict.fromkeys(["B0_bm25_k3", winner_name])),
        split_tag="frozen50_reg",
        qa_cache={},
        r3_cache={},
        preds_out=preds_out,
        torch_mod=torch_mod,
    )
    f50_res["oracle"] = f50_orc_summ

    total_vram_bytes = torch_mod.cuda.get_device_properties(0).total_memory if torch_mod.cuda.is_available() else 1
    w_hold = hold_results[winner_name]
    winner_peak_bytes = max(
        int(sel_results[winner_name]["meta"]["peak_vram_reserved_bytes"]),
        int(w_hold["meta"]["peak_vram_reserved_bytes"]),
    )
    winner_peak_ratio = round(winner_peak_bytes / max(total_vram_bytes, 1), 4)
    suite_peak_ratio = round(suite_peak_bytes / max(total_vram_bytes, 1), 4)

    gates = _build_multihop_gates(
        data["leakage"], w_hold, sel_eval, f50_orc_summ["ANLS"], winner_name, winner_peak_ratio, suite_peak_ratio
    )
    results = {
        "winner_selected_on_val300_sel": winner_name,
        "winner_config": winner_cfg,
        "leakage_audit": data["leakage"],
        "splits": {
            "selection": len(data["sel_items"]),
            "calibration": len(data["cal_items"]),
            "holdout": len(data["hold_items"]),
            "val_gallery": len(val_gallery_ids),
            "frozen50_gallery": len(f50_gallery_ids),
        },
        "ocr_meta": {"val_300": val_bundle["ocr_meta"], "frozen_50": f50_bundle["ocr_meta"]},
        "r1_decomp_stats": val_bundle["decomp_stats"],
        "val300_selection": sel_results,
        "val300_holdout": hold_results,
        "paired_bootstrap_holdout": paired_hold,
        "selective_answering": sel_eval,
        "frozen50_regression": f50_res,
        "val300_holdout_oracle_gap": round(w_hold["ANLS"] - hold_orc_summ["ANLS"], 4),
    }
    perf = {
        "elapsed_s": round(time.perf_counter() - t_suite, 2),
        "winner_peak_vram_reserved_ratio": winner_peak_ratio,
        "winner_peak_vram_reserved_mb": round(winner_peak_bytes / (1024**2), 1),
        "suite_peak_vram_reserved_ratio": suite_peak_ratio,
        "suite_peak_vram_reserved_mb": round(suite_peak_bytes / (1024**2), 1),
        "total_vram_mb": round(total_vram_bytes / (1024**2), 1),
        "winner_holdout_latency": w_hold["latency"],
        "winner_holdout_throughput_qps": w_hold["throughput_qps"],
        "qa_cache_entries": len(qa_cache),
        "r3_cache_entries": len(r3_cache),
    }
    return results, perf, gates, preds_out, ds_hashes
