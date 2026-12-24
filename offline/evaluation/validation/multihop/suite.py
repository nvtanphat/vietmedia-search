"""Multi-hop Multimodal RAG ablation suite orchestrator (B0 -> B3 + selective + frozen_50)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from PIL import ImageFile

from src.vietmedia.qa import SelectiveAnswerPolicy
from src.vietmedia.serving.runtime import AIRuntime

from ..common import THRESHOLDS, compute_paired_bootstrap_ci
from .eval_ops import eval_plan, eval_selective_on_split, score_selective_policy
from .ocr_plans import locate_image_map
from .suite_ops import _CONFIGS, _audit_and_split_val300, _build_gallery_bundle, _evaluate_configs
from .suite_reports import assemble_multihop_output


def _download_val_images(rt: AIRuntime, val_gallery_ids: list[str]) -> dict[str, Path]:
    from huggingface_hub import snapshot_download

    vi_root = Path(
        snapshot_download(
            repo_id="duytranus/ViInfographicVQA",
            repo_type="dataset",
            revision=rt.lock_spec.dataset_revisions["viinfographicvqa"],
            allow_patterns=val_gallery_ids,
        )
    )
    val_img_map = {gid: vi_root / gid for gid in val_gallery_ids}
    if missing := [gid for gid in val_gallery_ids if not val_img_map[gid].is_file()]:
        raise FileNotFoundError(f"Missing {len(missing)} val_300 images under {vi_root}: {missing[:5]}")
    return val_img_map


def _run_selective_transfer_audit(
    rt: AIRuntime,
    data: dict[str, Any],
    val_bundle: dict[str, Any],
    val_img_map: dict[str, Path],
    winner_name: str,
    hold_rows_map: dict[str, list[dict[str, Any]]],
    ev_kw: dict[str, Any],
) -> dict[str, Any]:
    _, cal_rows_map, _ = _evaluate_configs(
        rt, data["cal_items"], val_bundle, val_img_map, [winner_name], split_tag="val300_cal", **ev_kw
    )
    sel_kw = {
        "vis_ranked_by_q": val_bundle["vis_ranked"],
        "vis_scores_by_q": val_bundle["vis_scores"],
        "bm25_idx": val_bundle["bm25"],
        "ocr_by_id": val_bundle["ocr"],
        "img_map": val_img_map,
    }
    cal_ps, cal_pl, cal_ns, cal_nl = eval_selective_on_split(rt, data["cal_items"], cal_rows_map[winner_name], **sel_kw)
    h_ps, _, h_ns, _ = eval_selective_on_split(rt, data["hold_items"], hold_rows_map[winner_name], **sel_kw)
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
    return sel_eval


def _run_frozen50_regression(
    rt: AIRuntime,
    ret_enc: Any,
    data: dict[str, Any],
    f50_p: Path,
    f50_ocr_p: Path,
    winner_name: str,
    preds_out: list[dict[str, Any]],
    torch_mod: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    f50_img_map = locate_image_map(f50_p.parent)
    f50_bundle = _build_gallery_bundle(
        rt, ret_enc, data["f50_items"], sorted(f50_img_map), f50_img_map, f50_ocr_p, tag="frozen_50"
    )
    f50_orc_sids = [list(it["image_paths"]) for it in data["f50_items"]]
    ev_kw = {
        "qa_cache": {},
        "r3_cache": {},
        "preds_out": preds_out,
        "split_tag": "frozen50_reg",
        "torch_mod": torch_mod,
    }
    _, f50_orc_summ, _ = eval_plan(
        rt,
        data["f50_items"],
        "oracle",
        sel_ids_by_q=f50_orc_sids,
        ranked_by_q=f50_orc_sids,
        extra_lat_ms_by_q=[0.0] * len(data["f50_items"]),
        img_map=f50_img_map,
        use_r3=False,
        **ev_kw,
    )
    f50_res, _, _ = _evaluate_configs(
        rt, data["f50_items"], f50_bundle, f50_img_map, list(dict.fromkeys(["B0_bm25_k3", winner_name])), **ev_kw
    )
    f50_res["oracle"] = f50_orc_summ
    return f50_res, f50_orc_summ, f50_bundle


def _eval_holdout_oracle_and_paired(
    rt: AIRuntime, data: dict[str, Any], val_bundle: dict[str, Any], val_img_map: dict[str, Path], ev_kw: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], dict[str, Any], dict[str, Any], int, dict[str, Any]]:
    hold_orc_sids = [list(it["image_paths"]) for it in data["hold_items"]]
    lat0 = [0.0] * len(data["hold_items"])
    _, hold_orc_summ, hold_orc_meta = eval_plan(
        rt,
        data["hold_items"],
        "oracle",
        sel_ids_by_q=hold_orc_sids,
        ranked_by_q=hold_orc_sids,
        extra_lat_ms_by_q=lat0,
        img_map=val_img_map,
        use_r3=False,
        split_tag="val300_hold",
        **ev_kw,
    )
    hold_results, hold_rows_map, hold_peak = _evaluate_configs(
        rt, data["hold_items"], val_bundle, val_img_map, list(_CONFIGS), split_tag="val300_hold", **ev_kw
    )
    hold_results["oracle"] = {**hold_orc_summ, "meta": hold_orc_meta}
    paired_hold = {
        f"{k}_minus_B0": compute_paired_bootstrap_ci(
            [r["anls"] for r in hold_rows_map[k]], [r["anls"] for r in hold_rows_map["B0_bm25_k3"]]
        )
        for k in _CONFIGS
        if k != "B0_bm25_k3"
    }
    return hold_results, hold_rows_map, hold_orc_summ, hold_orc_meta, hold_peak, paired_hold


def _select_winner_and_eval_holdout(
    rt: AIRuntime, data: dict[str, Any], val_bundle: dict[str, Any], val_img_map: dict[str, Path], ev_kw: dict[str, Any]
) -> dict[str, Any]:
    sel_results, _, sel_peak = _evaluate_configs(
        rt, data["sel_items"], val_bundle, val_img_map, list(_CONFIGS), split_tag="val300_sel", **ev_kw
    )
    eligible = [k for k in _CONFIGS if sel_results[k]["latency"]["p95_ms"] <= THRESHOLDS["qa_c1_p95_ms_max"]] or list(
        _CONFIGS
    )
    winner_name = max(
        eligible,
        key=lambda k: (sel_results[k]["ANLS"], sel_results[k]["multi_anls"], -sel_results[k]["latency"]["p95_ms"]),
    )
    hold_results, hold_rows_map, hold_orc_summ, hold_orc_meta, hold_peak, paired_hold = _eval_holdout_oracle_and_paired(
        rt, data, val_bundle, val_img_map, ev_kw
    )
    return {
        "winner_name": winner_name,
        "sel_results": sel_results,
        "sel_peak": sel_peak,
        "hold_results": hold_results,
        "hold_rows_map": hold_rows_map,
        "hold_orc_summ": hold_orc_summ,
        "hold_orc_meta": hold_orc_meta,
        "hold_peak": hold_peak,
        "paired_hold": paired_hold,
    }


def _load_multihop_runtime_and_bundle(
    rt: AIRuntime, data: dict[str, Any], out_dir: Path
) -> tuple[Any, dict[str, Path], dict[str, Any]]:
    ret_enc = rt.retrieval_encoder()
    rt.qa_adapter()
    if not (ret_enc.adapter_active and rt._qa is not None and rt._qa.adapter_active):
        raise RuntimeError("Locked adapters must be active before multihop ablation")
    val_img_map = _download_val_images(rt, data["val_gallery_ids"])
    ocr_p = out_dir / "ocr_cache_val300_easyocr.json"
    val_bundle = _build_gallery_bundle(
        rt, ret_enc, data["val_items"], data["val_gallery_ids"], val_img_map, ocr_p, tag="val_300"
    )
    return ret_enc, val_img_map, val_bundle


def run_multihop_ablation_suite(
    rt: AIRuntime, torch_mod: Any, out_dir: Path
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    """Execute full B0->B3 + LOO + selective + frozen_50 regression on 1x Tesla T4."""
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    t_suite = time.perf_counter()
    data, ds_hashes, f50_p, f50_ocr_p = _audit_and_split_val300()
    ret_enc, val_img_map, val_bundle = _load_multihop_runtime_and_bundle(rt, data, out_dir)
    qa_cache: dict[tuple[Any, ...], tuple[dict[str, Any], dict[str, Any]]] = {}
    r3_cache: dict[tuple[Any, ...], tuple[dict[str, Any], dict[str, Any]]] = {}
    preds_out: list[dict[str, Any]] = []
    ev_kw = {"qa_cache": qa_cache, "r3_cache": r3_cache, "preds_out": preds_out, "torch_mod": torch_mod}
    hold_ctx = _select_winner_and_eval_holdout(rt, data, val_bundle, val_img_map, ev_kw)
    sel_eval = _run_selective_transfer_audit(
        rt, data, val_bundle, val_img_map, hold_ctx["winner_name"], hold_ctx["hold_rows_map"], ev_kw
    )
    f50_res, f50_orc_summ, f50_bundle = _run_frozen50_regression(
        rt, ret_enc, data, f50_p, f50_ocr_p, hold_ctx["winner_name"], preds_out, torch_mod
    )
    ctx = {
        **hold_ctx,
        "data": data,
        "ds_hashes": ds_hashes,
        "val_bundle": val_bundle,
        "f50_bundle": f50_bundle,
        "sel_eval": sel_eval,
        "f50_res": f50_res,
        "f50_orc_summ": f50_orc_summ,
        "preds_out": preds_out,
        "qa_cache": qa_cache,
        "r3_cache": r3_cache,
        "t_suite": t_suite,
    }
    return assemble_multihop_output(ctx, torch_mod)
