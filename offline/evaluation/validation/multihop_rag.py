"""Multi-hop Multimodal RAG ablation suite orchestrator (B0 -> B3 + LOO + frozen_50).

Protocol on 1x Tesla T4:
- Connected-component disjoint `val_300` splits (`selection=120 / calibration=60 / holdout=120`).
- Zero overlap audit vs `eligible_full` (16,119), `dev_60`, and `frozen_50`.
- Per-config CUDA peak VRAM reset so rejected variants do not skew winner VRAM gates.
- Separate gates for the locked production selective policy (`frozen_a2`) vs candidate refit.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import ImageFile

from offline.evaluation import normalize_qa_items
from src.vietmedia.qa import SelectiveAnswerPolicy, build_ocr_bm25_index
from src.vietmedia.retrieval import validate_and_normalize_embeddings
from src.vietmedia.serving.runtime import AIRuntime

from .common import (
    G4_REF,
    THRESHOLDS,
    build_connected_component_splits,
    compute_paired_bootstrap_ci,
    find_input_file,
    gate,
    sha256_file,
)
from .multihop_eval import (
    build_retrieval_plans,
    decompose_query,
    eval_plan,
    eval_selective_on_split,
    extract_or_load_ocr,
    load_jsonl,
    locate_image_map,
    score_selective_policy,
)

_MULTI_ANLS_MIN = THRESHOLDS["multi_anls_min"]
_CONFIGS: dict[str, dict[str, bool]] = {
    "B0_bm25_k3": {"r1": False, "r2": False, "r3": False},
    "B1_bm25_r1_k3": {"r1": True, "r2": False, "r3": False},
    "B2_no_r1_r2": {"r1": False, "r2": True, "r3": False},
    "B2_r1_r2": {"r1": True, "r2": True, "r3": False},
    "B3_r1_r2_r3": {"r1": True, "r2": True, "r3": True},
}


def _audit_and_split_val300() -> tuple[dict[str, Any], dict[str, str], Path, Path]:
    val_p = find_input_file("val_300.jsonl", "vms-info-splits-private")
    dev_p = find_input_file("dev_60.jsonl", "vms-info-splits-private")
    elig_p = find_input_file("eligible_full.jsonl", "vms-info-splits-private")
    f50_p = find_input_file("frozen_qa.json", "vms-viinfographic-test")
    f50_ocr_p = find_input_file("ocr_cache_v3_frozen_50_easyocr.json", "vms-info-splits-private")

    val_items = normalize_qa_items(load_jsonl(val_p))
    dev_items = normalize_qa_items(load_jsonl(dev_p))
    elig_items = load_jsonl(elig_p)
    f50_items = normalize_qa_items(json.loads(f50_p.read_text(encoding="utf-8")))

    val_imgs = {p for it in val_items for p in it["image_paths"]}
    leakage = {
        "val_vs_elig_img_overlap": len(val_imgs & {p for it in elig_items for p in it.get("image_paths", [])}),
        "val_vs_dev_img_overlap": len(val_imgs & {p for it in dev_items for p in it["image_paths"]}),
        "val_vs_frozen50_img_overlap": len(val_imgs & {p for it in f50_items for p in it["image_paths"]}),
    }
    if leakage["val_vs_elig_img_overlap"] > 0 or leakage["val_vs_dev_img_overlap"] > 0:
        raise RuntimeError(f"Leakage detected in val_300: {leakage}")

    sel_idx, cal_idx, hold_idx = build_connected_component_splits(val_items, fractions=(0.4, 0.2, 0.4), seed=42)
    sel_items = [val_items[i] for i in sel_idx]
    cal_items = [val_items[i] for i in cal_idx]
    hold_items = [val_items[i] for i in hold_idx]
    si, ci, hi = ({p for x in grp for p in x["image_paths"]} for grp in (sel_items, cal_items, hold_items))
    if (si & ci) or (si & hi) or (ci & hi):
        raise RuntimeError("Connected-component split produced overlapping images")

    ds_hashes = {
        "val_300_jsonl": sha256_file(val_p),
        "dev_60_jsonl": sha256_file(dev_p),
        "eligible_full_jsonl": sha256_file(elig_p),
        "frozen_qa_json": sha256_file(f50_p),
        "frozen_ocr_cache": sha256_file(f50_ocr_p),
    }
    data = {
        "val_items": val_items,
        "sel_items": sel_items,
        "cal_items": cal_items,
        "hold_items": hold_items,
        "f50_items": f50_items,
        "val_gallery_ids": sorted(val_imgs),
        "leakage": leakage,
    }
    return data, ds_hashes, f50_p, f50_ocr_p


def _build_gallery_bundle(
    rt: AIRuntime,
    ret_enc: Any,
    items: list[dict[str, Any]],
    gallery_ids: list[str],
    img_map: dict[str, Path],
    ocr_cache_path: Path,
    *,
    tag: str,
) -> dict[str, Any]:
    ocr_map, ocr_meta = extract_or_load_ocr(gallery_ids, img_map, ocr_cache_path, tag=tag)
    bm25 = build_ocr_bm25_index(ocr_map)
    gal_mat = validate_and_normalize_embeddings(
        ret_enc.encode_images([img_map[g] for g in gallery_ids]),
        expected_dim=rt.embedding_dim,
    )
    emb_by_id = {g: gal_mat[i] for i, g in enumerate(gallery_ids)}
    subqs: dict[str, tuple[list[str], float, dict[str, Any]]] = {}
    decomp_stats: Counter[str] = Counter()
    for it in items:
        q = it["question"]
        if q in subqs:
            continue
        sqs, lms, dm = decompose_query(rt, q)
        subqs[q] = (sqs, lms, dm)
        decomp_stats["total"] += 1
        for flag in ("triggered", "parse_ok", "used_fallback"):
            if dm.get(flag):
                decomp_stats[flag] += 1
        decomp_stats["dropped_drift"] += int(dm.get("dropped_drift", 0))
        decomp_stats["dropped_invented_number"] += int(dm.get("dropped_invented_number", 0))

    all_qs = sorted({sq for sqs, _, _ in subqs.values() for sq in sqs})
    sim = validate_and_normalize_embeddings(ret_enc.encode_texts(all_qs), expected_dim=rt.embedding_dim) @ gal_mat.T
    vis_ranked = {q: [gallery_ids[int(j)] for j in np.argsort(-sim[i])[:25]] for i, q in enumerate(all_qs)}
    vis_scores = {q: [round(float(sim[i, int(j)]), 6) for j in np.argsort(-sim[i])[:25]] for i, q in enumerate(all_qs)}
    return {
        "ocr": ocr_map,
        "ocr_meta": ocr_meta,
        "bm25": bm25,
        "emb_by_id": emb_by_id,
        "subqs": subqs,
        "decomp_stats": dict(decomp_stats),
        "vis_ranked": vis_ranked,
        "vis_scores": vis_scores,
    }


def _evaluate_configs(
    rt: AIRuntime,
    items: list[dict[str, Any]],
    bundle: dict[str, Any],
    img_map: dict[str, Path],
    config_names: list[str],
    *,
    split_tag: str,
    qa_cache: dict[tuple[Any, ...], tuple[dict[str, Any], dict[str, Any]]],
    r3_cache: dict[tuple[Any, ...], tuple[dict[str, Any], dict[str, Any]]],
    preds_out: list[dict[str, Any]],
    torch_mod: Any,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], int]:
    results: dict[str, Any] = {}
    rows_map: dict[str, list[dict[str, Any]]] = {}
    peak_bytes = 0
    for name in config_names:
        cfg = _CONFIGS[name]
        sids, rks, lats = build_retrieval_plans(
            items,
            vis_ranked_by_q=bundle["vis_ranked"],
            bm25_idx=bundle["bm25"],
            emb_by_id=bundle["emb_by_id"],
            ocr_by_id=bundle["ocr"],
            subqs_by_q=bundle["subqs"],
            use_r1=cfg["r1"],
            use_r2=cfg["r2"],
        )
        rows, summ, meta = eval_plan(
            rt,
            items,
            name,
            sel_ids_by_q=sids,
            ranked_by_q=rks,
            extra_lat_ms_by_q=lats,
            img_map=img_map,
            use_r3=cfg["r3"],
            qa_cache=qa_cache,
            r3_cache=r3_cache,
            preds_out=preds_out,
            split_tag=split_tag,
            torch_mod=torch_mod,
        )
        peak_bytes = max(peak_bytes, int(meta["peak_vram_reserved_bytes"]))
        results[name] = {**summ, "meta": meta}
        rows_map[name] = rows
    return results, rows_map, peak_bytes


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
