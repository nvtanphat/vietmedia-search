"""QA/selective audit stage and gate construction for E0 vs E2 parity suite."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from offline.evaluation import compute_similarity_matrix
from src.vietmedia.config import ReleaseLock, canonical_json_sha256
from src.vietmedia.qa import SelectiveAnswerPolicy, build_ocr_bm25_index, compute_ece_and_brier, compute_risk_coverage
from src.vietmedia.serving.runtime import AIRuntime

from ..common import G4_REF, THRESHOLDS, build_connected_component_splits, gate
from .audit_ops import FULL_SELECTIVE_KEYS, build_verified_neg_pairs, eval_split_rag_cached, load_or_extract_ocr
from .selective_audit import audit_selective_e0_vs_e2


def run_e2_qa_and_selective_audit(
    rt_e2: AIRuntime,
    *,
    dev60_items: list[dict[str, Any]],
    f50_items: list[dict[str, Any]],
    d60_ids: list[str],
    f50_ids: list[str],
    vi_root: Path,
    f50_root: Path,
    e0: dict[str, Any],
    d60_txt_e2: Any,
    d60_pq_e2: list[dict[str, Any]],
    f50_txt_e2: Any,
    f50_pq_e2: list[dict[str, Any]],
    seed: int,
) -> dict[str, Any]:
    """Load Qwen3-VL once in AIRuntime(E2) and run dev_60/frozen_50 RAG & selective audits."""
    t_q0 = time.perf_counter()
    rt_e2.qa_adapter()
    qa_cold_s = round(time.perf_counter() - t_q0, 2)
    e2_meta = rt_e2.metadata()
    ocr_cfg = rt_e2.runtime_policy.ocr if rt_e2.runtime_policy else {}
    backend = str(ocr_cfg.get("backend", "easyocr"))
    min_conf = float(ocr_cfg.get("min_confidence", 0.25))
    max_chars = int(ocr_cfg.get("max_chars", 2400))
    ocr_d60 = load_or_extract_ocr(d60_ids, vi_root, backend, min_conf, max_chars)
    ocr_f50 = load_or_extract_ocr(f50_ids, f50_root, backend, min_conf, max_chars)
    bm25_d60, bm25_f50 = build_ocr_bm25_index(ocr_d60), build_ocr_bm25_index(ocr_f50)

    d60_rag, d60_preds, d60_by = eval_split_rag_cached(
        rt_e2, "dev_60", dev60_items, vi_root, ocr_d60, bm25_d60, e0["d60_pq"], d60_pq_e2
    )
    f50_rag, f50_preds, f50_by = eval_split_rag_cached(
        rt_e2, "frozen_50", f50_items, f50_root, ocr_f50, bm25_f50, e0["f50_pq"], f50_pq_e2
    )
    d60_negs = build_verified_neg_pairs(dev60_items, d60_ids, ocr_d60, bm25_d60, limit=16)
    f50_negs = build_verified_neg_pairs(f50_items, f50_ids, ocr_f50, bm25_f50, limit=10)
    d60_sel_raw, d60_sel = audit_selective_e0_vs_e2(
        rt_e2,
        dev60_items,
        vi_root,
        ocr_d60,
        bm25_d60,
        compute_similarity_matrix(e0["d60_txt"], e0["d60_img"]),
        compute_similarity_matrix(d60_txt_e2, e0["d60_img"]),
        d60_by["R1_ocr_bm25_k3"],
        d60_negs,
    )
    _, f50_sel = audit_selective_e0_vs_e2(
        rt_e2,
        f50_items,
        f50_root,
        ocr_f50,
        bm25_f50,
        compute_similarity_matrix(e0["f50_txt"], e0["f50_img"]),
        compute_similarity_matrix(f50_txt_e2, e0["f50_img"]),
        f50_by["R1_ocr_bm25_k3"],
        f50_negs,
    )

    fit_idx, cal_idx, eval_idx = build_connected_component_splits(dev60_items, fractions=(0.4, 0.3, 0.3), seed=seed)
    ho_idx = cal_idx + eval_idx
    n_neg_half = max(1, len(d60_sel_raw["neg"]["E2"]) // 2)
    refit_e2 = SelectiveAnswerPolicy.fit_logistic_calibrated(
        [d60_sel_raw["pos"]["E2"][i] for i in fit_idx] + d60_sel_raw["neg"]["E2"][:n_neg_half],
        [d60_sel_raw["labels"][i] for i in fit_idx] + [0] * n_neg_half,
        feature_keys=FULL_SELECTIVE_KEYS,
    )
    ho_sigs = [d60_sel_raw["pos"]["E2"][i] for i in ho_idx] + d60_sel_raw["neg"]["E2"][n_neg_half:]
    ho_p, ho_n = [refit_e2.score(s) for s in ho_sigs], len(ho_idx)
    d60_sel["refit_a2_e2_dev60_holdout"] = {
        "threshold": refit_e2.threshold,
        "answerable_coverage": round(sum(1 for p in ho_p[:ho_n] if p >= refit_e2.threshold) / max(ho_n, 1), 4),
        "verified_neg_refusal": round(
            sum(1 for p in ho_p[ho_n:] if p < refit_e2.threshold) / max(len(ho_p) - ho_n, 1), 4
        ),
        "aurc": compute_risk_coverage(ho_p, [d60_sel_raw["losses"][i] for i in ho_idx] + [1.0] * (len(ho_sigs) - ho_n))[
            "aurc"
        ],
        **compute_ece_and_brier(ho_p, [d60_sel_raw["labels"][i] for i in ho_idx] + [0] * (len(ho_sigs) - ho_n)),
        "policy_sha256": canonical_json_sha256(
            {"weights": refit_e2.weights, "bias": refit_e2.bias, "threshold": refit_e2.threshold}
        ),
    }
    return {
        "qa_cold_s": qa_cold_s,
        "e2_meta": e2_meta,
        "ocr_f50": ocr_f50,
        "d60_rag": d60_rag,
        "d60_preds": d60_preds,
        "d60_by": d60_by,
        "f50_rag": f50_rag,
        "f50_preds": f50_preds,
        "f50_by": f50_by,
        "d60_sel": d60_sel,
        "f50_sel": f50_sel,
    }


def build_parity_gates(
    fail_closed: dict[str, bool],
    cg: dict[str, bool],
    ic: dict[str, bool],
    activation: dict[str, Any],
    e0_sha: str,
    e2_sha: str,
    e2_meta: dict[str, Any],
    lock: ReleaseLock,
    rt_vs_direct_min_cos: float,
    cache_isolated: bool,
    api_contract: dict[str, Any],
    e2_gen: str,
    ov_t2i_e2: dict[str, Any],
    ov_i2t_e2: dict[str, Any],
    ms_t2v_e2: dict[str, Any],
    f50_rag: dict[str, Any],
    f50_m_e2: dict[str, Any],
    peak_res_ratio: float,
    cleanup: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build strict immutable parity and regression gates for E0 vs E2."""
    ad_ok = (
        all(fail_closed.values())
        and all(cg.values())
        and all(ic.values())
        and activation["e0_loaded_sha"] == e0_sha
        and activation["e0_adapter_active"]
        and activation["e2_loaded_sha"] == e2_sha
        and activation["e2_adapter_active"]
        and activation["e0_vs_e2_text_mean_cos"] < 0.99999
        and activation["base_vs_e2_text_mean_cos"] < 0.9999
        and activation["e0_vs_e2_image_min_cos"] >= 0.99999
        and e2_meta["loaded_qa_adapter_sha256"] == lock.qa.adapter.sha256
        and e2_meta["qa_adapter_active"]
    )
    par_ok = (
        rt_vs_direct_min_cos >= 0.9999
        and cache_isolated
        and api_contract["ready_ok"]
        and api_contract["ready_active_generation"] == e2_gen
        and api_contract["ready_loaded_retrieval_sha"] == e2_sha
        and api_contract["ready_retrieval_active"]
        and api_contract["qa_mean_logprob_present"]
    )
    return [
        gate(
            "adapter_integrity_and_e2_activation",
            ad_ok,
            activation,
            "E0/E2 active, E2!=E0 text, frozen vision, fail-closed",
        ),
        gate(
            "embedding_parity_and_gen_isolation",
            par_ok,
            {"min_cos": rt_vs_direct_min_cos, "cache_isolated": cache_isolated, "api": api_contract},
            True,
        ),
        gate(
            "openviic_t2i_r1_no_regression",
            ov_t2i_e2["Recall@1"] >= G4_REF["openviic_t2i_r1"] - THRESHOLDS["max_r1_drop_pp"],
            ov_t2i_e2["Recall@1"],
            round(G4_REF["openviic_t2i_r1"] - THRESHOLDS["max_r1_drop_pp"], 6),
        ),
        gate(
            "openviic_i2t_hit1_no_regression",
            ov_i2t_e2["Hit@1"] >= G4_REF["openviic_i2t_hit1"] - THRESHOLDS["max_r1_drop_pp"],
            ov_i2t_e2["Hit@1"],
            round(G4_REF["openviic_i2t_hit1"] - THRESHOLDS["max_r1_drop_pp"], 6),
        ),
        gate(
            "msvd_t2v_r1_no_regression",
            ms_t2v_e2["Recall@1"] >= G4_REF["msvd_t2v_r1"] - THRESHOLDS["max_r1_drop_pp"],
            ms_t2v_e2["Recall@1"],
            round(G4_REF["msvd_t2v_r1"] - THRESHOLDS["max_r1_drop_pp"], 6),
        ),
        gate(
            "oracle_qa_no_regression",
            f50_rag["oracle"]["ANLS"] >= G4_REF["oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"],
            f50_rag["oracle"]["ANLS"],
            round(G4_REF["oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"], 6),
        ),
        gate(
            "viinfo_frozen50_e2_evidence_recall5",
            f50_m_e2["Recall@5"] >= THRESHOLDS["evidence_recall5_min"],
            f50_m_e2["Recall@5"],
            THRESHOLDS["evidence_recall5_min"],
            note="Strict immutable gate; E2 remains unpromoted candidate if FAIL.",
        ),
        gate(
            "viinfo_frozen50_e2_rrf_rag_anls",
            f50_rag["R2_rrf_E2_k3"]["ANLS"] >= THRESHOLDS["rag_anls_min"],
            f50_rag["R2_rrf_E2_k3"]["ANLS"],
            THRESHOLDS["rag_anls_min"],
            note="Strict immutable gate; E2 remains unpromoted candidate if FAIL.",
        ),
        gate(
            "single_gpu_peak_vram_reserved_ratio",
            peak_res_ratio <= THRESHOLDS["peak_vram_reserved_ratio_max"],
            peak_res_ratio,
            THRESHOLDS["peak_vram_reserved_ratio_max"],
        ),
        gate(
            "shutdown_freed_ratio",
            cleanup["shutdown_freed_ratio"] >= THRESHOLDS["shutdown_freed_ratio_min"],
            cleanup["shutdown_freed_ratio"],
            THRESHOLDS["shutdown_freed_ratio_min"],
        ),
    ]
