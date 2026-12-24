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


def _score_holdout_selective(
    pol: SelectiveAnswerPolicy, ho_sigs: list[dict[str, Any]], ho_losses: list[float], ho_labels: list[int], n_pos: int
) -> dict[str, Any]:
    probs = [pol.score(s) for s in ho_sigs]
    pos_hit = sum(1 for p in probs[:n_pos] if p >= pol.threshold)
    neg_ref = sum(1 for p in probs[n_pos:] if p < pol.threshold)
    return {
        "threshold": pol.threshold,
        "answerable_coverage": round(pos_hit / max(n_pos, 1), 4),
        "verified_neg_refusal": round(neg_ref / max(len(probs) - n_pos, 1), 4),
        "aurc": compute_risk_coverage(probs, ho_losses)["aurc"],
        **compute_ece_and_brier(probs, ho_labels),
        "policy_sha256": canonical_json_sha256({"weights": pol.weights, "bias": pol.bias, "threshold": pol.threshold}),
    }


def _fit_and_score_selective_holdout(
    dev60_items: list[dict[str, Any]], d60_sel_raw: dict[str, Any], seed: int
) -> dict[str, Any]:
    fit_idx, cal_idx, eval_idx = build_connected_component_splits(dev60_items, fractions=(0.4, 0.3, 0.3), seed=seed)
    ho_idx = cal_idx + eval_idx
    n_neg_half = max(1, len(d60_sel_raw["neg"]["E2"]) // 2)
    fit_sigs = [d60_sel_raw["pos"]["E2"][i] for i in fit_idx] + d60_sel_raw["neg"]["E2"][:n_neg_half]
    fit_labels = [d60_sel_raw["labels"][i] for i in fit_idx] + [0] * n_neg_half
    refit_e2 = SelectiveAnswerPolicy.fit_logistic_calibrated(fit_sigs, fit_labels, feature_keys=FULL_SELECTIVE_KEYS)
    ho_sigs = [d60_sel_raw["pos"]["E2"][i] for i in ho_idx] + d60_sel_raw["neg"]["E2"][n_neg_half:]
    ho_losses = [d60_sel_raw["losses"][i] for i in ho_idx] + [1.0] * (len(ho_sigs) - len(ho_idx))
    ho_labels = [d60_sel_raw["labels"][i] for i in ho_idx] + [0] * (len(ho_sigs) - len(ho_idx))
    return _score_holdout_selective(refit_e2, ho_sigs, ho_losses, ho_labels, len(ho_idx))


def _load_audit_ocr_and_bm25(
    rt_e2: AIRuntime, d60_ids: list[str], f50_ids: list[str], vi_root: Path, f50_root: Path
) -> tuple[dict[str, str], dict[str, str], Any, Any]:
    ocr_cfg = rt_e2.runtime_policy.ocr if rt_e2.runtime_policy else None
    backend = ocr_cfg.backend if ocr_cfg else "easyocr"
    min_conf = ocr_cfg.min_confidence if ocr_cfg else 0.25
    max_chars = ocr_cfg.max_chars if ocr_cfg else 2400
    ocr_d60 = load_or_extract_ocr(d60_ids, vi_root, backend, min_conf, max_chars)
    ocr_f50 = load_or_extract_ocr(f50_ids, f50_root, backend, min_conf, max_chars)
    return ocr_d60, ocr_f50, build_ocr_bm25_index(ocr_d60), build_ocr_bm25_index(ocr_f50)


def _run_selective_audits(
    rt_e2: AIRuntime,
    e0: dict[str, Any],
    kw: dict[str, Any],
    ocr_bm25: tuple[Any, ...],
    rag_res: tuple[Any, ...],
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    ocr_d60, ocr_f50, bm25_d60, bm25_f50 = ocr_bm25
    d60_by, f50_by = rag_res
    d60_sim0 = compute_similarity_matrix(e0["d60_txt"], e0["d60_img"])
    d60_sim2 = compute_similarity_matrix(kw["d60_txt_e2"], e0["d60_img"])
    f50_sim0 = compute_similarity_matrix(e0["f50_txt"], e0["f50_img"])
    f50_sim2 = compute_similarity_matrix(kw["f50_txt_e2"], e0["f50_img"])
    d60_neg = build_verified_neg_pairs(kw["dev60_items"], kw["d60_ids"], ocr_d60, bm25_d60, limit=16)
    f50_neg = build_verified_neg_pairs(kw["f50_items"], kw["f50_ids"], ocr_f50, bm25_f50, limit=10)
    d60_raw, d60_sel = audit_selective_e0_vs_e2(
        rt_e2,
        kw["dev60_items"],
        kw["vi_root"],
        ocr_d60,
        bm25_d60,
        d60_sim0,
        d60_sim2,
        d60_by["R1_ocr_bm25_k3"],
        d60_neg,
    )
    _, f50_sel = audit_selective_e0_vs_e2(
        rt_e2, kw["f50_items"], kw["f50_root"], ocr_f50, bm25_f50, f50_sim0, f50_sim2, f50_by["R1_ocr_bm25_k3"], f50_neg
    )
    d60_sel["refit_a2_e2_dev60_holdout"] = _fit_and_score_selective_holdout(kw["dev60_items"], d60_raw, seed)
    return d60_sel, f50_sel


def run_e2_qa_and_selective_audit(rt_e2: AIRuntime, **kw: Any) -> dict[str, Any]:
    """Load Qwen3-VL once in AIRuntime(E2) and run dev_60/frozen_50 RAG & selective audits."""
    t_q0 = time.perf_counter()
    rt_e2.qa_adapter()
    qa_cold_s = round(time.perf_counter() - t_q0, 2)
    e0 = kw["e0"]
    ocr_d60, ocr_f50, bm25_d60, bm25_f50 = _load_audit_ocr_and_bm25(
        rt_e2, kw["d60_ids"], kw["f50_ids"], kw["vi_root"], kw["f50_root"]
    )
    d60_rag, d60_preds, d60_by = eval_split_rag_cached(
        rt_e2, "dev_60", kw["dev60_items"], kw["vi_root"], ocr_d60, bm25_d60, e0["d60_pq"], kw["d60_pq_e2"]
    )
    f50_rag, f50_preds, f50_by = eval_split_rag_cached(
        rt_e2, "frozen_50", kw["f50_items"], kw["f50_root"], ocr_f50, bm25_f50, e0["f50_pq"], kw["f50_pq_e2"]
    )
    d60_sel, f50_sel = _run_selective_audits(
        rt_e2, e0, kw, (ocr_d60, ocr_f50, bm25_d60, bm25_f50), (d60_by, f50_by), kw["seed"]
    )
    return {
        "qa_cold_s": qa_cold_s,
        "e2_meta": rt_e2.metadata(),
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


def _is_adapter_integrity_ok(
    fail_closed: dict[str, bool],
    cg: dict[str, bool],
    ic: dict[str, bool],
    activation: dict[str, Any],
    e0_sha: str,
    e2_sha: str,
    e2_meta: dict[str, Any],
    lock: ReleaseLock,
) -> bool:
    checks = [
        all(fail_closed.values()),
        all(cg.values()),
        all(ic.values()),
        activation["e0_loaded_sha"] == e0_sha,
        bool(activation["e0_adapter_active"]),
        activation["e2_loaded_sha"] == e2_sha,
        bool(activation["e2_adapter_active"]),
        activation["e0_vs_e2_text_mean_cos"] < 0.99999,
        activation["base_vs_e2_text_mean_cos"] < 0.9999,
        activation["e0_vs_e2_image_min_cos"] >= 0.99999,
        e2_meta["loaded_qa_adapter_sha256"] == lock.qa.adapter.sha256,
        bool(e2_meta["qa_adapter_active"]),
    ]
    return all(checks)


def _is_parity_contract_ok(
    rt_vs_direct_min_cos: float, cache_isolated: bool, api_contract: dict[str, Any], e2_gen: str, e2_sha: str
) -> bool:
    checks = [
        rt_vs_direct_min_cos >= 0.9999,
        cache_isolated,
        bool(api_contract["ready_ok"]),
        api_contract["ready_active_generation"] == e2_gen,
        api_contract["ready_loaded_retrieval_sha"] == e2_sha,
        bool(api_contract["ready_retrieval_active"]),
        bool(api_contract["qa_mean_logprob_present"]),
    ]
    return all(checks)


def _build_retrieval_parity_gates(
    ov_t2i_e2: dict[str, Any],
    ov_i2t_e2: dict[str, Any],
    ms_t2v_e2: dict[str, Any],
    f50_rag: dict[str, Any],
    f50_m_e2: dict[str, Any],
) -> list[dict[str, Any]]:
    drop, qa_drop = THRESHOLDS["max_r1_drop_pp"], THRESHOLDS["max_oracle_anls_drop_pp"]
    t2i_thr = round(G4_REF["openviic_t2i_r1"] - drop, 6)
    i2t_thr = round(G4_REF["openviic_i2t_hit1"] - drop, 6)
    ms_thr = round(G4_REF["msvd_t2v_r1"] - drop, 6)
    ora_thr = round(G4_REF["oracle_qa_anls"] - qa_drop, 6)
    e2_note = "Strict immutable gate; E2 remains unpromoted candidate if FAIL."
    rec_min, rag_min = THRESHOLDS["evidence_recall5_min"], THRESHOLDS["rag_anls_min"]
    return [
        gate("openviic_t2i_r1_no_regression", ov_t2i_e2["Recall@1"] >= t2i_thr, ov_t2i_e2["Recall@1"], t2i_thr),
        gate("openviic_i2t_hit1_no_regression", ov_i2t_e2["Hit@1"] >= i2t_thr, ov_i2t_e2["Hit@1"], i2t_thr),
        gate("msvd_t2v_r1_no_regression", ms_t2v_e2["Recall@1"] >= ms_thr, ms_t2v_e2["Recall@1"], ms_thr),
        gate("oracle_qa_no_regression", f50_rag["oracle"]["ANLS"] >= ora_thr, f50_rag["oracle"]["ANLS"], ora_thr),
        gate(
            "viinfo_frozen50_e2_evidence_recall5",
            f50_m_e2["Recall@5"] >= rec_min,
            f50_m_e2["Recall@5"],
            rec_min,
            note=e2_note,
        ),
        gate(
            "viinfo_frozen50_e2_rrf_rag_anls",
            f50_rag["R2_rrf_E2_k3"]["ANLS"] >= rag_min,
            f50_rag["R2_rrf_E2_k3"]["ANLS"],
            rag_min,
            note=e2_note,
        ),
    ]


def build_parity_gates(*args: Any) -> list[dict[str, Any]]:
    """Build strict immutable parity and regression gates for E0 vs E2."""
    fail_closed, cg, ic, activation, e0_sha, e2_sha, e2_meta, lock = args[:8]
    rt_vs_direct_min_cos, cache_isolated, api_contract, e2_gen = args[8:12]
    ov_t2i_e2, ov_i2t_e2, ms_t2v_e2, f50_rag, f50_m_e2, peak_res_ratio, cleanup = args[12:19]
    ad_ok = _is_adapter_integrity_ok(fail_closed, cg, ic, activation, e0_sha, e2_sha, e2_meta, lock)
    par_ok = _is_parity_contract_ok(rt_vs_direct_min_cos, cache_isolated, api_contract, e2_gen, e2_sha)
    par_det = {"min_cos": rt_vs_direct_min_cos, "cache_isolated": cache_isolated, "api": api_contract}
    vram_max, free_min = THRESHOLDS["peak_vram_reserved_ratio_max"], THRESHOLDS["shutdown_freed_ratio_min"]
    ad_note = "E0/E2 active, E2!=E0 text, frozen vision, fail-closed"
    return [
        gate("adapter_integrity_and_e2_activation", ad_ok, activation, ad_note),
        gate("embedding_parity_and_gen_isolation", par_ok, par_det, True),
        *_build_retrieval_parity_gates(ov_t2i_e2, ov_i2t_e2, ms_t2v_e2, f50_rag, f50_m_e2),
        gate("single_gpu_peak_vram_reserved_ratio", peak_res_ratio <= vram_max, peak_res_ratio, vram_max),
        gate(
            "shutdown_freed_ratio",
            cleanup["shutdown_freed_ratio"] >= free_min,
            cleanup["shutdown_freed_ratio"],
            free_min,
        ),
    ]
