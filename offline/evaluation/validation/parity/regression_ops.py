"""Gallery indexing, per-sample scoring, and gate builders for final_regression."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

from offline.evaluation import score_qa_prediction
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context
from src.vietmedia.qa import SelectiveAnswerPolicy, build_ocr_bm25_index
from src.vietmedia.retrieval import chunked_exact_topk, validate_and_normalize_embeddings
from src.vietmedia.serving.runtime import AIRuntime

from ..common import THRESHOLDS, gate


def _collect_gallery_relpaths(qa_root: Path, sample_qa: list[dict[str, Any]]) -> list[str]:
    uniq_rels = list(dict.fromkeys(rel for it in sample_qa for rel in it["image_paths"]))
    for p in sorted((qa_root / "images").rglob("*")):
        if len(uniq_rels) >= 12:
            break
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            rel = p.relative_to(qa_root).as_posix()
            if rel not in uniq_rels:
                uniq_rels.append(rel)
    return uniq_rels


def _extract_gallery_ocr(rt: AIRuntime, qa_root: Path, uniq_rels: list[str]) -> tuple[dict[str, str], int]:
    ocr_cfg = rt.runtime_policy.ocr if rt.runtime_policy else None
    backend = ocr_cfg.backend if ocr_cfg else "easyocr"
    min_conf = ocr_cfg.min_confidence if ocr_cfg else 0.25
    max_chars = ocr_cfg.max_chars if ocr_cfg else 2400
    ocr_adapter = VietnameseOCRAdapter(lang="vi", backend=backend)
    ocr_adapter.load()
    ocr_by_id: dict[str, str] = {}
    uuid_prefix_hits = 0
    for rel in uniq_rels:
        txt = format_ocr_context(
            ocr_adapter.extract_text(qa_root / rel), source_image_id=None, min_confidence=min_conf, max_chars=max_chars
        )
        uuid_prefix_hits += int(txt.startswith("["))
        ocr_by_id[rel] = txt
    del ocr_adapter
    return ocr_by_id, uuid_prefix_hits


def index_regression_gallery(
    rt: AIRuntime, qa_root: Path, sample_qa: list[dict[str, Any]]
) -> tuple[list[str], dict[str, str], Any, Any, Any, int]:
    """Extract clean OCR + visual embeddings for the regression sample gallery."""
    uniq_rels = _collect_gallery_relpaths(qa_root, sample_qa)
    ocr_by_id, uuid_prefix_hits = _extract_gallery_ocr(rt, qa_root, uniq_rels)
    gal_embs = validate_and_normalize_embeddings(
        rt.retrieval_encoder().encode_images([qa_root / rel for rel in uniq_rels]), expected_dim=rt.embedding_dim
    )
    q_embs = validate_and_normalize_embeddings(
        rt.retrieval_encoder().encode_texts([it["question"] for it in sample_qa]), expected_dim=rt.embedding_dim
    )
    return uniq_rels, ocr_by_id, build_ocr_bm25_index(ocr_by_id), gal_embs, q_embs, uuid_prefix_hits


def _build_regression_scored_row(
    it: dict[str, Any],
    resp: Any,
    sel: dict[str, Any],
    chosen_ids: list[str],
    signals: tuple[float, float, float],
    lats: tuple[float, float, float, float],
) -> dict[str, Any]:
    top1_vis, vis_margin, bm25_top1 = signals
    ret_ms, media_ms, ver_ms, total_ms = lats
    audit = resp.grounding_audit
    scored = score_qa_prediction(
        it,
        pred_answer=resp.answer_vi,
        status=resp.status,
        latency_ms=total_ms,
        validation_error=resp.validation_error,
        citation_reference_valid=bool(audit.citation_reference_valid) if audit else False,
        citation_complete=bool(audit.citation_complete) if audit else False,
        semantic_claim_support_status="unannotated_not_evaluated",
    )
    lat_bd = {
        "retrieval_ms": round(ret_ms, 2),
        "media_load_ms": round(media_ms, 2),
        "qa_inference_ms": round(float(resp.latency_ms), 2),
        "selective_verify_ms": round(ver_ms, 2),
        "total_ms": round(total_ms, 2),
    }
    scored.update(
        suite_group="final_regression_qa_c0",
        supplied_images=chosen_ids,
        mean_logprob=resp.mean_logprob,
        top1_visual=round(top1_vis, 4),
        visual_margin=round(vis_margin, 4),
        bm25_top1=round(bm25_top1, 4),
        selective_score=sel.get("score"),
        selective_should_answer=sel.get("should_answer"),
        latency_breakdown_ms=lat_bd,
    )
    return scored


def _retrieve_regression_evidence(
    question: str, q_emb: Any, gal_embs: Any, uniq_rels: list[str], bm25_idx: Any
) -> tuple[list[str], float, float, float]:
    bm_hits = bm25_idx.search(question, top_k=3)
    g_ids, g_sc = chunked_exact_topk(q_emb, gal_embs, uniq_rels, top_k=2)
    top1_vis = float(g_sc[0][0]) if g_sc[0] else 0.0
    vis_margin = float(g_sc[0][0] - g_sc[0][1]) if len(g_sc[0]) > 1 else 0.0
    bm25_top1 = float(bm_hits[0][1]) if bm_hits else 0.0
    chosen_ids = [doc_id for doc_id, _ in bm_hits[:3]] or list(g_ids[0][:3])
    return chosen_ids, top1_vis, vis_margin, bm25_top1


def _compute_regression_flags(
    resp: Any, sel: dict[str, Any], top1_vis: float, expected_keys: list[str], est: dict[str, Any], qid: str
) -> tuple[bool, bool, bool, dict[str, Any]]:
    logprob_ok = resp.status != "answered" or (resp.mean_logprob is not None and math.isfinite(resp.mean_logprob))
    vis_ok = math.isfinite(top1_vis) and top1_vis > 0.0
    keys_ok = not (set(expected_keys) - set(SelectiveAnswerPolicy.featurize(sel.get("signal") or {}).keys()))
    tok_check = {
        "question_id": qid,
        "exact_flag": bool(est.get("exact")),
        "est_input_tokens": int(est["input_tokens"]),
        "est_visual_tokens": int(est["visual_tokens"]),
        "spatial_factor": int(est["spatial_factor"]),
    }
    return logprob_ok, vis_ok, keys_ok, tok_check


def _load_regression_imgs_and_est(
    rt: AIRuntime, question: str, qa_root: Path, chosen_ids: list[str], ocr_by_id: dict[str, str]
) -> tuple[list[Any], list[EvidenceItem], dict[str, Any], float]:
    from PIL import Image

    t_m0 = time.perf_counter()
    imgs = [Image.open(qa_root / rel).convert("RGB") for rel in chosen_ids]
    ev = [
        EvidenceItem(f"ev_{k}", rel, "image", ocr_text=ocr_by_id.get(rel) or None) for k, rel in enumerate(chosen_ids)
    ]
    media_ms = (time.perf_counter() - t_m0) * 1000.0
    est = rt.qa_adapter().estimate_request_tokens(
        f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {question}", imgs
    )
    return imgs, ev, est, media_ms


def score_regression_sample(
    rt: AIRuntime,
    idx: int,
    it: dict[str, Any],
    qa_root: Path,
    uniq_rels: list[str],
    ocr_by_id: dict[str, str],
    bm25_idx: Any,
    gal_embs: Any,
    q_embs: Any,
    expected_keys: list[str],
) -> tuple[dict[str, Any], dict[str, Any], float, float, bool, bool, bool]:
    """Run one end-to-end QA-C0 regression sample and collect feature/latency checks."""
    t_req0 = time.perf_counter()
    chosen_ids, top1_vis, vis_margin, bm25_top1 = _retrieve_regression_evidence(
        it["question"], q_embs[idx : idx + 1], gal_embs, uniq_rels, bm25_idx
    )
    ret_ms = (time.perf_counter() - t_req0) * 1000.0
    imgs, ev, est, media_ms = _load_regression_imgs_and_est(rt, it["question"], qa_root, chosen_ids, ocr_by_id)
    resp = rt.answer_qa(question_vi=it["question"], images=imgs, evidence=ev, qa_mode="QA-C0", return_logprobs=True)
    rsig = {"top1_visual": top1_vis, "visual_margin": vis_margin, "bm25_top1": bm25_top1}
    sel = rt.evaluate_selective_gate(
        question_vi=it["question"],
        candidate_answer=resp.answer_vi,
        images=imgs,
        ocr_snippets=[e.ocr_text or "" for e in ev],
        retrieval_signals=rsig,
        mean_logprob=resp.mean_logprob,
    )
    ver_ms, total_ms = float(sel.get("verify_latency_ms") or 0.0), (time.perf_counter() - t_req0) * 1000.0
    lp_ok, vs_ok, fk_ok, tok = _compute_regression_flags(
        resp, sel, top1_vis, expected_keys, est, str(it["question_id"])
    )
    row = _build_regression_scored_row(
        it, resp, sel, chosen_ids, (top1_vis, vis_margin, bm25_top1), (ret_ms, media_ms, ver_ms, total_ms)
    )
    return row, tok, total_ms, ver_ms, lp_ok, vs_ok, fk_ok


def _has_e2e_verify_latency(verify_lats: list[float], qa_rows: list[dict[str, Any]]) -> bool:
    if not verify_lats or not any(v > 0.0 for v in verify_lats):
        return False
    return all(
        r["latency_breakdown_ms"]["total_ms"]
        >= r["latency_breakdown_ms"]["qa_inference_ms"] + r["latency_breakdown_ms"]["selective_verify_ms"] * 0.99
        for r in qa_rows
    )


def _build_runtime_reg_gates(rt: AIRuntime, kw: dict[str, Any]) -> list[dict[str, Any]]:
    ret_mode = rt.runtime_policy.retrieval.mode if rt.runtime_policy else None
    pol_det = {
        "fail_closed_ok": kw["fail_closed_ok"],
        "policy_cfg_ok": kw["policy_cfg_ok"],
        "lock_patch": rt.lock_spec.qa.patch_multiple,
        "effective_patch": rt.effective_qa_config.patch_multiple,
        "retrieval_mode": ret_mode,
    }
    sel_det = {
        "logprob_ok": kw["logprob_ok"],
        "vis_sig_ok": kw["vis_sig_ok"],
        "feature_keys_ok": kw["feature_keys_ok"],
        "expected_keys": kw["expected_keys"],
    }
    cg, ic = kw["cg"], kw["ic"]
    return [
        gate(
            "runtime_policy_fail_closed_and_effective_cfg", kw["fail_closed_ok"] and kw["policy_cfg_ok"], pol_det, True
        ),
        gate(
            "corruption_and_invalid_input_guards",
            all(cg.values()) and all(ic.values()),
            {"corruption": cg, "inputs": ic},
            True,
        ),
        gate(
            "clean_ocr_bm25_no_uuid_prefix",
            kw["uuid_prefix_hits"] == 0,
            {"uuid_prefix_hits": kw["uuid_prefix_hits"], "gallery_size": kw["gallery_size"]},
            {"uuid_prefix_hits": 0},
        ),
        gate(
            "selective_feature_parity_logprob_and_visual",
            kw["logprob_ok"] and kw["vis_sig_ok"] and kw["feature_keys_ok"],
            sel_det,
            True,
        ),
    ]


def build_final_regression_gates(rt: AIRuntime, **kw: Any) -> list[dict[str, Any]]:
    """Assemble all 10 final production regression gates."""
    e2e_lats, verify_lats = kw["e2e_lats"], kw["verify_lats"]
    lat_ok = _has_e2e_verify_latency(verify_lats, kw["qa_rows"])
    stats_after, cleanup = kw["stats_after"], kw["cleanup"]
    queue_clear = kw["all_fc"] and stats_after["inflight"] == 0 and stats_after["queued"] == 0
    lat_det = {
        "e2e_avg_ms": round(sum(e2e_lats) / max(len(e2e_lats), 1), 1),
        "verify_avg_ms": round(sum(verify_lats) / max(len(verify_lats), 1), 1),
    }
    vram_max, free_min = THRESHOLDS["peak_vram_reserved_ratio_max"], THRESHOLDS["shutdown_freed_ratio_min"]
    return [
        *_build_runtime_reg_gates(rt, kw),
        gate("e2e_latency_includes_verify", lat_ok, lat_det, True),
        gate("missing_evidence_refused_cleanly", kw["missing_ok"], kw["missing_ok"], True),
        gate("processor_token_estimate_parity", kw["tok_delta_ok"], kw["tok_parity_details"], "delta==0"),
        gate("single_gpu_peak_vram_reserved_ratio", kw["peak_res_ratio"] <= vram_max, kw["peak_res_ratio"], vram_max),
        gate("failure_cancel_and_real_oom_recovery", queue_clear, {**kw["fc"], "stats_after": stats_after}, True),
        gate(
            "shutdown_freed_ratio",
            cleanup["shutdown_freed_ratio"] >= free_min,
            cleanup["shutdown_freed_ratio"],
            free_min,
        ),
    ]
