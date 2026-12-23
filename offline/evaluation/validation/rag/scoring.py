"""V0 QA evaluation, gallery/ranking preparation, and selective-answering variant scoring."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

from PIL import Image

from offline.evaluation import score_qa_prediction
from src.vietmedia.config import ReleaseLock, canonical_json_sha256
from src.vietmedia.grounding import EvidenceCandidate, EvidenceItem
from src.vietmedia.qa import (
    SelectiveAnswerPolicy,
    build_ocr_bm25_index,
    build_selective_signal,
    compute_ece_and_brier,
    compute_risk_coverage,
    fit_conformal_risk_threshold,
    hybrid_retrieve_rrf,
    wrap_direct_answer_as_grounded_response,
)
from src.vietmedia.retrieval import chunked_exact_topk, validate_and_normalize_embeddings
from src.vietmedia.serving.runtime import AIRuntime

from ..common import THRESHOLDS, latency_stats
from .candidates import build_or_load_ocr_cache, classify_rag_error, make_candidates_from_scores


def _eval_v0_qa(
    rt: AIRuntime,
    items: list[dict[str, Any]],
    cands_by_q: list[list[EvidenceCandidate]],
    path_by_rel: dict[str, Path],
    qa_root: Path,
    *,
    group_name: str,
    qa_mode: str = "QA-C1",
    total_pixel_budget: int | None = None,
    oracle_by_qid: dict[str, float] | None = None,
    return_logprobs: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run the EXACT canonical V0 QA pipeline (identical prompt, decoding, 32px grid)."""
    preds: list[dict[str, Any]] = []
    vis_toks: list[int] = []
    lats: list[float] = []
    token_parity_checked = 0
    token_parity_exact = 0

    for it, cands in zip(items, cands_by_q):
        gt_set = set(it["image_paths"])
        imgs = [
            Image.open(path_by_rel[c.source_id] if c.source_id in path_by_rel else qa_root / c.source_id).convert("RGB")
            for c in cands
        ]
        ev = [
            EvidenceItem(
                evidence_id=f"ev_{i}", source_image_id=c.source_id, media_type="image", ocr_text=c.text_snippet or None
            )
            for i, c in enumerate(cands)
        ]
        prompt = f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {it['question']}"
        # Verify scheduler's processor-derived token estimator matches actual inference tokens 100%.
        est_info = None
        if token_parity_checked < 5:
            est_info = rt.qa_adapter().estimate_request_tokens(prompt, imgs, total_pixel_budget=total_pixel_budget)
        raw_ans, lt, tstats = rt.generate_auxiliary_text(
            prompt=prompt,
            images=imgs,
            max_new_tokens=rt.effective_qa_config.max_new_tokens,
            use_adapter=True,
            total_pixel_budget=total_pixel_budget,
            return_logprobs=return_logprobs,
        )
        if est_info is not None:
            token_parity_checked += 1
            if (
                est_info.get("exact")
                and est_info["input_tokens"] == tstats["input_tokens"]
                and est_info["visual_tokens"] == tstats["visual_tokens"]
            ):
                token_parity_exact += 1

        resp = wrap_direct_answer_as_grounded_response(
            raw_ans,
            ev,
            qa_mode=qa_mode,
            latency_ms=lt,
            annotated_relevant_sources=gt_set if qa_mode == "QA-S" else None,
        )
        audit = resp.grounding_audit
        row = score_qa_prediction(
            it,
            pred_answer=resp.answer_vi,
            status=resp.status,
            latency_ms=resp.latency_ms,
            validation_error=resp.validation_error,
            citation_reference_valid=bool(audit.citation_reference_valid) if audit else False,
            citation_complete=bool(audit.citation_complete) if audit else False,
            source_correct=audit.source_correct if audit else None,
            semantic_claim_support_status="unannotated_not_evaluated",
        )
        row["suite_group"] = group_name
        row["supplied_images"] = [c.source_id for c in cands]
        row["gt_images"] = list(it["image_paths"])
        row["visual_tokens"] = tstats.get("visual_tokens", 0)
        row["spatial_factor"] = tstats.get("spatial_factor", 0)
        row["mean_logprob"] = tstats.get("mean_logprob")
        row["error_type"] = classify_rag_error(
            kind=it["kind"],
            gt_set=gt_set,
            supplied_set={c.source_id for c in cands},
            status=resp.status,
            anls=row["anls"],
            oracle_anls=oracle_by_qid.get(str(it["question_id"])) if oracle_by_qid else None,
        )
        preds.append(row)
        vis_toks.append(int(tstats.get("visual_tokens", 0)))
        lats.append(row["latency_ms"])

    meta = {
        "group_name": group_name,
        "total_pixel_budget": total_pixel_budget or rt.effective_qa_config.total_pixel_budget,
        "avg_visual_tokens": round(sum(vis_toks) / max(len(vis_toks), 1), 1),
        "token_estimate_parity": f"{token_parity_exact}/{token_parity_checked}",
        "latency": latency_stats(lats),
    }
    return preds, meta


def _collect_verification_signals(
    rt: AIRuntime,
    items: list[dict[str, Any]],
    cands_by_q: list[list[EvidenceCandidate]],
    ans_preds: list[dict[str, Any]],
    vis_top1_by_q: list[tuple[float, float]],
    bm25_top1_by_q: list[float],
    ocr_by_id: dict[str, str],
    path_by_rel: dict[str, Path],
    qa_root: Path,
    *,
    run_vlm_verify: bool = True,
) -> tuple[list[dict[str, Any]], list[float], list[float]]:
    signals: list[dict[str, Any]] = []
    a1_lats: list[float] = []
    a2_lats: list[float] = []
    for idx, (it, cands, pred_row) in enumerate(zip(items, cands_by_q, ans_preds)):
        ocrs = [ocr_by_id.get(c.source_id, "") for c in cands]
        suff_lbl = "unknown"
        ver_lbl = "unknown"
        lat_s = lat_v = 0.0
        if run_vlm_verify and cands:
            imgs = [
                Image.open(path_by_rel[c.source_id] if c.source_id in path_by_rel else qa_root / c.source_id).convert(
                    "RGB"
                )
                for c in cands
            ]
            suff_lbl, ver_lbl, lat_s, lat_v = rt.verify_evidence_labels(
                question_vi=it["question"],
                candidate_answer=pred_row["pred_answer"],
                images=imgs,
                ocr_snippets=ocrs,
            )
            a1_lats.append(lat_s)
            a2_lats.append(lat_v)

        top1_v, margin_v = vis_top1_by_q[idx]
        sig = build_selective_signal(
            question_vi=it["question"],
            ocr_snippets=ocrs,
            retrieval_signals={"top1_visual": top1_v, "visual_margin": margin_v, "bm25_top1": bm25_top1_by_q[idx]},
            source_count=len({c.source_id for c in cands}),
            mean_logprob=pred_row.get("mean_logprob"),
            sufficiency_label=suff_lbl,
            verification_label=ver_lbl,
        )
        signals.append(
            {
                "question_id": str(it["question_id"]),
                **sig,
                "a1_latency_ms": round(lat_s, 1),
                "a2_latency_ms": round(lat_v, 1),
            }
        )
    return signals, a1_lats, a2_lats


def _prepare_gallery_and_rankings(
    rt: AIRuntime,
    qa_items: list[dict[str, Any]],
    qa_root: Path,
    ocr_cache_path: Path,
    *,
    ocr_backend: str,
    max_gallery_images: int,
    gallery_seed: int,
    rrf_k: int = 60,
    bm25_top_k: int = 20,
    visual_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> dict[str, Any]:
    all_img_paths = sorted(
        p
        for p in (qa_root / "images").rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    total_avail = len(all_img_paths)
    if len(all_img_paths) > max_gallery_images:
        req_rels = {p for it in qa_items for p in it["image_paths"]}
        req_paths = [p for p in all_img_paths if p.relative_to(qa_root).as_posix() in req_rels]
        dist_paths = [p for p in all_img_paths if p.relative_to(qa_root).as_posix() not in req_rels]
        rng = random.Random(gallery_seed)
        rng.shuffle(dist_paths)
        selected_paths = sorted(
            req_paths + dist_paths[: max(0, max_gallery_images - len(req_paths))],
            key=lambda x: x.relative_to(qa_root).as_posix(),
        )
    else:
        selected_paths = all_img_paths

    gallery_ids = [p.relative_to(qa_root).as_posix() for p in selected_paths]
    path_by_rel = dict(zip(gallery_ids, selected_paths))

    rt.retrieval_encoder()
    rt.qa_adapter()

    ocr_by_id, _spans_by_id, ocr_lats_ms, ocr_meta = build_or_load_ocr_cache(
        gallery_ids, path_by_rel, ocr_cache_path, ocr_backend=ocr_backend
    )
    bm25_index = build_ocr_bm25_index(ocr_by_id)

    t_g0 = time.perf_counter()
    gallery_embs = validate_and_normalize_embeddings(
        rt.retrieval_encoder().encode_images(selected_paths), expected_dim=rt.embedding_dim
    )
    global_index_s = round(time.perf_counter() - t_g0, 2)
    q_embs = validate_and_normalize_embeddings(
        rt.retrieval_encoder().encode_texts([it["question"] for it in qa_items]), expected_dim=rt.embedding_dim
    )

    r0_cands: list[list[EvidenceCandidate]] = []
    r1_cands: list[list[EvidenceCandidate]] = []
    r2_cands: list[list[EvidenceCandidate]] = []
    vis_top1: list[tuple[float, float]] = []
    bm25_top1: list[float] = []
    q_lats_ms: list[float] = []

    for idx, it in enumerate(qa_items):
        tq0 = time.perf_counter()
        g_ids, g_sc = chunked_exact_topk(
            q_embs[idx : idx + 1], gallery_embs, gallery_ids, top_k=min(bm25_top_k, len(gallery_ids))
        )
        c_r0 = make_candidates_from_scores(
            g_ids[0], [float(x) for x in g_sc[0]], "global_visual", ocr_by_id=ocr_by_id, top_n=10
        )
        vis_top1.append((c_r0[0].score if c_r0 else 0.0, (c_r0[0].score - c_r0[1].score) if len(c_r0) > 1 else 0.0))

        bm_hits = bm25_index.search(it["question"], top_k=bm25_top_k)
        c_r1 = [
            EvidenceCandidate(
                evidence_id=doc_id,
                source_id=doc_id,
                score=round(float(sc), 6),
                rank=r,
                modality="ocr_bm25",
                parent_id=doc_id,
                text_snippet=ocr_by_id.get(doc_id, "")[:200],
            )
            for r, (doc_id, sc) in enumerate(bm_hits[:10], start=1)
        ]
        bm25_top1.append(c_r1[0].score if c_r1 else 0.0)

        rrf_hits = hybrid_retrieve_rrf(
            it["question"],
            g_ids[0],
            bm25_index,
            rrf_k=rrf_k,
            top_n=10,
            bm25_top_k=bm25_top_k,
            visual_weight=visual_weight,
            bm25_weight=bm25_weight,
        )
        c_r2 = [
            EvidenceCandidate(
                evidence_id=doc_id,
                source_id=doc_id,
                score=round(float(sc), 6),
                rank=r,
                modality="rrf_hybrid",
                parent_id=doc_id,
                text_snippet=ocr_by_id.get(doc_id, "")[:200],
            )
            for r, (doc_id, sc) in enumerate(rrf_hits, start=1)
        ]
        q_lats_ms.append((time.perf_counter() - tq0) * 1000.0)
        r0_cands.append(c_r0)
        r1_cands.append(c_r1)
        r2_cands.append(c_r2)

    return {
        "total_avail": total_avail,
        "gallery_ids": gallery_ids,
        "path_by_rel": path_by_rel,
        "gallery_embs": gallery_embs,
        "q_embs": q_embs,
        "ocr_by_id": ocr_by_id,
        "ocr_lats_ms": ocr_lats_ms,
        "ocr_meta": ocr_meta,
        "bm25_index": bm25_index,
        "global_index_s": global_index_s,
        "q_lats_ms": q_lats_ms,
        "r0_cands": r0_cands,
        "r1_cands": r1_cands,
        "r2_cands": r2_cands,
        "vis_top1": vis_top1,
        "bm25_top1": bm25_top1,
    }


def _evaluate_selective_variant(
    label: str,
    feature_keys: list[str],
    fit_sigs: list[dict[str, Any]],
    fit_y: list[int],
    cal_sigs: list[dict[str, Any]],
    cal_y: list[int],
    cal_rows: list[dict[str, Any]],
    eval_sigs: list[dict[str, Any]],
    eval_y: list[int],
    eval_rows: list[dict[str, Any]],
    missing_refused: int,
    *,
    lock: ReleaseLock,
    fit_split_label: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    policy = SelectiveAnswerPolicy.fit_logistic_calibrated(
        fit_sigs,
        fit_y,
        feature_keys=feature_keys,
        min_coverage=THRESHOLDS["answerable_coverage_min"],
        target_refusal_rate=THRESHOLDS["refusal_acc_min"],
    )
    cal_probs = [policy.score(s) for s in cal_sigs]
    eval_probs = [policy.score(s) for s in eval_sigs]
    eval_cand_bin = [1.0 if (y == 0 or float(r["anls"]) < 0.5) else 0.0 for y, r in zip(eval_y, eval_rows)]
    eval_cand_cont = [1.0 if y == 0 else (1.0 - float(r["anls"])) for y, r in zip(eval_y, eval_rows)]
    cal_losses_bin = [1.0 if (y == 0 or float(r["anls"]) < 0.5) else 0.0 for y, r in zip(cal_y, cal_rows)]

    rc_bin = compute_risk_coverage(eval_probs, eval_cand_bin)
    rc_cont = compute_risk_coverage(eval_probs, eval_cand_cont)
    cal_metrics = compute_ece_and_brier(eval_probs, eval_y)
    crc = fit_conformal_risk_threshold(cal_probs, cal_losses_bin, alpha=0.25, bound_b=1.0)
    # Use CRC threshold only when feasible; else calibrated fit threshold.
    thr = crc["threshold"] if crc["feasible"] else policy.threshold
    e_pos = [p >= thr for p, y in zip(eval_probs, eval_y) if y == 1]
    e_neg = [p >= thr for p, y in zip(eval_probs, eval_y) if y == 0]
    cov = sum(1 for ok in e_pos if ok) / max(len(e_pos), 1)
    neg_ref = sum(1 for ok in e_neg if not ok) / max(len(e_neg), 1)
    comb_ref = (sum(1 for ok in e_neg if not ok) + missing_refused) / max(len(e_neg) + 5, 1)
    acc_anls = [float(r["anls"]) for r, p, y in zip(eval_rows, eval_probs, eval_y) if y == 1 and p >= thr]
    false_ans = sum(1 for p, y in zip(eval_probs, eval_y) if y == 0 and p >= thr) / max(
        sum(1 for y in eval_y if y == 0), 1
    )

    report = {
        "variant": label,
        "feature_keys": feature_keys,
        "threshold_used": round(float(thr), 4),
        "fit_threshold": policy.threshold,
        "crc": crc,
        "calibration": cal_metrics,
        "risk_coverage_bin": rc_bin,
        "risk_coverage_cont": rc_cont,
        "eval_answerable_coverage": round(cov, 4),
        "eval_verified_neg_refusal": round(neg_ref, 4),
        "eval_combined_refusal": round(comb_ref, 4),
        "accepted_answer_avg_anls": round(sum(acc_anls) / max(len(acc_anls), 1), 4),
        "false_answer_rate": round(false_ans, 4),
    }
    sel_payload = {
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
