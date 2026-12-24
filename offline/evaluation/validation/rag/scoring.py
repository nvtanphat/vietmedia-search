"""V0 QA evaluation and selective-answering variant scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from offline.evaluation import score_qa_prediction
from src.vietmedia.grounding import EvidenceCandidate, EvidenceItem
from src.vietmedia.qa import (
    build_selective_signal,
    wrap_direct_answer_as_grounded_response,
)
from src.vietmedia.serving.runtime import AIRuntime

from ..common import latency_stats
from .candidates import classify_rag_error
from .gallery_prep import _prepare_gallery_and_rankings  # noqa: F401


def _is_token_estimate_exact(est_info: dict[str, Any] | None, tstats: dict[str, Any]) -> bool:
    if not est_info or not est_info.get("exact"):
        return False
    return est_info["input_tokens"] == tstats["input_tokens"] and est_info["visual_tokens"] == tstats["visual_tokens"]


def _assemble_v0_row(
    it: dict[str, Any],
    cands: list[EvidenceCandidate],
    resp: Any,
    tstats: dict[str, Any],
    group_name: str,
    oracle_by_qid: dict[str, float] | None,
) -> dict[str, Any]:
    audit = resp.grounding_audit
    row = score_qa_prediction(
        it,
        pred_answer=resp.answer_vi,
        status=resp.status,
        latency_ms=resp.latency_ms,
        validation_error=resp.validation_error,
        citation_reference_valid=bool(audit and audit.citation_reference_valid),
        citation_complete=bool(audit and audit.citation_complete),
        source_correct=audit.source_correct if audit else None,
        semantic_claim_support_status="unannotated_not_evaluated",
    )
    err_type = classify_rag_error(
        kind=it["kind"],
        gt_set=set(it["image_paths"]),
        supplied_set={c.source_id for c in cands},
        status=resp.status,
        anls=row["anls"],
        oracle_anls=oracle_by_qid.get(str(it["question_id"])) if oracle_by_qid else None,
    )
    row.update(
        suite_group=group_name,
        supplied_images=[c.source_id for c in cands],
        gt_images=list(it["image_paths"]),
        visual_tokens=tstats.get("visual_tokens", 0),
        spatial_factor=tstats.get("spatial_factor", 0),
        mean_logprob=tstats.get("mean_logprob"),
        error_type=err_type,
    )
    return row


def _score_v0_item_response(
    it: dict[str, Any],
    cands: list[EvidenceCandidate],
    ev: list[EvidenceItem],
    raw_ans: str,
    lt: float,
    tstats: dict[str, Any],
    group_name: str,
    qa_mode: str,
    oracle_by_qid: dict[str, float] | None,
) -> dict[str, Any]:
    gt_set = set(it["image_paths"])
    resp = wrap_direct_answer_as_grounded_response(
        raw_ans, ev, qa_mode=qa_mode, latency_ms=lt, annotated_relevant_sources=gt_set if qa_mode == "QA-S" else None
    )
    return _assemble_v0_row(it, cands, resp, tstats, group_name, oracle_by_qid)


def _eval_single_v0_item(
    rt: AIRuntime,
    it: dict[str, Any],
    cands: list[EvidenceCandidate],
    path_by_rel: dict[str, Path],
    qa_root: Path,
    *,
    group_name: str,
    qa_mode: str,
    total_pixel_budget: int | None,
    oracle_by_qid: dict[str, float] | None,
    return_logprobs: bool,
    check_parity: bool,
) -> tuple[dict[str, Any], bool]:
    imgs = [Image.open(path_by_rel.get(c.source_id, qa_root / c.source_id)).convert("RGB") for c in cands]
    ev = [
        EvidenceItem(
            evidence_id=f"ev_{i}", source_image_id=c.source_id, media_type="image", ocr_text=c.text_snippet or None
        )
        for i, c in enumerate(cands)
    ]
    prompt = f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {it['question']}"
    est_info = (
        rt.qa_adapter().estimate_request_tokens(prompt, imgs, total_pixel_budget=total_pixel_budget)
        if check_parity
        else None
    )
    raw_ans, lt, tstats = rt.generate_auxiliary_text(
        prompt=prompt,
        images=imgs,
        max_new_tokens=rt.effective_qa_config.max_new_tokens,
        use_adapter=True,
        total_pixel_budget=total_pixel_budget,
        return_logprobs=return_logprobs,
    )
    row = _score_v0_item_response(it, cands, ev, raw_ans, lt, tstats, group_name, qa_mode, oracle_by_qid)
    return row, _is_token_estimate_exact(est_info, tstats)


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
    preds, vis_toks, lats, parity_checked, parity_exact = [], [], [], 0, 0
    item_kw = {
        "group_name": group_name,
        "qa_mode": qa_mode,
        "total_pixel_budget": total_pixel_budget,
        "oracle_by_qid": oracle_by_qid,
        "return_logprobs": return_logprobs,
    }
    for idx, (it, cands) in enumerate(zip(items, cands_by_q)):
        check_parity = idx < 5
        row, ok = _eval_single_v0_item(rt, it, cands, path_by_rel, qa_root, **item_kw, check_parity=check_parity)
        parity_checked += int(check_parity)
        parity_exact += int(check_parity and ok)
        preds.append(row)
        vis_toks.append(int(row["visual_tokens"]))
        lats.append(row["latency_ms"])
    meta = {
        "group_name": group_name,
        "total_pixel_budget": total_pixel_budget or rt.effective_qa_config.total_pixel_budget,
        "avg_visual_tokens": round(sum(vis_toks) / max(len(vis_toks), 1), 1),
        "token_estimate_parity": f"{parity_exact}/{parity_checked}",
        "latency": latency_stats(lats),
    }
    return preds, meta


def _build_signal_payload(
    it: dict[str, Any],
    cands: list[EvidenceCandidate],
    pred_row: dict[str, Any],
    vis_pair: tuple[float, float],
    bm25_s: float,
    ocrs: list[str],
    suff_lbl: str,
    ver_lbl: str,
    lat_s: float,
    lat_v: float,
) -> dict[str, Any]:
    rsig = {"top1_visual": vis_pair[0], "visual_margin": vis_pair[1], "bm25_top1": bm25_s}
    sig = build_selective_signal(
        question_vi=it["question"],
        ocr_snippets=ocrs,
        retrieval_signals=rsig,
        source_count=len({c.source_id for c in cands}),
        mean_logprob=pred_row.get("mean_logprob"),
        sufficiency_label=suff_lbl,
        verification_label=ver_lbl,
    )
    return {
        "question_id": str(it["question_id"]),
        **sig,
        "a1_latency_ms": round(lat_s, 1),
        "a2_latency_ms": round(lat_v, 1),
    }


def _collect_one_signal(
    rt: AIRuntime,
    it: dict[str, Any],
    cands: list[EvidenceCandidate],
    pred_row: dict[str, Any],
    vis_pair: tuple[float, float],
    bm25_s: float,
    ocr_by_id: dict[str, str],
    path_by_rel: dict[str, Path],
    qa_root: Path,
    run_vlm_verify: bool,
) -> tuple[dict[str, Any], float, float, bool]:
    ocrs = [ocr_by_id.get(c.source_id, "") for c in cands]
    suff_lbl, ver_lbl, lat_s, lat_v, ran = "unknown", "unknown", 0.0, 0.0, False
    if run_vlm_verify and cands:
        imgs = [Image.open(path_by_rel.get(c.source_id, qa_root / c.source_id)).convert("RGB") for c in cands]
        suff_lbl, ver_lbl, lat_s, lat_v = rt.verify_evidence_labels(
            question_vi=it["question"], candidate_answer=pred_row["pred_answer"], images=imgs, ocr_snippets=ocrs
        )
        ran = True
    payload = _build_signal_payload(it, cands, pred_row, vis_pair, bm25_s, ocrs, suff_lbl, ver_lbl, lat_s, lat_v)
    return payload, lat_s, lat_v, ran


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
    signals, a1_lats, a2_lats = [], [], []
    for idx, (it, cands, pred_row) in enumerate(zip(items, cands_by_q, ans_preds)):
        row, lat_s, lat_v, ran = _collect_one_signal(
            rt,
            it,
            cands,
            pred_row,
            vis_top1_by_q[idx],
            bm25_top1_by_q[idx],
            ocr_by_id,
            path_by_rel,
            qa_root,
            run_vlm_verify,
        )
        signals.append(row)
        if ran:
            a1_lats.append(lat_s)
            a2_lats.append(lat_v)
    return signals, a1_lats, a2_lats


def _binary_losses(labels: list[int], rows: list[dict[str, Any]]) -> list[float]:
    return [1.0 if (y == 0 or float(r["anls"]) < 0.5) else 0.0 for y, r in zip(labels, rows)]


def _continuous_losses(labels: list[int], rows: list[dict[str, Any]]) -> list[float]:
    return [1.0 if y == 0 else (1.0 - float(r["anls"])) for y, r in zip(labels, rows)]


def _compute_selective_eval_stats(
    eval_probs: list[float], eval_y: list[int], eval_rows: list[dict[str, Any]], thr: float, missing_refused: int
) -> dict[str, Any]:
    n_pos = sum(y == 1 for y in eval_y)
    n_neg = len(eval_y) - n_pos
    pos_hits = neg_refused = false_ans = 0
    acc_anls: list[float] = []
    for p, y, r in zip(eval_probs, eval_y, eval_rows):
        if y == 1 and p >= thr:
            pos_hits += 1
            acc_anls.append(float(r["anls"]))
        elif y == 0:
            neg_refused += int(p < thr)
            false_ans += int(p >= thr)
    return {
        "eval_answerable_coverage": round(pos_hits / max(n_pos, 1), 4),
        "eval_verified_neg_refusal": round(neg_refused / max(n_neg, 1), 4),
        "eval_combined_refusal": round((neg_refused + missing_refused) / max(n_neg + 5, 1), 4),
        "accepted_answer_avg_anls": round(sum(acc_anls) / max(len(acc_anls), 1), 4),
        "false_answer_rate": round(false_ans / max(n_neg, 1), 4),
    }
