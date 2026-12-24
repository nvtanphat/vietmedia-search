"""Selective answering audit helpers for multi-hop RAG."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from src.vietmedia.qa import SelectiveAnswerPolicy, build_selective_signal, compute_risk_coverage
from src.vietmedia.retrieval.hybrid import tokenize_vi
from src.vietmedia.serving.runtime import AIRuntime


def _find_verified_negative(item: dict[str, Any], vis_ranked: list[str], ocr_by_id: dict[str, str]) -> str | None:
    gt_set = set(item["image_paths"])
    ans_toks = {t for t in tokenize_vi(item["answer"]) if len(t) >= 2}
    for cand in reversed(vis_ranked):
        if cand in gt_set:
            continue
        if ans_toks and (ans_toks & set(tokenize_vi(ocr_by_id.get(cand, "")))):
            continue
        return cand
    return None


def _build_neg_probe_signal(
    rt: AIRuntime, q: str, neg_id: str, vs: list[float], ocr_by_id: dict[str, str], img_map: dict[str, Path]
) -> dict[str, Any]:
    neg_img = [Image.open(img_map[neg_id]).convert("RGB")]
    neg_ocr = ocr_by_id.get(neg_id, "")
    ns, nv, _, _ = rt.verify_evidence_labels(
        question_vi=q, candidate_answer="không rõ", images=neg_img, ocr_snippets=[neg_ocr]
    )
    # Do NOT fabricate generation log-prob on ungenerated negative probes.
    rsig = {"top1_visual": float(vs[-1]) if vs else 0.0, "visual_margin": 0.0, "bm25_top1": 0.0}
    return build_selective_signal(
        question_vi=q,
        ocr_snippets=[neg_ocr],
        retrieval_signals=rsig,
        source_count=1,
        mean_logprob=None,
        sufficiency_label=ns,
        verification_label=nv,
    )


def _build_pos_signal(
    rt: AIRuntime,
    it: dict[str, Any],
    row: dict[str, Any],
    vs: list[float],
    bm25_idx: Any,
    ocr_by_id: dict[str, str],
    img_map: dict[str, Path],
) -> dict[str, Any]:
    q = it["question"]
    bm = bm25_idx.search(q, top_k=1)
    rsig = {
        "top1_visual": float(vs[0]) if vs else 0.0,
        "visual_margin": float(vs[0] - vs[1]) if len(vs) > 1 else 0.0,
        "bm25_top1": float(bm[0][1]) if bm else 0.0,
    }
    sel_ids = row["supplied_images"]
    imgs, ocrs = [Image.open(img_map[p]).convert("RGB") for p in sel_ids], [ocr_by_id.get(p, "") for p in sel_ids]
    s_lbl, v_lbl, _, _ = rt.verify_evidence_labels(
        question_vi=q, candidate_answer=row["pred_answer"], images=imgs, ocr_snippets=ocrs
    )
    return build_selective_signal(
        question_vi=q,
        ocr_snippets=ocrs,
        retrieval_signals=rsig,
        source_count=len(sel_ids),
        mean_logprob=row.get("mean_logprob"),
        sufficiency_label=s_lbl,
        verification_label=v_lbl,
    )


def eval_selective_on_split(
    rt: AIRuntime, items: list[dict[str, Any]], rows: list[dict[str, Any]], **kw: Any
) -> tuple[list[dict[str, Any]], list[int], list[dict[str, Any]], list[int]]:
    """Collect positive and verified-negative selective signals for a split."""
    vis_ranked_by_q, vis_scores_by_q = kw["vis_ranked_by_q"], kw["vis_scores_by_q"]
    bm25_idx, ocr_by_id, img_map = kw["bm25_idx"], kw["ocr_by_id"], kw["img_map"]
    max_negatives = int(kw.get("max_negatives", 20))
    pos_sigs, pos_lbls, neg_sigs, neg_lbls = [], [], [], []
    for it, row in zip(items, rows):
        q, vs = it["question"], vis_scores_by_q.get(it["question"], [])
        pos_sigs.append(_build_pos_signal(rt, it, row, vs, bm25_idx, ocr_by_id, img_map))
        pos_lbls.append(1 if row["anls"] >= 0.5 else 0)
        neg_id = _find_verified_negative(it, vis_ranked_by_q.get(q, []), ocr_by_id)
        if neg_id is not None and len(neg_sigs) < max_negatives:
            neg_sigs.append(_build_neg_probe_signal(rt, q, neg_id, vs, ocr_by_id, img_map))
            neg_lbls.append(0)
    return pos_sigs, pos_lbls, neg_sigs, neg_lbls


def score_selective_policy(
    pol: SelectiveAnswerPolicy, pos_sigs: list[dict[str, Any]], pos_anls: list[float], neg_sigs: list[dict[str, Any]]
) -> dict[str, Any]:
    """Score selective answering policy on coverage, negative refusal, AURC, and Brier."""
    p_pos, p_neg = [pol.score(s) for s in pos_sigs], [pol.score(s) for s in neg_sigs]
    cov = sum(p >= pol.threshold for p in p_pos) / max(len(p_pos), 1)
    ref = sum(p < pol.threshold for p in p_neg) / max(len(p_neg), 1)
    rc = compute_risk_coverage(p_pos, [1.0 if a < 0.5 else 0.0 for a in pos_anls])
    brier = sum((p - float(a >= 0.5)) ** 2 for p, a in zip(p_pos, pos_anls)) / max(len(p_pos), 1)
    return {
        "threshold": pol.threshold,
        "answerable_coverage": round(cov, 4),
        "verified_neg_refusal": round(ref, 4),
        "n_pos": len(pos_sigs),
        "n_neg": len(neg_sigs),
        "aurc": rc["aurc"],
        "brier": round(brier, 4),
    }
