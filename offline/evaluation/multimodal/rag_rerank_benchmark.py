"""Canonical V3.2 Stage A (retrieval-only) and Stage B/C (end-to-end RAG) helpers."""

from __future__ import annotations

import math
import time
from dataclasses import replace
from typing import Any

from src.vietmedia.qa import (
    CandidateEvidence,
    QueryPlan,
    assess_evidence_sufficiency,
    build_ocr_bm25_index,
    evaluate_claim_grounding,
    plan_vietnamese_query,
    select_budgeted_evidence,
)
from src.vietmedia.retrieval import RerankerCandidate, rerank_modality_aware


def build_bm25_candidates(
    plan: QueryPlan,
    bm25_index: Any,
    ocr_by_id: dict[str, str],
    pool_size: int,
) -> list[CandidateEvidence]:
    """Retrieve expanded OCR-BM25 candidate pool preserving diacritics and original query anchor."""
    ranked = bm25_index.search(plan.original_query, top_k=pool_size)
    return [
        CandidateEvidence(
            evidence_id=doc_id,
            asset_id=doc_id,
            modality="image",
            ocr_text=ocr_by_id.get(doc_id, ""),
            provenance="ocr_bm25",
            base_score=float(sc),
        )
        for doc_id, sc in ranked
    ]


def _to_reranker_cand(cand: CandidateEvidence, rank: int) -> RerankerCandidate:
    return RerankerCandidate(
        evidence_id=cand.evidence_id,
        asset_id=cand.asset_id,
        modality=cand.modality,
        ocr_text=cand.ocr_text,
        asr_text=cand.asr_text,
        audio_events=cand.audio_events,
        caption=cand.caption,
        base_score=cand.base_score,
        base_rank=rank,
    )


def apply_reranker_to_candidates(
    plan: QueryPlan,
    candidates: list[CandidateEvidence],
    adapter: Any,
    *,
    rerank_weight: float = 0.75,
    base_weight: float = 0.25,
) -> tuple[list[CandidateEvidence], str | None, dict[str, Any]]:
    """Score identical candidate pool with Qwen3-VL-Reranker-2B without penalizing missing-text items."""
    rcands = [_to_reranker_cand(c, i + 1) for i, c in enumerate(candidates)]
    ranked_rows, fb, meta = rerank_modality_aware(
        plan.original_query, rcands, adapter, rerank_weight=rerank_weight, base_weight=base_weight
    )
    by_id = {c.evidence_id: c for c in candidates}
    out = [replace(by_id[rc.evidence_id], rerank_score=rsc, fused_score=fsc) for rc, fsc, rsc in ranked_rows]
    return out, fb, meta


def _dcg_at_k(ranked_ids: list[str], gt_set: set[str], k: int) -> float:
    return sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked_ids[:k]) if d in gt_set)


def score_ranking_item(ranked_ids: list[str], selected_ids: list[str], gt_set: set[str]) -> dict[str, float]:
    """Compute Recall@3/5/10, All-source Recall@3/5/10, MRR, nDCG@10, and selection P/R."""
    n_gt = max(1, len(gt_set))
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(10, len(gt_set)))) or 1.0
    first_rank = next((i + 1 for i, d in enumerate(ranked_ids) if d in gt_set), 0)
    sel_hits = len(gt_set & set(selected_ids))
    return {
        "r3": len(gt_set & set(ranked_ids[:3])) / n_gt,
        "r5": len(gt_set & set(ranked_ids[:5])) / n_gt,
        "r10": len(gt_set & set(ranked_ids[:10])) / n_gt,
        "all3": float(gt_set.issubset(set(ranked_ids[:3]))),
        "all5": float(gt_set.issubset(set(ranked_ids[:5]))),
        "all10": float(gt_set.issubset(set(ranked_ids[:10]))),
        "mrr": (1.0 / first_rank) if first_rank else 0.0,
        "ndcg10": _dcg_at_k(ranked_ids, gt_set, 10) / ideal,
        "sel_rec": sel_hits / n_gt,
        "sel_prec": sel_hits / max(1, len(selected_ids)),
        "sel_all": float(sel_hits == len(gt_set)),
        "sel_k": float(len(selected_ids)),
    }


def _aggregate_item_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in keys}


def _select_ids_for_stage_a(
    plan: QueryPlan, cands: list[CandidateEvidence], variant: str, opts: dict[str, Any]
) -> list[str]:
    if variant == "R0":
        return [c.evidence_id for c in cands[:3]]
    sel = select_budgeted_evidence(
        plan,
        cands,
        max_images=int(opts["max_images"]),
        use_rerank_pruning=(variant == "R2" and bool(opts["use_rerank_pruning"])),
        score_gap_ratio=float(opts["score_gap_ratio"]),
        abs_min_rerank=float(opts["abs_min_rerank"]),
    )
    return [c.evidence_id for c in sel.selected]


def _eval_single_stage_a(
    it: dict[str, Any], bm25: Any, ocr_by_id: dict[str, str], variant: str, opts: dict[str, Any]
) -> tuple[dict[str, float], dict[str, Any], float | None]:
    plan = plan_vietnamese_query(it["question"])
    cands = build_bm25_candidates(plan, bm25, ocr_by_id, 10 if variant == "R0" else int(opts["pool_size"]))
    fb, rk_lat = None, None
    if variant == "R2" and opts.get("adapter") is not None:
        t0 = time.perf_counter()
        cands, fb, meta = apply_reranker_to_candidates(
            plan,
            cands,
            opts["adapter"],
            rerank_weight=float(opts["rerank_weight"]),
            base_weight=float(opts["base_weight"]),
        )
        rk_lat = float(meta.get("latency_ms") or (time.perf_counter() - t0) * 1000.0)
    sel_ids = _select_ids_for_stage_a(plan, cands, variant, opts)
    ranked_ids, gt_set = [c.evidence_id for c in cands], set(it["image_paths"])
    m = score_ranking_item(ranked_ids, sel_ids, gt_set)
    rec = {
        "question_id": it["question_id"],
        "kind": it["kind"],
        "intent": plan.intent,
        "ranked_top10": ranked_ids[:10],
        "selected_ids": sel_ids,
        "gt_images": sorted(gt_set),
        "rerank_fallback": fb,
        **m,
    }
    return m, rec, rk_lat


def _summarize_stage_a(
    variant: str,
    pool_size: int,
    max_images: int,
    metric_rows: list[dict[str, float]],
    per_item: list[dict[str, Any]],
    rk_lats: list[float],
) -> dict[str, Any]:
    paired = list(zip(metric_rows, per_item, strict=True))
    return {
        "variant": variant,
        "pool_size": 10 if variant == "R0" else pool_size,
        "max_images": 3 if variant == "R0" else max_images,
        "overall": _aggregate_item_metrics(metric_rows),
        "single": _aggregate_item_metrics([m for m, p in paired if p["kind"] == "single"]),
        "multi": _aggregate_item_metrics([m for m, p in paired if p["kind"] == "multi"]),
        "mean_rerank_ms": round(sum(rk_lats) / len(rk_lats), 2) if rk_lats else 0.0,
    }


def evaluate_stage_a_variant(
    items: list[dict[str, Any]],
    ocr_by_id: dict[str, str],
    *,
    variant: str,
    pool_size: int = 20,
    max_images: int = 3,
    adapter: Any = None,
    rerank_weight: float = 0.75,
    base_weight: float = 0.25,
    use_rerank_pruning: bool = True,
    score_gap_ratio: float = 0.55,
    abs_min_rerank: float = 0.25,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run Stage A retrieval-only benchmark for R0 (BM25 k3), R1 (expanded+select), or R2 (+reranker)."""
    if variant not in {"R0", "R1", "R2"}:
        raise ValueError(f"Unsupported Stage A variant: {variant!r}")
    opts = {
        "pool_size": pool_size,
        "max_images": max_images,
        "adapter": adapter,
        "rerank_weight": rerank_weight,
        "base_weight": base_weight,
        "use_rerank_pruning": use_rerank_pruning,
        "score_gap_ratio": score_gap_ratio,
        "abs_min_rerank": abs_min_rerank,
    }
    bm25, metric_rows, per_item, rk_lats = build_ocr_bm25_index(ocr_by_id), [], [], []
    for it in items:
        m, rec, lat = _eval_single_stage_a(it, bm25, ocr_by_id, variant, opts)
        metric_rows.append(m)
        per_item.append(rec)
        if lat is not None:
            rk_lats.append(lat)
    return _summarize_stage_a(variant, pool_size, max_images, metric_rows, per_item, rk_lats), per_item


def build_rag_sufficiency_check(
    question_vi: str, candidates: list[CandidateEvidence], max_images: int = 3, use_pruning: bool = True
) -> tuple[QueryPlan, Any, Any, dict[str, Any]]:
    """Run query planning, selection, and CRAG sufficiency check shared by B3 evaluation."""
    plan = plan_vietnamese_query(question_vi)
    sel = select_budgeted_evidence(plan, candidates, max_images=max_images, use_rerank_pruning=use_pruning)
    suff = assess_evidence_sufficiency(plan, sel)
    ground = evaluate_claim_grounding("", [], sel.selected)
    return plan, sel, suff, {"citation_id_valid": ground.citation_id_valid}
