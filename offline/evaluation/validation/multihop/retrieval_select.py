"""Greedy coverage-aware evidence selection for multi-hop retrieval."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.vietmedia.qa.rag import is_multi_image_query_cue
from src.vietmedia.retrieval.hybrid import VietnameseBM25Index


def _greedy_step(
    remaining: list[str],
    base_rel: dict[str, float],
    per_q_top_docs: list[set[str]],
    subq_indices: list[int],
    embeddings_by_id: dict[str, np.ndarray] | None,
    state: tuple[list[str], list[float], list[str], set[int]],
    cfg: tuple[int, float, float, float, bool, float],
) -> bool:
    from .retrieval import _pick_next_candidate, _prune_candidate_action, _record_kept_doc

    selected_ids, selected_scores, dropped_redundant, covered_qs = state
    t_min, m_ratio, cov_bonus, red_thr, suppress, top1_rel = cfg
    best_doc, best_rel = _pick_next_candidate(remaining, base_rel, per_q_top_docs, subq_indices, covered_qs, cov_bonus)
    if best_doc is None:
        return False
    remaining.remove(best_doc)
    action = _prune_candidate_action(
        best_doc,
        best_rel,
        selected_ids,
        per_q_top_docs,
        subq_indices,
        covered_qs,
        embeddings_by_id,
        target_min=t_min,
        top1_rel=top1_rel,
        margin_ratio=m_ratio,
        redundancy_cosine_threshold=red_thr,
        enable_distractor_suppression=suppress,
    )
    if action == "redundant":
        dropped_redundant.append(best_doc)
    elif action == "keep":
        _record_kept_doc(best_doc, best_rel, subq_indices, per_q_top_docs, selected_ids, selected_scores, covered_qs)
    return True


def _greedy_select_evidence(
    ranked_pool: list[tuple[str, float]],
    base_rel: dict[str, float],
    per_q_top_docs: list[set[str]],
    subq_indices: list[int],
    embeddings_by_id: dict[str, np.ndarray] | None,
    *,
    limits: tuple[int, int, float, float, float, bool],
) -> tuple[list[str], list[float], list[str], set[int]]:
    eff_max, t_min, m_ratio, cov_bonus, red_thr, suppress = limits
    top1_rel = ranked_pool[0][1] if ranked_pool else 0.0
    state: tuple[list[str], list[float], list[str], set[int]] = ([], [], [], set())
    remaining = [d for d, _ in ranked_pool]
    cfg = (t_min, m_ratio, cov_bonus, red_thr, suppress, top1_rel)
    while remaining and len(state[0]) < eff_max:
        if not _greedy_step(remaining, base_rel, per_q_top_docs, subq_indices, embeddings_by_id, state, cfg):
            break
    if not state[0] and ranked_pool:
        state[0].append(ranked_pool[0][0])
        state[1].append(round(ranked_pool[0][1], 6))
    return state


def _build_selection_limits(
    is_multi_cue: bool, pool_len: int, kw: dict[str, Any]
) -> tuple[int, int, float, float, float, bool]:
    budget = int(kw.get("total_pixel_budget", 1_200_000))
    min_px = max(int(kw.get("per_image_min_pixels", 200_704)), 1)
    eff_max = min(int(kw.get("max_images", 4)), max(1, budget // min_px), pool_len)
    t_min = max(1, min(int(kw.get("min_images", 1)), eff_max), min(2, eff_max) if is_multi_cue else 1)
    m_ratio = float(kw.get("multi_margin_ratio", 0.72) if is_multi_cue else kw.get("single_margin_ratio", 0.80))
    cov_bonus = float(kw.get("coverage_bonus", 0.35))
    red_thr = float(kw.get("redundancy_cosine_threshold", 0.96))
    suppress = bool(kw.get("enable_distractor_suppression", True))
    return (eff_max, t_min, m_ratio, cov_bonus, red_thr, suppress)


def retrieve_evidence_aware(
    query_vi: str,
    subqueries: list[str] | None,
    visual_ranked_by_query: dict[str, list[str]],
    bm25_index: VietnameseBM25Index | None,
    **kw: Any,
) -> dict[str, Any]:
    """Multi-subquery hybrid retrieval with greedy coverage selection & sharp-margin pruning."""
    from .retrieval import _score_subqueries

    qs = [q for q in dict.fromkeys(subqueries or [query_vi]) if q.strip()] or [query_vi]
    has_subqs = len(qs) > 1
    is_multi_cue = has_subqs or is_multi_image_query_cue(qs[0])
    top_n = int(kw.get("top_n", 10))
    use_vis, rrf_k, b_topk = bool(kw.get("use_visual", True)), int(kw.get("rrf_k", 60)), int(kw.get("bm25_top_k", 25))
    base_rel, per_q_top_docs = _score_subqueries(
        qs, visual_ranked_by_query, bm25_index, use_visual=use_vis, rrf_k=rrf_k, bm25_top_k=b_topk, top_n=top_n
    )
    ranked_pool = sorted(base_rel.items(), key=lambda x: (-x[1], x[0]))
    limits = _build_selection_limits(is_multi_cue, len(ranked_pool), kw)
    subq_idx = list(range(1, len(qs))) if has_subqs else [0]
    sel_ids, sel_scores, dropped, covered_qs = _greedy_select_evidence(
        ranked_pool, base_rel, per_q_top_docs, subq_idx, kw.get("embeddings_by_id"), limits=limits
    )
    return {
        "ranked": [(d, round(s, 6)) for d, s in ranked_pool[:top_n]],
        "selected_ids": sel_ids,
        "selected_scores": sel_scores,
        "dropped_redundant": dropped,
        "covered_subqueries": sorted(covered_qs),
        "is_multi_cue": is_multi_cue,
        "effective_k": len(sel_ids),
    }
