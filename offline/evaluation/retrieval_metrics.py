"""Reusable, deterministic exact retrieval evaluation metrics (NumPy only)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.vietmedia.retrieval.engine import l2_normalize


def compute_similarity_matrix(queries: np.ndarray, docs: np.ndarray) -> np.ndarray:
    """Compute exact cosine similarity matrix (Q x D) via normalized inner product."""
    q = l2_normalize(queries)
    d = l2_normalize(docs)
    return q @ d.T


def evaluate_rankings(
    sim_matrix: np.ndarray,
    query_ids: list[str],
    doc_ids: list[str],
    qrels: dict[str, set[str]],
    ks: tuple[int, ...] = (1, 5, 10),
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Evaluate exact ranking metrics for grouped ground-truth qrels.

    Returns (summary_metrics, per_query_rows). Never drops queries with empty qrels
    silently: raises ValueError if a query has no ground-truth mapping.
    """
    if sim_matrix.shape != (len(query_ids), len(doc_ids)):
        raise ValueError("sim_matrix shape does not match query_ids/doc_ids")

    max_k = max(ks)
    recall_sums = {k: 0.0 for k in ks}
    hit_sums = {k: 0.0 for k in ks}
    mrr_sum = 0.0
    ap_sum = 0.0
    ndcg_sum = 0.0
    per_query: list[dict[str, Any]] = []

    for qi, qid in enumerate(query_ids):
        rel_set = qrels.get(qid)
        if not rel_set:
            raise ValueError(f"Query {qid!r} has no ground-truth relevance entries")
        scores = sim_matrix[qi]
        # Deterministic tie-breaking via mergesort on negative scores
        order = np.argsort(-scores, kind="mergesort")
        ranked_docs = [doc_ids[di] for di in order]
        ranked_scores = [float(scores[di]) for di in order[:max_k]]

        first_rank = None
        rel_hits = 0
        ap = 0.0
        dcg = 0.0
        for rank_idx, did in enumerate(ranked_docs, start=1):
            if did in rel_set:
                rel_hits += 1
                if first_rank is None:
                    first_rank = rank_idx
                ap += rel_hits / rank_idx
                if rank_idx <= 10:
                    dcg += 1.0 / math.log2(rank_idx + 1)

        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(rel_set), 10) + 1))
        ndcg10 = dcg / idcg if idcg > 0 else 0.0
        ap /= len(rel_set)
        rr = 1.0 / first_rank if first_rank is not None else 0.0

        row: dict[str, Any] = {
            "query_id": qid,
            "first_relevant_rank": first_rank,
            "rr": round(rr, 6),
            "ap": round(ap, 6),
            "ndcg_10": round(ndcg10, 6),
            "top_k_docs": ranked_docs[:max_k],
            "top_k_scores": [round(s, 6) for s in ranked_scores],
            "relevant_docs": sorted(rel_set),
        }
        for k in ks:
            hits_k = sum(1 for did in ranked_docs[:k] if did in rel_set)
            rec_k = hits_k / len(rel_set)
            hit_k = 1.0 if hits_k > 0 else 0.0
            recall_sums[k] += rec_k
            hit_sums[k] += hit_k
            row[f"recall_{k}"] = round(rec_k, 6)
            row[f"hit_{k}"] = round(hit_k, 6)

        mrr_sum += rr
        ap_sum += ap
        ndcg_sum += ndcg10
        per_query.append(row)

    n = len(query_ids)
    summary: dict[str, float] = {
        "num_queries": float(n),
        "num_docs": float(len(doc_ids)),
        "MRR": round(mrr_sum / n, 6),
        "mAP": round(ap_sum / n, 6),
        "nDCG@10": round(ndcg_sum / n, 6),
    }
    for k in ks:
        summary[f"Recall@{k}"] = round(recall_sums[k] / n, 6)
        summary[f"Hit@{k}"] = round(hit_sums[k] / n, 6)
    return summary, per_query
