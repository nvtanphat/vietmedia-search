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


def _rank_hits(ranked_docs: list[str], rel_set: set[str]) -> tuple[int | None, float, float]:
    first_rank: int | None = None
    rel_hits = 0
    ap = 0.0
    dcg = 0.0
    for rank_idx, did in enumerate(ranked_docs, start=1):
        if did not in rel_set:
            continue
        rel_hits += 1
        first_rank = first_rank or rank_idx
        ap += rel_hits / rank_idx
        if rank_idx <= 10:
            dcg += 1.0 / math.log2(rank_idx + 1)
    return first_rank, ap, dcg


def _score_single_query(
    qid: str, scores: np.ndarray, doc_ids: list[str], rel_set: set[str], ks: tuple[int, ...], max_k: int
) -> dict[str, Any]:
    order = np.argsort(-scores, kind="mergesort")
    ranked_docs = [doc_ids[di] for di in order]
    ranked_scores = [float(scores[di]) for di in order[:max_k]]
    first_rank, ap, dcg = _rank_hits(ranked_docs, rel_set)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(rel_set), 10) + 1))
    row: dict[str, Any] = {
        "query_id": qid,
        "first_relevant_rank": first_rank,
        "rr": round(1.0 / first_rank if first_rank is not None else 0.0, 6),
        "ap": round(ap / len(rel_set), 6),
        "ndcg_10": round(dcg / idcg if idcg > 0 else 0.0, 6),
        "top_k_docs": ranked_docs[:max_k],
        "top_k_scores": [round(s, 6) for s in ranked_scores],
        "relevant_docs": sorted(rel_set),
    }
    for k in ks:
        hits_k = sum(did in rel_set for did in ranked_docs[:k])
        row[f"recall_{k}"] = round(hits_k / len(rel_set), 6)
        row[f"hit_{k}"] = round(1.0 if hits_k > 0 else 0.0, 6)
    return row


def evaluate_rankings(
    sim_matrix: np.ndarray,
    query_ids: list[str],
    doc_ids: list[str],
    qrels: dict[str, set[str]],
    ks: tuple[int, ...] = (1, 5, 10),
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Evaluate exact ranking metrics for grouped ground-truth qrels."""
    if sim_matrix.shape != (len(query_ids), len(doc_ids)):
        raise ValueError("sim_matrix shape does not match query_ids/doc_ids")
    max_k = max(ks)
    per_query: list[dict[str, Any]] = []
    for qi, qid in enumerate(query_ids):
        if not (rel_set := qrels.get(qid)):
            raise ValueError(f"Query {qid!r} has no ground-truth relevance entries")
        per_query.append(_score_single_query(qid, sim_matrix[qi], doc_ids, rel_set, ks, max_k))
    n = len(query_ids)
    summary: dict[str, float] = {
        "num_queries": float(n),
        "num_docs": float(len(doc_ids)),
        "MRR": round(sum(r["rr"] for r in per_query) / n, 6),
        "mAP": round(sum(r["ap"] for r in per_query) / n, 6),
        "nDCG@10": round(sum(r["ndcg_10"] for r in per_query) / n, 6),
    }
    for k in ks:
        summary[f"Recall@{k}"] = round(sum(r[f"recall_{k}"] for r in per_query) / n, 6)
        summary[f"Hit@{k}"] = round(sum(r[f"hit_{k}"] for r in per_query) / n, 6)
    return summary, per_query
