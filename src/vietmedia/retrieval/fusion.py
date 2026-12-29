"""Rank-space multimodal fusion across incompatible embedding and lexical spaces."""

from __future__ import annotations

from collections import defaultdict


def resolve_branch_weights(
    active_branches: list[str],
    method: str,
    branch_weights: dict[str, float] | None,
) -> dict[str, float]:
    """Compute effective non-negative branch weights matching fuse_multimodal_rankings."""
    if method == "rrf" or not branch_weights:
        return {b: 1.0 for b in active_branches}
    if method == "weighted_rrf":
        return {b: max(0.0, float(branch_weights.get(b, 1.0))) for b in active_branches}
    # query_adaptive: renormalize positive weights across non-empty branches.
    raw = {b: max(0.0, float(branch_weights.get(b, 1.0))) for b in active_branches}
    total = sum(raw.values())
    if total <= 0.0:
        return {b: 1.0 / max(1, len(active_branches)) for b in active_branches}
    n = float(len(active_branches))
    return {b: (w / total) * n for b, w in raw.items()}


_resolve_weights = resolve_branch_weights


def _accumulate_branch_scores(scores: dict[str, float], ranked: list[str], weight: float, rrf_k: int) -> None:
    if weight <= 0.0:
        return
    seen: set[str] = set()
    rank = 0
    for doc_id in ranked:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        rank += 1
        scores[doc_id] += weight / (rrf_k + rank)


def fuse_multimodal_rankings(
    branch_rankings: dict[str, list[str]],
    *,
    method: str = "rrf",
    branch_weights: dict[str, float] | None = None,
    rrf_k: int = 60,
    top_k: int = 10,
) -> list[tuple[str, float]]:
    """Fuse rankings from heterogeneous modalities strictly in rank space (no raw cosine addition)."""
    if method not in ("rrf", "weighted_rrf", "query_adaptive"):
        raise ValueError(f"Unsupported multimodal fusion method: {method!r}")
    if rrf_k <= 0 or top_k <= 0:
        raise ValueError("rrf_k and top_k must be positive")
    active = [b for b, ranked in branch_rankings.items() if ranked]
    if not active:
        return []
    weights = _resolve_weights(active, method, branch_weights)
    scores: dict[str, float] = defaultdict(float)
    for branch in active:
        _accumulate_branch_scores(scores, branch_rankings[branch], weights[branch], rrf_k)
    ordered = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return [(doc_id, round(score, 6)) for doc_id, score in ordered[:top_k]]
