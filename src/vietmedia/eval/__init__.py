"""Retrieval evaluation utilities for G2 baselines."""
from .retrieval_metrics import (
    aggregate_frame_embeddings,
    compute_similarity_matrix,
    evaluate_rankings,
    l2_normalize,
)

__all__ = [
    "aggregate_frame_embeddings",
    "compute_similarity_matrix",
    "evaluate_rankings",
    "l2_normalize",
]
