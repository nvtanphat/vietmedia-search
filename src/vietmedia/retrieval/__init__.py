"""Shared retrieval engine and canonical SigLIP encoder exports."""
from .engine import (
    chunked_exact_topk,
    normalize_query_vi,
    sample_uniform_frames,
    unwrap_feature_tensor,
    validate_and_normalize_embeddings,
    validate_unique_ids,
)
from .siglip_runner import SiglipRetrievalEncoder

__all__ = [
    "SiglipRetrievalEncoder",
    "chunked_exact_topk",
    "normalize_query_vi",
    "sample_uniform_frames",
    "unwrap_feature_tensor",
    "validate_and_normalize_embeddings",
    "validate_unique_ids",
]
