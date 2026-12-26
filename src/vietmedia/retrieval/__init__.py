"""Shared production retrieval engine, SigLIP-2 encoder, BM25, RRF fusion, and routing."""

from .engine import (
    aggregate_frame_embeddings,
    chunked_exact_topk,
    l2_normalize,
    normalize_query_vi,
    sample_uniform_frames,
    sample_uniform_frames_with_timestamps,
    unwrap_feature_tensor,
    validate_and_normalize_embeddings,
    validate_unique_ids,
)
from .hybrid import (
    VietnameseBM25Index,
    deduplicate_by_parent_asset,
    deduplicate_hits_by_parent_asset,
    route_query,
    rrf_fuse_rankings,
    tokenize_vi,
)
from .siglip import RetrievalAdapterError, SiglipRetrievalEncoder

__all__ = [
    "RetrievalAdapterError",
    "SiglipRetrievalEncoder",
    "VietnameseBM25Index",
    "aggregate_frame_embeddings",
    "chunked_exact_topk",
    "deduplicate_by_parent_asset",
    "deduplicate_hits_by_parent_asset",
    "l2_normalize",
    "normalize_query_vi",
    "route_query",
    "rrf_fuse_rankings",
    "sample_uniform_frames",
    "sample_uniform_frames_with_timestamps",
    "tokenize_vi",
    "unwrap_feature_tensor",
    "validate_and_normalize_embeddings",
    "validate_unique_ids",
]
