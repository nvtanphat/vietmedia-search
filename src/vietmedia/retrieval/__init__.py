"""Shared retrieval engine, SigLIP encoder, BM25, RRF fusion, and query routing exports."""
from .engine import (
    aggregate_frame_embeddings,
    chunked_exact_topk,
    extract_unique_captions,
    l2_normalize,
    normalize_query_vi,
    sample_uniform_frames,
    sample_uniform_frames_with_timestamps,
    split_msvd_by_url_group,
    unwrap_feature_tensor,
    validate_and_normalize_embeddings,
    validate_unique_ids,
)
from .hybrid import (
    VietnameseBM25Index,
    deduplicate_by_parent_asset,
    route_query,
    rrf_fuse_rankings,
    tokenize_vi,
)
from .losses import (
    build_positive_mask,
    multi_positive_sigmoid_loss,
    sigrot_unbalanced_ot_loss,
)
from .siglip_runner import RetrievalAdapterError, SiglipRetrievalEncoder
from .temporal import build_temporal_attention_pool

__all__ = [
    "RetrievalAdapterError",
    "SiglipRetrievalEncoder",
    "VietnameseBM25Index",
    "aggregate_frame_embeddings",
    "build_positive_mask",
    "build_temporal_attention_pool",
    "chunked_exact_topk",
    "deduplicate_by_parent_asset",
    "extract_unique_captions",
    "l2_normalize",
    "multi_positive_sigmoid_loss",
    "normalize_query_vi",
    "route_query",
    "rrf_fuse_rankings",
    "sample_uniform_frames",
    "sample_uniform_frames_with_timestamps",
    "sigrot_unbalanced_ot_loss",
    "split_msvd_by_url_group",
    "tokenize_vi",
    "unwrap_feature_tensor",
    "validate_and_normalize_embeddings",
    "validate_unique_ids",
]
