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
    route_query,
    rrf_fuse_rankings,
    tokenize_vi,
)
from .hierarchical import (
    RegionRecord,
    aggregate_region_candidates_to_parents,
    build_ocr_aware_regions,
    compute_query_adaptive_weights,
    fuse_evidence_candidates_rrf,
    hierarchical_retrieve,
    make_candidates_from_scores,
    select_evidence_mmr,
)
from .siglip import RetrievalAdapterError, SiglipRetrievalEncoder

__all__ = [
    "RegionRecord",
    "RetrievalAdapterError",
    "SiglipRetrievalEncoder",
    "VietnameseBM25Index",
    "aggregate_frame_embeddings",
    "aggregate_region_candidates_to_parents",
    "build_ocr_aware_regions",
    "chunked_exact_topk",
    "compute_query_adaptive_weights",
    "deduplicate_by_parent_asset",
    "fuse_evidence_candidates_rrf",
    "hierarchical_retrieve",
    "l2_normalize",
    "make_candidates_from_scores",
    "normalize_query_vi",
    "route_query",
    "rrf_fuse_rankings",
    "sample_uniform_frames",
    "sample_uniform_frames_with_timestamps",
    "select_evidence_mmr",
    "tokenize_vi",
    "unwrap_feature_tensor",
    "validate_and_normalize_embeddings",
    "validate_unique_ids",
]
