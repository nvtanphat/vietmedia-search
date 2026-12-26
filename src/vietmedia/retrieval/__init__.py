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
from .fusion import fuse_multimodal_rankings
from .hybrid import (
    VietnameseBM25Index,
    deduplicate_by_parent_asset,
    deduplicate_hits_by_parent_asset,
    route_query,
    rrf_fuse_rankings,
    tokenize_vi,
)
from .region_search import compose_multimodal_query_vector, rank_global_and_regions
from .router import QueryRoutePlan, route_multimodal_query
from .siglip import RetrievalAdapterError, SiglipRetrievalEncoder
from .temporal import (
    TemporalProposal,
    local_temporal_aggregate,
    retrieve_video_moments,
    search_sequential_events,
    temporal_iou,
    temporal_nms,
)
from .temporal_multiscale import (
    DEFAULT_WINDOW_SCALES_MS,
    compute_oracle_proposal_recall,
    fuse_temporal_modalities,
    generate_multiscale_windows,
    normalize_branch_scores,
    pool_window_scores,
    refine_proposal_boundaries,
    retrieve_multiscale_moments,
    soft_temporal_nms,
)

__all__ = [
    "DEFAULT_WINDOW_SCALES_MS",
    "QueryRoutePlan",
    "RetrievalAdapterError",
    "SiglipRetrievalEncoder",
    "TemporalProposal",
    "VietnameseBM25Index",
    "aggregate_frame_embeddings",
    "chunked_exact_topk",
    "compose_multimodal_query_vector",
    "compute_oracle_proposal_recall",
    "deduplicate_by_parent_asset",
    "deduplicate_hits_by_parent_asset",
    "fuse_multimodal_rankings",
    "fuse_temporal_modalities",
    "generate_multiscale_windows",
    "l2_normalize",
    "local_temporal_aggregate",
    "normalize_branch_scores",
    "normalize_query_vi",
    "pool_window_scores",
    "rank_global_and_regions",
    "refine_proposal_boundaries",
    "retrieve_multiscale_moments",
    "retrieve_video_moments",
    "route_multimodal_query",
    "route_query",
    "rrf_fuse_rankings",
    "sample_uniform_frames",
    "sample_uniform_frames_with_timestamps",
    "search_sequential_events",
    "soft_temporal_nms",
    "temporal_iou",
    "temporal_nms",
    "tokenize_vi",
    "unwrap_feature_tensor",
    "validate_and_normalize_embeddings",
    "validate_unique_ids",
]
