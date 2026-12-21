"""Shared Retrieval and QA evaluation utilities and runners."""
from .qa_eval import (
    aggregate_qa_rows,
    evaluate_qa_with_adapter,
    normalize_qa_items,
    score_qa_prediction,
    summarize_qa_predictions,
    write_jsonl,
)
from .retrieval_eval import (
    evaluate_image_retrieval,
    evaluate_video_retrieval,
    load_msvd_queries,
    load_openviic_split,
    sha256_file,
    write_eval_manifest,
    write_json,
)
from .retrieval_metrics import (
    aggregate_frame_embeddings,
    compute_similarity_matrix,
    evaluate_rankings,
    l2_normalize,
)

__all__ = [
    "aggregate_frame_embeddings",
    "aggregate_qa_rows",
    "compute_similarity_matrix",
    "evaluate_image_retrieval",
    "evaluate_qa_with_adapter",
    "evaluate_rankings",
    "evaluate_video_retrieval",
    "l2_normalize",
    "load_msvd_queries",
    "load_openviic_split",
    "normalize_qa_items",
    "score_qa_prediction",
    "sha256_file",
    "summarize_qa_predictions",
    "write_eval_manifest",
    "write_json",
    "write_jsonl",
]
