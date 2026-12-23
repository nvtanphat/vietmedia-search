"""Shared Retrieval and QA evaluation utilities and runners."""

from .qa_eval import (
    aggregate_qa_rows,
    evaluate_qa_with_adapter,
    load_ocr_cache_texts,
    normalize_qa_items,
    score_qa_prediction,
    summarize_qa_predictions,
    write_jsonl,
)
from .retrieval_eval import (
    assert_eval_isolation,
    evaluate_image_retrieval,
    evaluate_video_retrieval,
    extract_unique_captions,
    load_msvd_queries,
    load_openviic_split,
    sha256_file,
    split_msvd_by_url_group,
    write_eval_manifest,
    write_json,
)
from .retrieval_metrics import (
    compute_similarity_matrix,
    evaluate_rankings,
)

__all__ = [
    "aggregate_qa_rows",
    "assert_eval_isolation",
    "compute_similarity_matrix",
    "evaluate_image_retrieval",
    "evaluate_qa_with_adapter",
    "evaluate_rankings",
    "evaluate_video_retrieval",
    "extract_unique_captions",
    "load_msvd_queries",
    "load_ocr_cache_texts",
    "load_openviic_split",
    "normalize_qa_items",
    "score_qa_prediction",
    "sha256_file",
    "split_msvd_by_url_group",
    "summarize_qa_predictions",
    "write_eval_manifest",
    "write_json",
    "write_jsonl",
]
