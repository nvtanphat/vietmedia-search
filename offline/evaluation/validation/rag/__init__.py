"""Canonical RAG parity, evidence-selection optimization, and regression package."""

from .ablation import run_rag_ablation_suite
from .candidates import (
    _evaluate_candidate_rankings,
    build_or_load_ocr_cache,
    classify_rag_error,
    enrich_answer_sources_from_raw,
    make_candidates_from_scores,
    select_candidates_by_policy,
)
from .regression import run_rag_regression_suite

__all__ = [
    "_evaluate_candidate_rankings",
    "build_or_load_ocr_cache",
    "classify_rag_error",
    "enrich_answer_sources_from_raw",
    "make_candidates_from_scores",
    "run_rag_ablation_suite",
    "run_rag_regression_suite",
    "select_candidates_by_policy",
]
