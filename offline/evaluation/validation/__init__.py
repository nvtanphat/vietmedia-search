"""Shared modular production AI validation suite (reuses production runtime & canonical evaluators)."""

from .common import (
    G4_REF,
    THRESHOLDS,
    aggregate_gate_status,
    build_connected_component_splits,
    check_adapter_corruption_guards,
    check_invalid_inputs,
    check_runtime_isolation,
    compute_paired_bootstrap_ci,
    find_input_file,
    gate,
    latency_stats,
    sha256_file,
    write_validation_bundle,
)
from .counterfactual import attribute_counterfactual_gaps, run_ocr_backend_benchmark, summarize_ocr_quality
from .parity import run_e0_vs_e2_parity_suite
from .profiling import compute_independent_sustainable_rps, run_request_cost_profiling, run_single_gpu_memory_profile
from .rag import (
    build_or_load_ocr_cache,
    classify_rag_error,
    enrich_answer_sources_from_raw,
    run_rag_ablation_suite,
    run_rag_regression_suite,
    select_candidates_by_policy,
)
from .retrieval import run_full_retrieval
from .stress import (
    run_scheduler_comparison,
    run_sustained_stress,
)
from .stress_controls import (
    build_seeded_arrival_trace,
    check_failure_and_cancel_controls,
    compute_overload_metrics,
)

__all__ = [
    "G4_REF",
    "THRESHOLDS",
    "aggregate_gate_status",
    "attribute_counterfactual_gaps",
    "build_connected_component_splits",
    "build_or_load_ocr_cache",
    "build_seeded_arrival_trace",
    "check_adapter_corruption_guards",
    "check_failure_and_cancel_controls",
    "check_invalid_inputs",
    "check_runtime_isolation",
    "classify_rag_error",
    "compute_independent_sustainable_rps",
    "compute_overload_metrics",
    "compute_paired_bootstrap_ci",
    "enrich_answer_sources_from_raw",
    "find_input_file",
    "gate",
    "latency_stats",
    "run_e0_vs_e2_parity_suite",
    "run_full_retrieval",
    "run_ocr_backend_benchmark",
    "run_rag_ablation_suite",
    "run_rag_regression_suite",
    "run_request_cost_profiling",
    "run_scheduler_comparison",
    "run_single_gpu_memory_profile",
    "run_sustained_stress",
    "select_candidates_by_policy",
    "sha256_file",
    "summarize_ocr_quality",
    "write_validation_bundle",
]
