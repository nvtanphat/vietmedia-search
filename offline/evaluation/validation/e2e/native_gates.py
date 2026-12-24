"""Gate builders for native production E2E validation."""

from __future__ import annotations

from typing import Any

from offline.evaluation.validation.common import THRESHOLDS, gate, latency_stats


def _build_ai_gates(ann_recall10: float, ctx: dict[str, Any]) -> list[dict[str, Any]]:
    n_qa = max(len(ctx["sel_qa"]), 1)
    unmeasured = "Measured in dedicated offline validation suite; not executed inside E2E harness."
    return [
        gate(
            "ann_recall10_vs_exact_live_qdrant",
            ann_recall10 >= THRESHOLDS["ann_recall10_vs_exact_min"],
            ann_recall10,
            THRESHOLDS["ann_recall10_vs_exact_min"],
        ),
        gate(
            "schema_validity",
            ctx["qa_valid"] / n_qa >= THRESHOLDS["schema_valid_min"],
            round(ctx["qa_valid"] / n_qa, 4),
            THRESHOLDS["schema_valid_min"],
        ),
        gate(
            "citation_reference_validity",
            ctx["qa_cite_valid"] / n_qa >= THRESHOLDS["ref_valid_min"],
            round(ctx["qa_cite_valid"] / n_qa, 4),
            THRESHOLDS["ref_valid_min"],
        ),
        gate("viinfo_evidence_recall5", None, None, THRESHOLDS["evidence_recall5_min"], note=unmeasured),
        gate("viinfo_rag_anls", None, None, THRESHOLDS["rag_anls_min"], note=unmeasured),
        gate("selective_answerable_coverage", None, None, THRESHOLDS["answerable_coverage_min"], note=unmeasured),
        gate("selective_verified_neg_refusal", None, None, THRESHOLDS["refusal_acc_min"], note=unmeasured),
    ]


def _build_perf_gates(
    srch_stats: dict[str, Any], qa_c1_stats: dict[str, Any], stress: dict[str, Any], freed_ratio: float, stress_s: float
) -> list[dict[str, Any]]:
    sp95, qp95 = srch_stats["p95_ms"], qa_c1_stats["p95_ms"]
    ssr, pr, mgr = stress["stress_success_rate"], stress["peak_ratio"], stress["mem_growth_ratio"]
    checks = [
        ("search_warm_p95_ms", sp95 <= THRESHOLDS["warm_query_p95_ms_max"], sp95, "warm_query_p95_ms_max"),
        ("qa_c1_p95_ms", qp95 <= THRESHOLDS["qa_c1_p95_ms_max"], qp95, "qa_c1_p95_ms_max"),
        (
            "operating_load_success_rate_c4",
            ssr >= THRESHOLDS["operating_load_success_rate_min"],
            ssr,
            "operating_load_success_rate_min",
        ),
        (
            "sustained_stress_duration_s",
            stress_s >= THRESHOLDS["stress_min_duration_s"],
            stress_s,
            "stress_min_duration_s",
        ),
        ("peak_vram_ratio", pr <= THRESHOLDS["peak_vram_reserved_ratio_max"], pr, "peak_vram_reserved_ratio_max"),
        ("gpu_memory_growth_ratio", mgr <= THRESHOLDS["memory_growth_ratio_max"], mgr, "memory_growth_ratio_max"),
        (
            "shutdown_freed_ratio",
            freed_ratio >= THRESHOLDS["shutdown_freed_ratio_min"],
            freed_ratio,
            "shutdown_freed_ratio_min",
        ),
    ]
    return [gate(name, ok, val, THRESHOLDS[tkey]) for name, ok, val, tkey in checks]


def build_e2e_ai_and_perf_gates(
    ann_recall10: float, ctx: dict[str, Any], stress: dict[str, Any], freed_ratio: float, stress_s: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build AI quality gates, performance gates, and summary metrics for native E2E."""
    srch_stats, qa_c1_stats = latency_stats(ctx["search_warm_ms"]), latency_stats(ctx["qa_c1_ms"])
    ai_gates = _build_ai_gates(ann_recall10, ctx)
    perf_gates = _build_perf_gates(srch_stats, qa_c1_stats, stress, freed_ratio, stress_s)
    perf_metrics = {
        "search_warm_http_ms": srch_stats,
        "qa_c1_http_ms": qa_c1_stats,
        **stress,
        "ann_recall10_vs_exact": ann_recall10,
        "shutdown_freed_ratio": freed_ratio,
    }
    return ai_gates, perf_gates, perf_metrics


def upload_media_batch(
    api: Any,
    hdr_a: dict[str, str],
    ws_a: str,
    items: list[tuple[str, Any, str, str, str]],
    uploaded: list[tuple[str, str, str]],
    jobs: list[tuple[str, str]],
    upload_fn: Any,
) -> dict[str, str]:
    """Upload a batch of media items and record uploaded assets and job IDs."""
    rel_to_aid: dict[str, str] = {}
    for kind, fp, mime, name, rel_key in items:
        aid, jid, _ = upload_fn(api, hdr_a, ws_a, fp, mime, name)
        uploaded.append((kind, aid, rel_key or fp.name))
        jobs.append((aid, jid))
        if rel_key:
            rel_to_aid[rel_key] = aid
    return rel_to_aid
