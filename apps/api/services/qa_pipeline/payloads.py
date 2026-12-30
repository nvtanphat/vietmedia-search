"""Timing accumulator, citation filtering, and response payload builders for grounded QA."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

UNANNOTATED_STATUS = "unannotated_not_evaluated"


@dataclass
class QATimings:
    """Per-stage wall-clock latency accumulator for grounded QA responses."""

    started_at: float
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    media_load_ms: float = 0.0
    qa_inference_ms: float = 0.0
    selective_verify_ms: float = 0.0
    queue_wait_ms: float = 0.0
    model_load_ms: float = 0.0

    def record_retrieval(self, started: float, measured: dict[str, float]) -> None:
        self.queue_wait_ms = measured.get("queue_wait_ms", 0.0)
        self.model_load_ms = measured.get("model_load_ms", 0.0)
        self.rerank_ms = measured.get("rerank_ms", 0.0)
        elapsed = (time.perf_counter() - started) * 1000
        self.retrieval_ms = max(0.0, elapsed - self.queue_wait_ms - self.model_load_ms - self.rerank_ms)

    def as_breakdown(self) -> tuple[float, dict[str, float]]:
        wall_ms = (time.perf_counter() - self.started_at) * 1000
        stages = self.retrieval_ms + self.media_load_ms + self.qa_inference_ms + self.selective_verify_ms
        total_ms = round(max(wall_ms, stages + self.rerank_ms + self.model_load_ms + self.queue_wait_ms), 2)
        return total_ms, {
            "retrieval_ms": round(self.retrieval_ms, 2),
            "rerank_ms": round(self.rerank_ms, 2),
            "media_load_ms": round(self.media_load_ms, 2),
            "qa_inference_ms": round(self.qa_inference_ms, 2),
            "selective_verify_ms": round(self.selective_verify_ms, 2),
            "queue_wait_ms": round(self.queue_wait_ms, 2),
            "model_load_ms": round(self.model_load_ms, 2),
            "total_ms": total_ms,
        }


def build_qa_payload(
    *,
    request_id: str,
    out_status: str,
    qa_mode: str,
    answer_vi: str,
    citations: list[dict[str, Any]],
    schema_valid: bool,
    validation_error: str | None,
    model_version: str,
    adapter_sha256: str | None,
    timings: QATimings,
    numeric_consistency_status: str = "not_evaluated",
) -> dict[str, Any]:
    """Serialize a grounded QA response dictionary matching the API schema."""
    total_ms, breakdown = timings.as_breakdown()
    return {
        "request_id": request_id,
        "status": out_status,
        "qa_mode": qa_mode,
        "answer_vi": answer_vi,
        "citations": citations,
        "schema_valid": schema_valid,
        "validation_error": validation_error,
        "numeric_consistency_status": numeric_consistency_status,
        "semantic_claim_support_status": UNANNOTATED_STATUS,
        "model_version": model_version,
        "adapter_sha256": adapter_sha256,
        "latency_ms": total_ms,
        "latency_breakdown_ms": breakdown,
    }


def filter_valid_citations(cited_ids: list[str], citation_meta: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only citations actually referenced by model output AND present in supplied evidence."""
    citations: list[dict[str, Any]] = []
    seen: set[str] = set()
    for cid in cited_ids:
        if cid in citation_meta and cid not in seen:
            citations.append({"evidence_id": cid, **citation_meta[cid]})
            seen.add(cid)
    return citations


def build_insufficient_qa_payload(
    request_id: str, qa_mode: str, answer_vi: str, model_version: str, adapter_sha: str | None, timings: QATimings
) -> dict[str, Any]:
    """Build canonical insufficient-evidence response payload."""
    return build_qa_payload(
        request_id=request_id,
        out_status="insufficient_evidence",
        qa_mode=qa_mode,
        answer_vi=answer_vi,
        citations=[],
        schema_valid=True,
        validation_error=None,
        model_version=model_version,
        adapter_sha256=adapter_sha,
        timings=timings,
    )


def _enforce_status_contract(
    out_status: str, out_answer: str, citations: list[dict[str, Any]], val_err: str | None
) -> tuple[str, str, list[dict[str, Any]], bool, str | None]:
    if out_status == "answered" and not citations:
        return "invalid_output", "", [], False, val_err or "missing_valid_citations"
    if out_status in ("invalid_output", "generation_error"):
        # Never expose rejected model output or raw runtime exception text as answer_vi.
        return out_status, "", [], (val_err is None and out_status != "invalid_output"), val_err
    return out_status, out_answer, citations, val_err is None, val_err


def finalize_qa_payload(
    request_id: str,
    qa_mode: str,
    resp: Any,
    citation_meta: dict[str, dict[str, Any]],
    out_status: str,
    out_answer: str,
    model_version: str,
    adapter_sha: str | None,
    timings: QATimings,
) -> dict[str, Any]:
    """Validate citations on answered output and prevent non-answer statuses from leaking answer text."""
    raw_cites = filter_valid_citations(resp.cited_evidence_ids, citation_meta) if out_status == "answered" else []
    status, answer, citations, schema_valid, val_err = _enforce_status_contract(
        out_status, out_answer, raw_cites, resp.validation_error
    )
    return build_qa_payload(
        request_id=request_id,
        out_status=status,
        qa_mode=qa_mode,
        answer_vi=answer,
        citations=citations,
        schema_valid=schema_valid,
        validation_error=val_err,
        model_version=model_version,
        adapter_sha256=adapter_sha,
        timings=timings,
        numeric_consistency_status=str(getattr(resp, "numeric_consistency_status", "not_evaluated")),
    )


def resolve_qa_policy_and_model(
    runtime: Any, top_k: int | None, ret_cfg_cls: Any, sel_cfg_cls: Any
) -> tuple[Any, Any, int, str, str | None]:
    """Resolve QA retrieval/selective policy configs and model version identifiers."""
    rp = runtime.runtime_policy
    ret_cfg = rp.retrieval if rp is not None else ret_cfg_cls(mode="hybrid", selection_policy="fixed_top_k")
    sel_cfg = rp.selective if rp is not None else sel_cfg_cls()
    eff_top_k = max(1, min(int(top_k if top_k is not None else ret_cfg.top_k), 4))
    eff_qa = runtime.effective_qa_config
    model_version = f"{eff_qa.model_id}@{eff_qa.model_revision[:8]}"
    adapter_sha = eff_qa.adapter.sha256 if eff_qa.adapter else None
    return ret_cfg, sel_cfg, eff_top_k, model_version, adapter_sha


def apply_selective_gate(
    runtime: Any,
    question_vi: str,
    resp: Any,
    images: list[Any],
    evidence: list[Any],
    retrieval_signals: dict[str, float],
    timings: QATimings,
    low_conf_msg: str,
) -> tuple[str, str]:
    """Run selective answering gate if enabled and return final (status, answer)."""
    t_ver0 = time.perf_counter()
    try:
        sel_res = runtime.evaluate_selective_gate(
            question_vi=question_vi,
            candidate_answer=resp.answer_vi,
            images=images,
            ocr_snippets=[e.ocr_text for e in evidence if (e.ocr_text or "").strip()][:8],
            retrieval_signals=retrieval_signals,
            mean_logprob=resp.mean_logprob,
        )
    except ValueError as exc:
        if "missing_selective_feature" in str(exc):
            logger.warning("selective_missing_feature_refusal err=%s", exc)
            return "insufficient_evidence", low_conf_msg
        raise
    timings.selective_verify_ms = max(
        (time.perf_counter() - t_ver0) * 1000.0, float(sel_res.get("verify_latency_ms") or 0.0)
    )
    if sel_res.get("enabled") and not sel_res.get("should_answer", True):
        return "insufficient_evidence", low_conf_msg
    return resp.status, resp.answer_vi


def build_rag_meta(
    plan: Any,
    pool_size: int,
    selected_count: int,
    rk_meta: dict[str, Any],
    fb: str | None,
    suff: Any,
    dropped: int,
    rerank_top1: float | None = None,
) -> dict[str, Any]:
    """Build canonical RAG diagnostics dictionary including sufficiency status and missing facets."""
    return {
        "intent": plan.intent,
        "expected_min_sources": plan.expected_min_sources,
        "candidate_pool_size": pool_size,
        "selected_count": selected_count,
        "rerank_used": bool(rk_meta.get("rerank_used")),
        "rerank_top1": round(float(rerank_top1), 6) if rerank_top1 is not None else None,
        "rerank_fallback_reason": fb,
        "rerank_latency_ms": float(rk_meta.get("latency_ms") or 0.0),
        "sufficiency_status": suff.status,
        "sufficiency_reason": suff.reason,
        "missing_facets": list(getattr(suff, "missing_facets", ())),
        "dropped_low_score": dropped,
    }
