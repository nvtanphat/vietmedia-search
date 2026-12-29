"""Timing accumulator, citation filtering, and response payload builders for grounded QA."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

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
    """Validate citations on answered output and build final QA response payload."""
    val_err = resp.validation_error
    citations = filter_valid_citations(resp.cited_evidence_ids, citation_meta) if out_status == "answered" else []
    schema_valid = val_err is None
    if out_status == "answered" and not citations:
        out_status, out_answer, schema_valid, val_err = (
            "invalid_output",
            "",
            False,
            val_err or "missing_valid_citations",
        )
    return build_qa_payload(
        request_id=request_id,
        out_status=out_status,
        qa_mode=qa_mode,
        answer_vi=out_answer,
        citations=citations,
        schema_valid=schema_valid,
        validation_error=val_err,
        model_version=model_version,
        adapter_sha256=adapter_sha,
        timings=timings,
        numeric_consistency_status=str(getattr(resp, "numeric_consistency_status", "not_evaluated")),
    )
