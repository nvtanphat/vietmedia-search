"""Provider-independent contracts for grounded multimodal QA (v2).

Distinguishes:
- Execution modes: QA-S (supplied-image VQA), QA-C0 (corpus RAG), QA-C1 (grounded RAG)
- Output statuses: answered, insufficient_evidence, refused, invalid_output, generation_error
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from src.vietmedia.grounding import EvidenceItem, GroundingAudit, QAClaim, validate_claims

VALID_QA_MODES = frozenset({"QA-S", "QA-C0", "QA-C1"})
VALID_STATUSES = frozenset({"answered", "insufficient_evidence", "refused", "invalid_output", "generation_error"})
_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass
class QAResponse:
    status: str
    answer_vi: str
    qa_mode: str = "QA-S"
    claims: list[QAClaim] = field(default_factory=list)
    cited_evidence_ids: list[str] = field(default_factory=list)
    invalid_evidence_ids: list[str] = field(default_factory=list)
    grounding_audit: GroundingAudit | None = None
    validation_error: str | None = None
    raw_text: str = ""
    latency_ms: float = 0.0
    mean_logprob: float | None = None


def validate_citations(
    claims: list[QAClaim],
    supplied_evidence: list[EvidenceItem],
) -> tuple[list[str], list[str], bool]:
    """Backwards-compatible helper returning (valid_ids, invalid_ids, all_claims_grounded_by_ref)."""
    audit = validate_claims(claims, supplied_evidence)
    return (
        audit.valid_evidence_ids,
        audit.invalid_evidence_ids,
        (audit.citation_reference_valid and audit.citation_complete),
    )


def parse_structured_qa_output(
    raw_text: str,
    supplied_evidence: list[EvidenceItem],
    latency_ms: float = 0.0,
    qa_mode: str = "QA-S",
    annotated_relevant_sources: set[str] | None = None,
) -> QAResponse:
    """Parse model output into a strictly validated QAResponse.

    Malformed JSON or missing JSON is reported as status='invalid_output',
    never silently reclassified as genuine 'insufficient_evidence'.
    """
    if qa_mode not in VALID_QA_MODES:
        raise ValueError(f"Invalid qa_mode: {qa_mode!r}")

    match = _JSON_BLOCK_RE.search(raw_text)
    if not match:
        return QAResponse(
            status="invalid_output",
            answer_vi="",
            qa_mode=qa_mode,
            validation_error="missing_json_object",
            raw_text=raw_text,
            latency_ms=latency_ms,
        )
    try:
        payload: dict[str, Any] = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        return QAResponse(
            status="invalid_output",
            answer_vi="",
            qa_mode=qa_mode,
            validation_error=f"json_decode_error: {exc.msg}",
            raw_text=raw_text,
            latency_ms=latency_ms,
        )

    if not isinstance(payload, dict):
        return QAResponse(
            status="invalid_output",
            answer_vi="",
            qa_mode=qa_mode,
            validation_error="payload_not_object",
            raw_text=raw_text,
            latency_ms=latency_ms,
        )

    status = str(payload.get("status", "")).strip()
    if status not in ("answered", "insufficient_evidence", "refused"):
        return QAResponse(
            status="invalid_output",
            answer_vi=str(payload.get("answer_vi", "")).strip(),
            qa_mode=qa_mode,
            validation_error=f"invalid_status_enum: {status!r}",
            raw_text=raw_text,
            latency_ms=latency_ms,
        )

    answer_vi = str(payload.get("answer_vi", "")).strip()
    raw_claims = payload.get("claims", [])
    if not isinstance(raw_claims, list):
        return QAResponse(
            status="invalid_output",
            answer_vi=answer_vi,
            qa_mode=qa_mode,
            validation_error="claims_not_list",
            raw_text=raw_text,
            latency_ms=latency_ms,
        )

    claims: list[QAClaim] = []
    for raw_claim in raw_claims:
        if not isinstance(raw_claim, dict):
            continue
        eids = raw_claim.get("evidence_ids", [])
        if not isinstance(eids, list):
            eids = []
        claims.append(
            QAClaim(
                text_vi=str(raw_claim.get("text_vi", "")).strip(),
                evidence_ids=[str(x) for x in eids],
                kind=str(raw_claim.get("kind", "fact")),
                quote=raw_claim.get("quote"),
            )
        )

    audit = validate_claims(claims, supplied_evidence, annotated_relevant_sources=annotated_relevant_sources)
    validation_error: str | None = None
    if status == "answered":
        if not claims:
            status = "invalid_output"
            validation_error = "answered_without_claims"
        elif not audit.citation_reference_valid or not audit.citation_complete:
            status = "invalid_output"
            validation_error = "invalid_or_incomplete_citations"

    return QAResponse(
        status=status,
        answer_vi=answer_vi,
        qa_mode=qa_mode,
        claims=claims,
        cited_evidence_ids=audit.valid_evidence_ids,
        invalid_evidence_ids=audit.invalid_evidence_ids,
        grounding_audit=audit,
        validation_error=validation_error,
        raw_text=raw_text,
        latency_ms=latency_ms,
    )


def build_grounded_qa_prompt(
    question_vi: str, evidence: list[EvidenceItem], prompt_version: str = "vi_grounded_v2"
) -> str:
    """Build a versioned strict Vietnamese grounded QA prompt referencing exact supplied evidence IDs."""
    ev_lines = []
    for item in evidence:
        parts = [f"- {item.evidence_id} (source_image_id={item.source_image_id}, type={item.media_type})"]
        if item.timestamp_ms is not None:
            parts.append(f"t={item.timestamp_ms}ms")
        if item.ocr_text:
            parts.append(f"OCR: {item.ocr_text[:400]}")
        ev_lines.append(" | ".join(parts))
    ev_block = "\n".join(ev_lines) if ev_lines else "(không có bằng chứng)"
    return (
        f"[prompt_version={prompt_version}]\n"
        "Bạn là trợ lý hỏi đáp đa phương thức tiếng Việt. CHỈ trả lời dựa trên hình ảnh và bằng chứng được cung cấp.\n"
        "Trả về DUY NHẤT một JSON object theo schema:\n"
        '{"status": "answered" | "insufficient_evidence", '
        '"answer_vi": "...", '
        '"claims": [{"text_vi": "...", "evidence_ids": ["..."], "kind": "fact", "quote": null}]}\n'
        'Nếu không đủ bằng chứng để trả lời chính xác, đặt status="insufficient_evidence" và claims=[].\n\n'
        f"Bằng chứng hợp lệ:\n{ev_block}\n\n"
        f"Câu hỏi: {question_vi}"
    )


def wrap_direct_answer_as_grounded_response(
    answer_text: str,
    supplied_evidence: list[EvidenceItem],
    qa_mode: str = "QA-S",
    latency_ms: float = 0.0,
    annotated_relevant_sources: set[str] | None = None,
) -> QAResponse:
    """Option C: separate answer generation from structured response assembly.

    Wraps a direct answer from an answer-level SFT model into the canonical QAResponse
    schema without fabricating claim-level semantic grounding. Preserves exact supplied
    evidence provenance and keeps semantic_claim_support_status='unannotated_not_evaluated'.
    """
    raw = str(answer_text or "")
    cleaned = raw.strip()
    if not cleaned:
        audit = validate_claims([], supplied_evidence, annotated_relevant_sources=annotated_relevant_sources)
        return QAResponse(
            status="insufficient_evidence",
            answer_vi="",
            qa_mode=qa_mode,
            claims=[],
            cited_evidence_ids=[],
            invalid_evidence_ids=[],
            grounding_audit=audit,
            validation_error=None,
            raw_text=raw,
            latency_ms=latency_ms,
        )
    if not supplied_evidence:
        audit = validate_claims([], supplied_evidence, annotated_relevant_sources=annotated_relevant_sources)
        return QAResponse(
            status="insufficient_evidence",
            answer_vi="",
            qa_mode=qa_mode,
            claims=[],
            cited_evidence_ids=[],
            invalid_evidence_ids=[],
            grounding_audit=audit,
            validation_error=None,
            raw_text=raw,
            latency_ms=latency_ms,
        )
    ev_ids = [item.evidence_id for item in supplied_evidence]
    claim = QAClaim(
        text_vi=cleaned,
        evidence_ids=ev_ids,
        kind="answer_level_source_scope",
        quote=None,
    )
    audit = validate_claims([claim], supplied_evidence, annotated_relevant_sources=annotated_relevant_sources)
    return QAResponse(
        status="answered",
        answer_vi=cleaned,
        qa_mode=qa_mode,
        claims=[claim],
        cited_evidence_ids=audit.valid_evidence_ids,
        invalid_evidence_ids=audit.invalid_evidence_ids,
        grounding_audit=audit,
        validation_error=None,
        raw_text=raw,
        latency_ms=latency_ms,
    )
