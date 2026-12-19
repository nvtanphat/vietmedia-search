"""Provider-independent contracts for grounded multimodal QA."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

VALID_STATUSES = frozenset({"answered", "insufficient_evidence", "refused"})
_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(frozen=True)
class EvidenceItem:
    evidence_id: str
    source_image_id: str
    width: int | None = None
    height: int | None = None
    ocr_text: str | None = None
    bbox: tuple[float, float, float, float] | None = None  # (x1, y1, x2, y2) normalized or px


@dataclass(frozen=True)
class QAClaim:
    text_vi: str
    evidence_ids: list[str]
    kind: str = "fact"
    quote: str | None = None


@dataclass
class QAResponse:
    status: str
    answer_vi: str
    claims: list[QAClaim] = field(default_factory=list)
    cited_evidence_ids: list[str] = field(default_factory=list)
    invalid_evidence_ids: list[str] = field(default_factory=list)
    raw_text: str = ""
    latency_ms: float = 0.0


def validate_citations(
    claims: list[QAClaim],
    supplied_evidence: list[EvidenceItem],
) -> tuple[list[str], list[str], bool]:
    """Validate every claim's evidence_ids against supplied evidence.

    Returns (valid_unique_ids, invalid_unique_ids, all_claims_grounded).
    """
    allowed = {item.evidence_id for item in supplied_evidence}
    valid_ids: list[str] = []
    invalid_ids: list[str] = []
    all_grounded = True

    for claim in claims:
        if not claim.evidence_ids:
            all_grounded = False
            continue
        for eid in claim.evidence_ids:
            if eid in allowed:
                if eid not in valid_ids:
                    valid_ids.append(eid)
            else:
                all_grounded = False
                if eid not in invalid_ids:
                    invalid_ids.append(eid)
    return valid_ids, invalid_ids, all_grounded


def parse_structured_qa_output(
    raw_text: str,
    supplied_evidence: list[EvidenceItem],
    latency_ms: float = 0.0,
) -> QAResponse:
    """Parse model output into a validated QAResponse without trusting hallucinated citations."""
    match = _JSON_BLOCK_RE.search(raw_text)
    if not match:
        return QAResponse(
            status="insufficient_evidence",
            answer_vi="",
            raw_text=raw_text,
            latency_ms=latency_ms,
        )
    try:
        payload: dict[str, Any] = json.loads(match.group(0))
    except json.JSONDecodeError:
        return QAResponse(
            status="insufficient_evidence",
            answer_vi="",
            raw_text=raw_text,
            latency_ms=latency_ms,
        )

    status = str(payload.get("status", "insufficient_evidence")).strip()
    if status not in VALID_STATUSES:
        status = "insufficient_evidence"

    answer_vi = str(payload.get("answer_vi", "")).strip()
    claims: list[QAClaim] = []
    for raw_claim in payload.get("claims", []):
        if not isinstance(raw_claim, dict):
            continue
        claims.append(
            QAClaim(
                text_vi=str(raw_claim.get("text_vi", "")).strip(),
                evidence_ids=[str(x) for x in raw_claim.get("evidence_ids", [])],
                kind=str(raw_claim.get("kind", "fact")),
                quote=raw_claim.get("quote"),
            )
        )

    valid_ids, invalid_ids, all_grounded = validate_citations(claims, supplied_evidence)
    if status == "answered" and (invalid_ids or (claims and not all_grounded)):
        status = "insufficient_evidence"

    return QAResponse(
        status=status,
        answer_vi=answer_vi,
        claims=claims,
        cited_evidence_ids=valid_ids,
        invalid_evidence_ids=invalid_ids,
        raw_text=raw_text,
        latency_ms=latency_ms,
    )


def build_grounded_qa_prompt(question_vi: str, evidence: list[EvidenceItem]) -> str:
    """Build a strict Vietnamese grounded QA prompt referencing exact supplied evidence IDs."""
    ev_lines = []
    for item in evidence:
        parts = [f"- {item.evidence_id} (source_image_id={item.source_image_id})"]
        if item.ocr_text:
            parts.append(f"OCR: {item.ocr_text[:400]}")
        ev_lines.append(" | ".join(parts))
    ev_block = "\n".join(ev_lines) if ev_lines else "(không có bằng chứng)"
    return (
        "Bạn là trợ lý hỏi đáp đa phương thức tiếng Việt. CHỈ trả lời dựa trên hình ảnh và bằng chứng được cung cấp.\n"
        "Trả về DUY NHẤT một JSON object theo schema:\n"
        '{"status": "answered" | "insufficient_evidence", '
        '"answer_vi": "...", '
        '"claims": [{"text_vi": "...", "evidence_ids": ["..."], "kind": "fact", "quote": null}]}\n'
        "Nếu không đủ bằng chứng để trả lời chính xác, đặt status=\"insufficient_evidence\".\n\n"
        f"Bằng chứng hợp lệ:\n{ev_block}\n\n"
        f"Câu hỏi: {question_vi}"
    )
