"""Strict citation-reference and grounding validation contracts.

Explicitly separates:
- citation_reference_validity: Do cited evidence IDs exist in supplied evidence?
- citation_completeness: Does every factual claim carry >= 1 evidence ID?
- source_correctness: Do cited source IDs match independently annotated relevant sources?
- semantic_claim_support: Reported as NOT EVALUATED unless reliable claim-level labels exist.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EvidenceItem:
    evidence_id: str
    source_image_id: str
    media_type: str = "image"  # "image" | "video_keyframe" | "ocr_span" | "image_region"
    width: int | None = None
    height: int | None = None
    timestamp_ms: int | None = None
    ocr_text: str | None = None
    bbox: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class EvidenceCandidate:
    """Immutable scored retrieval candidate binding ID, source, score, rank, and modality.

    Prevents positional score misalignment when comparing or fusing ranking strategies.
    """

    evidence_id: str
    source_id: str
    score: float
    rank: int
    modality: str  # "global_visual" | "ocr_bm25" | "region_visual" | "rrf_hybrid" | "adaptive_fusion" | "rerank"
    parent_id: str | None = None
    region_id: str | None = None
    bbox_norm: tuple[float, float, float, float] | None = None
    content_hash: str | None = None
    text_snippet: str = ""
    text_density: float = 0.0


@dataclass(frozen=True)
class QAClaim:
    text_vi: str
    evidence_ids: list[str]
    kind: str = "fact"
    quote: str | None = None


@dataclass(frozen=True)
class GroundingAudit:
    valid_evidence_ids: list[str]
    invalid_evidence_ids: list[str]
    cited_source_ids: list[str]
    citation_reference_valid: bool
    citation_complete: bool
    source_correct: bool | None  # None when no independent source annotation exists
    quote_verified_claims: int
    semantic_claim_support_status: str = "unannotated_not_evaluated"
    issues: list[str] = field(default_factory=list)


def validate_claims(
    claims: list[QAClaim],
    supplied_evidence: list[EvidenceItem],
    annotated_relevant_sources: set[str] | None = None,
) -> GroundingAudit:
    """Validate claims independently against supplied evidence without conflating ID membership with truth."""
    ev_by_id = {item.evidence_id: item for item in supplied_evidence}
    valid_ids: list[str] = []
    invalid_ids: list[str] = []
    cited_sources: list[str] = []
    issues: list[str] = []
    citation_complete = True
    quote_verified = 0

    for idx, claim in enumerate(claims):
        if not claim.evidence_ids:
            citation_complete = False
            issues.append(f"claim[{idx}]: missing evidence_ids")
            continue
        for eid in claim.evidence_ids:
            if eid in ev_by_id:
                if eid not in valid_ids:
                    valid_ids.append(eid)
                src = ev_by_id[eid].source_image_id
                if src not in cited_sources:
                    cited_sources.append(src)
            else:
                if eid not in invalid_ids:
                    invalid_ids.append(eid)
                issues.append(f"claim[{idx}]: fabricated/unknown evidence_id={eid!r}")
        if claim.quote:
            q_norm = " ".join(claim.quote.lower().split())
            matched = any(
                eid in ev_by_id
                and ev_by_id[eid].ocr_text
                and q_norm in " ".join((ev_by_id[eid].ocr_text or "").lower().split())
                for eid in claim.evidence_ids
            )
            if matched:
                quote_verified += 1
            else:
                issues.append(f"claim[{idx}]: quote not found in cited OCR text")

    ref_valid = len(invalid_ids) == 0 and (len(valid_ids) > 0 if claims else True)
    source_correct: bool | None = None
    if annotated_relevant_sources is not None:
        source_correct = bool(cited_sources) and all(s in annotated_relevant_sources for s in cited_sources)

    return GroundingAudit(
        valid_evidence_ids=valid_ids,
        invalid_evidence_ids=invalid_ids,
        cited_source_ids=cited_sources,
        citation_reference_valid=ref_valid,
        citation_complete=citation_complete,
        source_correct=source_correct,
        quote_verified_claims=quote_verified,
        semantic_claim_support_status="unannotated_not_evaluated",
        issues=issues,
    )
