"""Strict citation-reference and grounding validation contracts.

Explicitly separates:
- citation_reference_validity: Do cited evidence IDs exist in supplied evidence?
- citation_completeness: Does every factual claim carry >= 1 evidence ID?
- source_correctness: Do cited source IDs match independently annotated relevant sources?
- semantic_claim_support: Reported as NOT EVALUATED unless reliable claim-level labels exist.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.vietmedia.numeric_grounding import (
    assess_numeric_consistency,
    has_numeric_conflict,
    parse_numeric_values,
    parse_quantities,
)

__all__ = [
    "EvidenceCandidate",
    "EvidenceItem",
    "GroundingAudit",
    "QAClaim",
    "assess_numeric_consistency",
    "has_numeric_conflict",
    "parse_numeric_values",
    "parse_quantities",
    "validate_claims",
]


@dataclass(frozen=True)
class EvidenceItem:
    evidence_id: str
    source_image_id: str
    media_type: str = "image"  # image|image_region|video_keyframe|video_shot|audio_chunk|ocr_span
    width: int | None = None
    height: int | None = None
    timestamp_ms: int | None = None
    end_timestamp_ms: int | None = None
    ocr_text: str | None = None
    asr_text: str | None = None
    audio_events: tuple[str, ...] = ()
    bbox: tuple[float, float, float, float] | None = None
    segment_id: str | None = None
    unit_key: str | None = None
    asset_version_id: str | None = None
    is_untrusted_text: bool = True


@dataclass(frozen=True)
class EvidenceCandidate:
    """Immutable scored retrieval candidate binding ID, source, score, rank, and modality.

    Prevents positional score misalignment when comparing or fusing ranking strategies.
    """

    evidence_id: str
    source_id: str
    score: float
    rank: int
    modality: str  # global_visual|ocr_bm25|region_visual|video_moment|asr_bm25|audio_clap|rrf_hybrid|rerank
    parent_id: str | None = None
    region_id: str | None = None
    segment_id: str | None = None
    start_ms: int | None = None
    end_ms: int | None = None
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


def _claim_quote_verified(claim: QAClaim, ev_by_id: dict[str, EvidenceItem]) -> bool:
    q_norm = " ".join((claim.quote or "").lower().split())
    for eid in claim.evidence_ids:
        item = ev_by_id.get(eid)
        if item and item.ocr_text and q_norm in " ".join(item.ocr_text.lower().split()):
            return True
    return False


def _audit_claim_citations(
    idx: int,
    claim: QAClaim,
    ev_by_id: dict[str, EvidenceItem],
    valid_ids: list[str],
    invalid_ids: list[str],
    cited_sources: list[str],
    issues: list[str],
) -> None:
    for eid in claim.evidence_ids:
        if eid not in ev_by_id:
            if eid not in invalid_ids:
                invalid_ids.append(eid)
            issues.append(f"claim[{idx}]: fabricated/unknown evidence_id={eid!r}")
            continue
        if eid not in valid_ids:
            valid_ids.append(eid)
        src = ev_by_id[eid].source_image_id
        if src not in cited_sources:
            cited_sources.append(src)


def _source_correctness(cited_sources: list[str], annotated_relevant_sources: set[str] | None) -> bool | None:
    if annotated_relevant_sources is None:
        return None
    return bool(cited_sources) and all(s in annotated_relevant_sources for s in cited_sources)


def validate_claims(
    claims: list[QAClaim], supplied_evidence: list[EvidenceItem], annotated_relevant_sources: set[str] | None = None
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
        _audit_claim_citations(idx, claim, ev_by_id, valid_ids, invalid_ids, cited_sources, issues)
        if claim.quote and _claim_quote_verified(claim, ev_by_id):
            quote_verified += 1
        elif claim.quote:
            issues.append(f"claim[{idx}]: quote not found in cited OCR text")
    return GroundingAudit(
        valid_evidence_ids=valid_ids,
        invalid_evidence_ids=invalid_ids,
        cited_source_ids=cited_sources,
        citation_reference_valid=not invalid_ids and (bool(valid_ids) or not claims),
        citation_complete=citation_complete,
        source_correct=_source_correctness(cited_sources, annotated_relevant_sources),
        quote_verified_claims=quote_verified,
        semantic_claim_support_status="unannotated_not_evaluated",
        issues=issues,
    )
