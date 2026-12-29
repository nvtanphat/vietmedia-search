"""Strict citation-reference and grounding validation contracts.

Explicitly separates:
- citation_reference_validity: Do cited evidence IDs exist in supplied evidence?
- citation_completeness: Does every factual claim carry >= 1 evidence ID?
- source_correctness: Do cited source IDs match independently annotated relevant sources?
- semantic_claim_support: Reported as NOT EVALUATED unless reliable claim-level labels exist.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_CLAUSE_SPLIT_RE = re.compile(r"[\n|;]+|(?<=\D)\.(?=\s)|(?<=\d)\.(?=\s)")
_QTY_RE = re.compile(
    r"(?<![\w])([-+]?\d{1,3}(?:\.\d{3})+(?:,\d+)?|[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[-+]?\d+(?:[.,]\d+)?)"
    r"(?:\s*(%|nghìn|ngàn|triệu|tỷ|tỉ))?(?![\w])",
    re.IGNORECASE,
)
_UNIT_SCALES = {
    "%": ("percent", 1.0),
    "nghìn": ("mag", 1e3),
    "ngàn": ("mag", 1e3),
    "triệu": ("mag", 1e6),
    "tỷ": ("mag", 1e9),
    "tỉ": ("mag", 1e9),
}
_ARITH_RE = re.compile(
    r"\b(?:tổng\s+(?:cộng|số|là|mức|=|:|\d+)|cộng\s+lại|chênh\s+lệch|hiệu\s+số|trung\s+bình|tbc|sum|total|difference|average|mean)\b",
    re.IGNORECASE,
)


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


def _is_thousands_grouped(raw: str, sep: str) -> bool:
    if raw.count(sep) > 1:
        return True
    if raw.count(sep) != 1:
        return False
    int_part, frac_part = raw.split(sep, 1)
    # Leading "0" (e.g. 0,125 or 0.125) is a decimal fraction, never a thousands group.
    clean_int = int_part.lstrip("+-")
    return len(frac_part) == 3 and 1 <= len(clean_int) <= 3 and clean_int != "0"


def _normalize_numeric_raw(raw: str) -> str:
    if "." in raw and "," in raw:
        return raw.replace(".", "").replace(",", ".") if raw.rfind(",") > raw.rfind(".") else raw.replace(",", "")
    if _is_thousands_grouped(raw, "."):
        return raw.replace(".", "")
    if _is_thousands_grouped(raw, ","):
        return raw.replace(",", "")
    return raw.replace(",", ".")


def parse_quantities(text: str) -> list[tuple[float, str, float]]:
    """Return (scaled_value, unit_group, raw_value) preserving thousands grouping and VI scales."""
    out: list[tuple[float, str, float]] = []
    for raw, unit in _QTY_RE.findall(str(text or "")):
        try:
            rv = float(_normalize_numeric_raw(raw))
        except ValueError:
            continue
        grp, scale = _UNIT_SCALES.get(unit.lower(), ("scalar", 1.0))
        out.append((rv * scale, grp, rv))
    return out


def parse_numeric_values(text: str) -> list[float]:
    """Parse Vietnamese/English numeric literals preserving thousands grouping (e.g. 1.234.567)."""
    return [rv for _sv, _grp, rv in parse_quantities(text)]


def _is_year(q: tuple[float, str, float]) -> bool:
    return q[1] == "scalar" and q[2].is_integer() and 1900 <= q[2] <= 2100


def _clause_year_vals(clause: str) -> tuple[int, list[tuple[float, str, float]]] | None:
    qs = parse_quantities(clause)
    yrs = {int(q[2]) for q in qs if _is_year(q)}
    vals = [q for q in qs if not _is_year(q)]
    return (next(iter(yrs)), vals) if len(yrs) == 1 and vals else None


def _year_value_map(texts: list[str]) -> dict[int, list[tuple[float, str, float]]]:
    ymap: dict[int, list[tuple[float, str, float]]] = {}
    for txt in texts:
        for cl in _CLAUSE_SPLIT_RE.split(str(txt or "")):
            if pair := _clause_year_vals(cl):
                ymap.setdefault(pair[0], []).extend(pair[1])
    return ymap


def _qty_matches(cand: tuple[float, str, float], ref: tuple[float, str, float]) -> bool:
    if cand[1] == ref[1]:
        return abs(cand[0] - ref[0]) <= max(1e-6, abs(ref[0]) * 1e-6)
    return cand[1] == "scalar" and abs(cand[2] - ref[2]) <= 1e-6


def _derived_unit_pool(ev_qs: list[tuple[float, str, float]]) -> list[tuple[float, str, float]]:
    by_grp: dict[str, list[float]] = {}
    for sv, grp, _rv in ev_qs:
        if not (grp == "scalar" and sv.is_integer() and 1900 <= sv <= 2100):
            by_grp.setdefault(grp, []).append(sv)
    out: list[tuple[float, str, float]] = []
    for grp, vals in by_grp.items():
        if len(vals) < 2:
            continue
        derived = {sum(vals), sum(vals) / len(vals)}
        for i, a in enumerate(vals[:16]):
            for b in vals[i + 1 : 16]:
                derived.update((a + b, abs(a - b), (a + b) / 2.0))
        out.extend((v, grp, v) for v in derived)
    return out


def _year_conflict(answer_vi: str, evidence_texts: list[str]) -> bool:
    ev_ymap = _year_value_map(evidence_texts)
    for y, qs in _year_value_map([answer_vi]).items():
        if (refs := ev_ymap.get(y)) and any(not any(_qty_matches(q, r) for r in refs) for q in qs):
            return True
    return False


def has_numeric_conflict(answer_vi: str, evidence_texts: list[str], *, question_vi: str = "") -> bool:
    """Deterministic unit/year-aware numeric consistency check (NOT neural semantic entailment)."""
    ev_qs = [q for t in evidence_texts for q in parse_quantities(t)]
    if not ev_qs:
        return False
    if _year_conflict(answer_vi, evidence_texts):
        return True
    pool = list(ev_qs)
    if _ARITH_RE.search(f"{question_vi} {answer_vi}"):
        pool.extend(_derived_unit_pool(ev_qs))
    q_qs = parse_quantities(question_vi)
    return any(
        not any(_qty_matches(a, r) for r in pool)
        for a in parse_quantities(answer_vi)
        if not any(_qty_matches(a, q) for q in q_qs)
    )
