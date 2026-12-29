"""Bounded Adaptive/Corrective RAG state machine, claim grounding, and safe arithmetic."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from src.vietmedia.qa.context_selector import CandidateEvidence, SelectionResult
from src.vietmedia.qa.grounding_context import has_numeric_conflict, parse_numeric_values
from src.vietmedia.qa.query_planner import QueryPlan
from src.vietmedia.retrieval.hybrid import tokenize_vi


@dataclass(frozen=True, slots=True)
class SufficiencyVerdict:
    """Deterministic CRAG sufficiency classification over selected workspace evidence."""

    status: str  # sufficient | missing_evidence | insufficient
    reason: str
    missing_facets: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ClaimGroundingReport:
    """Separated grounding metrics distinguishing ID validity from lexical/semantic support."""

    citation_id_valid: bool
    citation_relevance: float
    citation_completeness: float
    lexical_claim_support: float
    semantic_claim_support_status: str
    temporal_grounding_valid: bool | None
    unsupported_claims: tuple[str, ...] = ()


@dataclass(slots=True)
class RAGTrace:
    """Observable execution trace for a single bounded Adaptive/Corrective RAG request."""

    state_path: list[str] = field(default_factory=list)
    plan: QueryPlan | None = None
    candidate_pool_size: int = 0
    rerank_used: bool = False
    rerank_fallback_reason: str | None = None
    corrective_rounds: int = 0
    sufficiency: SufficiencyVerdict | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    vlm_calls: int = 0


def _has_verified_visual_channel(c: CandidateEvidence) -> bool:
    """Require OCR text, visual embedding, or an explicit visual-only modality (never bare 'video' + ASR only)."""
    if c.ocr_text.strip() or c.visual_embedding is not None:
        return True
    mod = c.modality.lower()
    if c.asr_text.strip() or c.audio_events:
        return False
    return mod in {"image", "image_region", "ocr", "visual", "visual_vi", "video_keyframe", "video_shot"}


def _present_cross_modal_families(selected: list[CandidateEvidence]) -> set[str]:
    """Group evidence into cross-modal families using verified content rather than bare asset kind."""
    families: set[str] = set()
    for c in selected:
        mod = c.modality.lower()
        if _has_verified_visual_channel(c):
            families.add("visual_or_ocr")
        if c.asr_text.strip() or c.audio_events or any(t in mod for t in ("asr", "transcript", "clap", "audio")):
            families.add("audio_or_speech")
    return families


_MULTI_ASSET_RE = re.compile(
    r"\b(?:hai|các|những|cả\s+hai|nhiều)\s+(?:ảnh|hình|video|clip|nguồn|tài\s+liệu|tài\s+nguyên)\b"
    r"|\bảnh\s+\w+\s+và\s+ảnh\s+\w+",
    re.IGNORECASE,
)


def _has_missing_required_sources(plan: QueryPlan, selection: SelectionResult) -> bool:
    """Distinguish explicit multi-asset queries, cross-modal queries, and single-chart comparisons."""
    if plan.expected_min_sources < 2:
        return False
    if plan.intent == "cross_modal_multihop":
        families = _present_cross_modal_families(selection.selected)
        return not (len(families) >= 2 and not selection.missing_facets)
    if not _MULTI_ASSET_RE.search(plan.original_query):
        return False
    distinct_assets = {c.asset_id for c in selection.selected if c.asset_id}
    return len(distinct_assets) < plan.expected_min_sources


def _missing_required_dates(plan: QueryPlan, selection: SelectionResult) -> tuple[str, ...]:
    """Detect missing explicit date/year anchors on multi-date comparison queries (token overlap misses this)."""
    if len(plan.date_terms) < 2:
        return ()
    corpus = " ".join(c.combined_text() for c in selection.selected)
    return tuple(d for d in plan.date_terms if d not in corpus)


def _has_low_rerank_confidence(selection: SelectionResult, min_rerank_score: float) -> bool:
    rerank_vals = [c.rerank_score for c in selection.selected if c.rerank_score is not None]
    return bool(rerank_vals) and max(rerank_vals) < min_rerank_score


def assess_evidence_sufficiency(
    plan: QueryPlan,
    selection: SelectionResult,
    *,
    min_rerank_score: float = 0.15,
) -> SufficiencyVerdict:
    """Classify retrieved evidence as sufficient, missing_evidence, or insufficient."""
    if not selection.selected:
        return SufficiencyVerdict("insufficient", "no_candidates", plan.facets)
    if _has_missing_required_sources(plan, selection):
        return SufficiencyVerdict("missing_evidence", "missing_required_sources", selection.missing_facets)
    if missing_dates := _missing_required_dates(plan, selection):
        return SufficiencyVerdict("missing_evidence", "missing_required_date_terms", missing_dates)
    if selection.missing_facets and len(selection.selected) < plan.expected_min_sources:
        return SufficiencyVerdict("missing_evidence", "missing_required_source_facet", selection.missing_facets)
    if _has_low_rerank_confidence(selection, min_rerank_score):
        return SufficiencyVerdict("missing_evidence", "low_rerank_confidence", selection.missing_facets)
    if selection.missing_facets:
        return SufficiencyVerdict("missing_evidence", "uncovered_query_facets", selection.missing_facets)
    return SufficiencyVerdict("sufficient", "evidence_ready")


def _split_claims(answer_vi: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"[;\n.!?]+", str(answer_vi or "")) if len(p.strip()) >= 2]
    return parts or ([answer_vi.strip()] if answer_vi.strip() else [])


def _has_token_support(claim: str, doc_text: str) -> bool:
    c_toks = {t for t in tokenize_vi(claim) if len(t) >= 2}
    if not c_toks:
        return False
    d_toks = set(tokenize_vi(doc_text))
    return sum(1 for t in c_toks if t in d_toks) / len(c_toks) >= 0.5


def _check_temporal_overlap(cited_evs: list[CandidateEvidence], target: tuple[int, int] | None) -> bool | None:
    if target is None:
        return None
    t0, t1 = target
    return any(c.start_ms is not None and c.start_ms <= t1 and (c.end_ms or c.start_ms) >= t0 for c in cited_evs)


def _claim_supported_by_ev(cl: str, c: CandidateEvidence) -> bool:
    txt = c.combined_text()
    return _has_token_support(cl, txt) and not has_numeric_conflict(cl, [txt])


def _partition_claims(claims: list[str], cited_evs: list[CandidateEvidence]) -> tuple[list[str], list[str]]:
    supported: list[str] = []
    unsupported: list[str] = []
    for cl in claims:
        target = supported if any(_claim_supported_by_ev(cl, c) for c in cited_evs) else unsupported
        target.append(cl)
    return supported, unsupported


def evaluate_claim_grounding(
    answer_vi: str,
    cited_ids: list[str],
    selected: list[CandidateEvidence],
    *,
    temporal_target_ms: tuple[int, int] | None = None,
) -> ClaimGroundingReport:
    """Audit answer claims and citations separately from semantic NLI support."""
    by_id = {c.evidence_id: c for c in selected}
    id_valid = all(cid in by_id for cid in cited_ids)
    cited_evs = [by_id[cid] for cid in cited_ids if cid in by_id]
    claims = _split_claims(answer_vi)
    if not cited_evs or not claims:
        return ClaimGroundingReport(id_valid, 0.0, 0.0, 0.0, "unannotated_not_evaluated", None, tuple(claims))
    relevant = sum(1 for c in cited_evs if any(_claim_supported_by_ev(cl, c) for cl in claims))
    supported, unsupported = _partition_claims(claims, cited_evs)
    return ClaimGroundingReport(
        citation_id_valid=id_valid,
        citation_relevance=round(relevant / len(cited_evs), 4),
        citation_completeness=round(len(supported) / len(claims), 4),
        lexical_claim_support=round(len(supported) / len(claims), 4),
        semantic_claim_support_status="unannotated_not_evaluated",
        temporal_grounding_valid=_check_temporal_overlap(cited_evs, temporal_target_ms),
        unsupported_claims=tuple(unsupported),
    )


def try_grounded_arithmetic(
    op: str,
    values: list[tuple[float, str]],
) -> tuple[float | None, str | None]:
    """Deterministic unit-checked arithmetic over explicitly extracted grounded values."""
    if len(values) < 2:
        return None, "insufficient_operands"
    units = {u.strip().lower() for _, u in values}
    if len(units) != 1:
        return None, "unit_mismatch"
    nums = [float(v) for v, _ in values]
    unit = values[0][1]
    if op == "sum":
        return round(sum(nums), 4), unit
    if op == "diff":
        return round(nums[0] - nums[1], 4), unit
    if op == "mean":
        return round(sum(nums) / len(nums), 4), unit
    return None, "unsupported_operation"


def extract_numeric_literals(text: str) -> list[float]:
    """Parse numeric literals safely using the canonical Vietnamese/English parser."""
    return parse_numeric_values(text)


def _run_corrective_round(
    plan: QueryPlan,
    cands: list[CandidateEvidence],
    trace: RAGTrace,
    retrieve_fn: Callable[[QueryPlan, int], list[CandidateEvidence]],
    rerank_fn: Callable[
        [QueryPlan, list[CandidateEvidence]], tuple[list[CandidateEvidence], str | None, dict[str, Any]]
    ],
    select_fn: Callable[[QueryPlan, list[CandidateEvidence]], SelectionResult],
    corrective_pool_size: int,
) -> tuple[SelectionResult, SufficiencyVerdict]:
    trace.corrective_rounds = 1
    trace.state_path.append("TARGETED_RETRIEVAL")
    extra = retrieve_fn(plan, corrective_pool_size)
    seen = {c.evidence_id for c in cands}
    merged = cands + [c for c in extra if c.evidence_id not in seen]
    trace.candidate_pool_size = len(merged)
    merged, fb2, rk2 = rerank_fn(plan, merged)
    trace.rerank_used = trace.rerank_used or bool(rk2.get("rerank_used"))
    trace.rerank_fallback_reason = trace.rerank_fallback_reason or fb2
    sel = select_fn(plan, merged)
    return sel, assess_evidence_sufficiency(plan, sel)


def _retrieve_and_rerank(
    plan: QueryPlan,
    trace: RAGTrace,
    retrieve_fn: Callable[[QueryPlan, int], list[CandidateEvidence]],
    rerank_fn: Callable[
        [QueryPlan, list[CandidateEvidence]], tuple[list[CandidateEvidence], str | None, dict[str, Any]]
    ],
    pool_size: int,
) -> list[CandidateEvidence]:
    t_ret = time.perf_counter()
    cands = retrieve_fn(plan, pool_size)
    trace.state_path.append("RETRIEVE")
    trace.candidate_pool_size = len(cands)
    trace.timings_ms["retrieve"] = round((time.perf_counter() - t_ret) * 1000.0, 2)
    t_rk = time.perf_counter()
    cands, fb, rk_meta = rerank_fn(plan, cands)
    trace.state_path.append("RERANK")
    trace.rerank_used = bool(rk_meta.get("rerank_used"))
    trace.rerank_fallback_reason = fb
    trace.timings_ms["rerank"] = round((time.perf_counter() - t_rk) * 1000.0, 2)
    return cands


def execute_adaptive_rag_cycle(
    plan: QueryPlan,
    *,
    retrieve_fn: Callable[[QueryPlan, int], list[CandidateEvidence]],
    rerank_fn: Callable[
        [QueryPlan, list[CandidateEvidence]], tuple[list[CandidateEvidence], str | None, dict[str, Any]]
    ],
    select_fn: Callable[[QueryPlan, list[CandidateEvidence]], SelectionResult],
    generate_fn: Callable[[QueryPlan, SelectionResult], tuple[str, list[str], dict[str, Any]]],
    max_corrective_rounds: int = 1,
    candidate_pool_size: int = 20,
    corrective_pool_size: int = 40,
    allow_abstain: bool = False,
) -> tuple[str, list[str], SelectionResult, RAGTrace, dict[str, Any]]:
    """Run bounded PLAN->RETRIEVE->RERANK->SELECT->CHECK->[CORRECT x1|ABSTAIN|GEN]->VERIFY cycle."""
    trace = RAGTrace(plan=plan, state_path=["PLAN"])
    cands = _retrieve_and_rerank(plan, trace, retrieve_fn, rerank_fn, candidate_pool_size)
    sel = select_fn(plan, cands)
    trace.state_path.extend(["SELECT_EVIDENCE", "CHECK_SUFFICIENCY"])
    verdict = assess_evidence_sufficiency(plan, sel)
    if verdict.status == "missing_evidence" and max_corrective_rounds > 0 and plan.is_complex:
        sel, verdict = _run_corrective_round(
            plan, cands, trace, retrieve_fn, rerank_fn, select_fn, corrective_pool_size
        )
    trace.sufficiency = verdict
    if allow_abstain and verdict.status == "insufficient":
        trace.state_path.append("ABSTAIN")
        return "", [], sel, trace, {"status": "insufficient_evidence"}
    trace.state_path.append("GENERATE")
    t_gen = time.perf_counter()
    answer, cited, gen_meta = generate_fn(plan, sel)
    trace.vlm_calls += 1
    trace.timings_ms["generate"] = round((time.perf_counter() - t_gen) * 1000.0, 2)
    trace.state_path.extend(["VERIFY", "RETURN"])
    return answer, cited, sel, trace, {**gen_meta, "grounding": evaluate_claim_grounding(answer, cited, sel.selected)}
