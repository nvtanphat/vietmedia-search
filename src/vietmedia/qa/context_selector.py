"""Budgeted coverage-aware evidence selection preserving uniform visual resolution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.vietmedia.qa.query_planner import QueryPlan, is_strict_multi_query
from src.vietmedia.retrieval.hybrid import tokenize_vi
from src.vietmedia.retrieval.reranker_types import ranking_sort_key


@dataclass(frozen=True, slots=True)
class CandidateEvidence:
    """Unified typed evidence node preserving Workspace -> Asset -> Version -> Segment provenance."""

    evidence_id: str
    asset_id: str
    workspace_id: str = ""
    asset_version_id: str | None = None
    parent_evidence_id: str | None = None
    segment_id: str | None = None
    unit_key: str | None = None
    modality: str = "image"
    start_ms: int | None = None
    end_ms: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    ocr_text: str = ""
    asr_text: str = ""
    audio_events: tuple[str, ...] = ()
    caption: str = ""
    generation: str = ""
    provenance: str = ""
    source_hash: str = ""
    producer_version: str = ""
    branch_rank: int | None = None
    score_type: str = "raw"
    contributing_segments: tuple[dict[str, Any], ...] = ()
    base_score: float = 0.0
    rerank_score: float | None = None
    fused_score: float = 0.0
    visual_embedding: np.ndarray | None = None
    has_visual_media: bool | None = None

    def combined_text(self) -> str:
        return " ".join(
            t for t in (self.ocr_text, self.asr_text, " ".join(self.audio_events), self.caption) if t.strip()
        )

    def channel_families(self) -> frozenset[str]:
        """Single source of truth for cross-modal family coverage (no downstream substring guessing)."""
        fams: set[str] = set()
        mod = self.modality.lower()
        has_audio_text = bool(self.asr_text.strip() or self.audio_events)
        if _has_visual_family(self, mod, has_audio_text):
            fams.add("visual_or_ocr")
        if has_audio_text or any(t in mod for t in ("asr", "transcript", "clap", "audio")):
            fams.add("audio_or_speech")
        return frozenset(fams)


_VISUAL_MODS = frozenset({"image", "image_region", "ocr", "visual", "visual_vi", "video_keyframe", "video_shot"})


def _has_visual_family(c: CandidateEvidence, mod: str, has_audio_text: bool) -> bool:
    if c.has_visual_media is True or c.ocr_text.strip() or c.visual_embedding is not None:
        return True
    return False if (c.has_visual_media is False or has_audio_text) else (mod in _VISUAL_MODS)


@dataclass(frozen=True, slots=True)
class SelectionResult:
    """Selected evidence set with coverage diagnostics and uniform visual-budget metadata."""

    selected: list[CandidateEvidence]
    dropped_redundant: list[str] = field(default_factory=list)
    dropped_low_score: list[str] = field(default_factory=list)
    covered_facets: tuple[str, ...] = ()
    missing_facets: tuple[str, ...] = ()
    effective_pixel_per_image: int = 0
    fallback_used: bool = False


def _facet_hit_ratio(facet: str, doc_tokens: set[str]) -> float:
    f_toks = {t for t in tokenize_vi(facet) if len(t) >= 2}
    if not f_toks:
        return 0.0
    return sum(1 for t in f_toks if t in doc_tokens) / len(f_toks)


def _candidate_covered_facets(cand: CandidateEvidence, facets: tuple[str, ...]) -> set[str]:
    if not facets:
        return set()
    doc_toks = set(tokenize_vi(cand.combined_text()))
    if not doc_toks:
        return set()
    return {f for f in facets if _facet_hit_ratio(f, doc_toks) >= 0.4}


def _primary_score(cand: CandidateEvidence) -> float:
    if cand.fused_score > 0.0:
        return float(cand.fused_score)
    if cand.rerank_score is not None:
        return float(cand.rerank_score)
    return float(cand.base_score)


def _rank_key(cand: CandidateEvidence) -> tuple[int, float, int, str]:
    return ranking_sort_key(
        is_reranked=cand.rerank_score is not None,
        score=_primary_score(cand),
        base_rank=cand.branch_rank or 0,
        evidence_id=cand.evidence_id,
    )


def _is_cosine_redundant(cand: CandidateEvidence, chosen: list[CandidateEvidence], thr: float) -> bool:
    if cand.visual_embedding is None or not chosen:
        return False
    sims = [
        float(np.dot(cand.visual_embedding, prev.visual_embedding))
        for prev in chosen
        if prev.visual_embedding is not None
    ]
    return bool(sims) and max(sims) >= thr


def _effective_image_cap(max_images: int, total_pixel_budget: int, per_image_min_pixels: int) -> int:
    return max(1, min(max_images, total_pixel_budget // max(1, per_image_min_pixels)))


def _should_prune_distractor(
    cand: CandidateEvidence,
    chosen: list[CandidateEvidence],
    min_needed: int,
    new_facets: set[str],
    top_score: float,
    score_gap_ratio: float,
    abs_min_rerank: float,
    use_rerank_pruning: bool,
) -> bool:
    if len(chosen) < min_needed or not use_rerank_pruning:
        return False
    if new_facets:
        return False
    if cand.rerank_score is not None and cand.rerank_score < abs_min_rerank:
        return True
    cur = _primary_score(cand)
    return top_score > 0.0 and cur < top_score * score_gap_ratio


def _score_utility(cand: CandidateEvidence, new_facets: set[str], has_new_asset: bool, cov_bonus: float) -> float:
    base = _primary_score(cand)
    bonus = cov_bonus * len(new_facets) + (0.05 if has_new_asset else 0.0)
    return base * (1.0 + bonus)


def _pick_next(
    remaining: list[CandidateEvidence],
    covered: set[str],
    chosen_assets: set[str],
    facet_map: dict[str, set[str]],
    cov_bonus: float,
) -> CandidateEvidence:
    def _k(c: CandidateEvidence) -> tuple[int, float, float]:
        util = _score_utility(c, facet_map[c.evidence_id] - covered, c.asset_id not in chosen_assets, cov_bonus)
        return (1 if c.rerank_score is not None else 0, util, _primary_score(c))

    return max(remaining, key=_k)


def _run_selection_loop(
    candidates: list[CandidateEvidence],
    facet_map: dict[str, set[str]],
    cap: int,
    min_needed: int,
    score_gap_ratio: float,
    abs_min_rerank: float,
    coverage_bonus: float,
    use_rerank_pruning: bool,
    redundancy_cosine_thr: float,
) -> tuple[list[CandidateEvidence], list[str], list[str], set[str]]:
    remaining = sorted(candidates, key=_rank_key)
    top_score = _primary_score(remaining[0])
    chosen: list[CandidateEvidence] = []
    chosen_assets: set[str] = set()
    covered: set[str] = set()
    dropped_red: list[str] = []
    dropped_low: list[str] = []
    while remaining and len(chosen) < cap:
        cand = _pick_next(remaining, covered, chosen_assets, facet_map, coverage_bonus)
        remaining.remove(cand)
        new_f = facet_map[cand.evidence_id] - covered
        if _is_cosine_redundant(cand, chosen, redundancy_cosine_thr):
            dropped_red.append(cand.evidence_id)
            continue
        if _should_prune_distractor(
            cand, chosen, min_needed, new_f, top_score, score_gap_ratio, abs_min_rerank, use_rerank_pruning
        ):
            dropped_low.append(cand.evidence_id)
            continue
        chosen.append(cand)
        chosen_assets.add(cand.asset_id)
        covered.update(new_f)
    return chosen, dropped_red, dropped_low, covered


def _cand_rk_score(cand: CandidateEvidence) -> float:
    return float(cand.rerank_score if cand.rerank_score is not None else _primary_score(cand))


def _select_strict_multi(ranked: list[CandidateEvidence], cap: int, top_rk: float) -> list[CandidateEvidence]:
    top_scored = ranked[0].rerank_score is not None
    chosen = list(ranked[: min(3, cap)])
    if len(ranked) > 3 and cap > 3:
        cand = ranked[3]
        if (not top_scored or cand.rerank_score is not None) and _cand_rk_score(cand) >= max(0.35, top_rk * 0.60):
            chosen.append(cand)
    return chosen


def _select_strict_single(ranked: list[CandidateEvidence], cap: int, top_rk: float) -> list[CandidateEvidence]:
    top_scored = ranked[0].rerank_score is not None
    chosen = [ranked[0]]
    thr = max(0.35, top_rk * 0.65)
    for cand in ranked[1 : min(3, cap)]:
        if top_scored and cand.rerank_score is None:
            continue
        if _cand_rk_score(cand) >= thr:
            chosen.append(cand)
    return chosen


def select_strict_multimodal_evidence(
    plan: QueryPlan,
    candidates: list[CandidateEvidence],
    *,
    max_images: int = 4,
    total_pixel_budget: int = 1_200_000,
    per_image_min_pixels: int = 200_704,
) -> SelectionResult:
    """Canonical strict_m3_s_prune selector preserving reranker order and reporting real facet coverage."""
    if not candidates:
        return SelectionResult(selected=[], missing_facets=plan.facets, fallback_used=True)
    ranked = sorted(candidates, key=_rank_key)
    cap = _effective_image_cap(max_images, total_pixel_budget, per_image_min_pixels)
    top_rk = _cand_rk_score(ranked[0])
    chosen = (
        _select_strict_multi(ranked, cap, top_rk)
        if is_strict_multi_query(plan)
        else _select_strict_single(ranked, cap, top_rk)
    )
    chosen_ids = {c.evidence_id for c in chosen}
    dropped = [c.evidence_id for c in ranked if c.evidence_id not in chosen_ids]
    per_img_px = min(1_003_520, max(per_image_min_pixels, total_pixel_budget // max(1, len(chosen))))
    cov = tuple(sorted({f for c in chosen for f in _candidate_covered_facets(c, plan.facets)}))
    miss = tuple(f for f in plan.facets if f not in cov)
    return SelectionResult(chosen, [], dropped, cov, miss, per_img_px)


def select_budgeted_evidence(
    plan: QueryPlan,
    candidates: list[CandidateEvidence],
    *,
    max_images: int = 4,
    total_pixel_budget: int = 1_200_000,
    per_image_min_pixels: int = 200_704,
    score_gap_ratio: float = 0.55,
    abs_min_rerank: float = 0.25,
    coverage_bonus: float = 0.35,
    use_rerank_pruning: bool = False,
    redundancy_cosine_thr: float = 0.96,
) -> SelectionResult:
    """Select diverse, facet-covering evidence bounded by uniform dynamic-resolution budget."""
    if not candidates:
        return SelectionResult(selected=[], missing_facets=plan.facets, fallback_used=True)
    cap = _effective_image_cap(max_images, total_pixel_budget, per_image_min_pixels)
    min_needed = min(cap, max(1, plan.expected_min_sources))
    facet_map = {c.evidence_id: _candidate_covered_facets(c, plan.facets) for c in candidates}
    chosen, dropped_red, dropped_low, covered = _run_selection_loop(
        candidates,
        facet_map,
        cap,
        min_needed,
        score_gap_ratio,
        abs_min_rerank,
        coverage_bonus,
        use_rerank_pruning,
        redundancy_cosine_thr,
    )
    if not chosen:
        chosen.append(candidates[0])
    per_img_px = min(1_003_520, max(per_image_min_pixels, total_pixel_budget // max(1, len(chosen))))
    miss = tuple(f for f in plan.facets if f not in covered)
    return SelectionResult(chosen, dropped_red, dropped_low, tuple(sorted(covered)), miss, per_img_px)
