"""Candidate ranking wrappers, error taxonomy, and GT-free evidence selection policies."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation.qa_metrics import normalize_answer_vi
from src.vietmedia.grounding import EvidenceCandidate
from src.vietmedia.qa import compute_ocr_token_overlap, is_multi_image_query_cue, select_evidence_adaptive

from .ocr_cache import build_or_load_ocr_cache  # noqa: F401

_FAST_FEATURE_KEYS = [
    "top1_visual",
    "visual_margin",
    "ocr_overlap",
    "bm25_top1_norm",
    "mean_logprob",
    "source_coverage",
]
_FULL_FEATURE_KEYS = [
    *_FAST_FEATURE_KEYS,
    "evidence_agreement",
    "is_sufficient",
    "is_insufficient",
    "is_supported",
    "is_contradicted",
    "is_ver_insufficient",
]


def make_candidates_from_scores(
    doc_ids: list[str], scores: list[float], modality: str, *, ocr_by_id: dict[str, str] | None = None, top_n: int = 10
) -> list[EvidenceCandidate]:
    """Construct immutable rank-ordered EvidenceCandidates (score strictly travels with ID)."""
    pairs = sorted(zip(doc_ids, scores), key=lambda x: (-float(x[1]), str(x[0])))[:top_n]
    return [
        EvidenceCandidate(
            evidence_id=did,
            source_id=did,
            score=round(float(sc), 6),
            rank=rank,
            modality=modality,
            parent_id=did,
            text_snippet=(ocr_by_id.get(did, "") if ocr_by_id else "")[:240],
        )
        for rank, (did, sc) in enumerate(pairs, start=1)
    ]


def _load_answer_source_lookup(raw_root: Path) -> dict[str, str]:
    lookup: dict[str, str] = {}
    search_roots = [raw_root, raw_root / "data", raw_root.parent / "data"]
    for fn in ("single_test.json", "multi_test.json", "single_train.json", "multi_train.json"):
        for base in search_roots:
            cand = base / fn
            if not cand.is_file():
                continue
            for row in json.loads(cand.read_text(encoding="utf-8")):
                qid = str(row.get("question_id", ""))
                if qid and row.get("answer_source"):
                    lookup[qid] = str(row["answer_source"])
    return lookup


def enrich_answer_sources_from_raw(items: list[dict[str, Any]], raw_root: Path) -> list[dict[str, Any]]:
    """Fill missing answer_source metadata strictly for subgroup reporting (never passed to model)."""
    lookup = _load_answer_source_lookup(raw_root)
    out: list[dict[str, Any]] = []
    for it in items:
        if it.get("answer_source") in (None, "", "unknown"):
            raw_id = str(it["question_id"]).split("::")[-1]
            src = lookup.get(str(it["question_id"])) or lookup.get(raw_id)
            if src:
                it = {**it, "answer_source": src}
        out.append(it)
    return out


def classify_rag_error(
    *, kind: str, gt_set: set[str], supplied_set: set[str], status: str, anls: float, oracle_anls: float | None = None
) -> str:
    """Assign each RAG prediction to a single root-cause taxonomy bucket."""
    if status in ("insufficient_evidence", "refused"):
        return "false_abstention" if gt_set else "correct_refusal"
    overlap = len(gt_set & supplied_set)
    if overlap == 0:
        return "retrieval_miss"
    if overlap < len(gt_set):
        return "partial_evidence"
    if anls >= 0.5:
        return "ok"
    if kind == "multi":
        return "cross_image_reasoning"
    if oracle_anls is not None and oracle_anls >= 0.5:
        return "irrelevant_evidence"
    return "reader_error"


def _recall_at(r_ids: list[str], gt: set[str], k: int) -> float:
    return sum(1 for d in r_ids[:k] if d in gt) / max(len(gt), 1)


def _ndcg_at_10(r_ids: list[str], gt: set[str]) -> float:
    dcg = sum((1.0 / math.log2(rank + 1)) for rank, d in enumerate(r_ids[:10], start=1) if d in gt)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(gt), 10) + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def _score_single_candidate_row(
    gt: set[str], r_ids: list[str], f_ids: list[str]
) -> tuple[float, float, float, float, float, float, float, float, float]:
    first = next((rank for rank, d in enumerate(r_ids[:10], start=1) if d in gt), None)
    return (
        _recall_at(r_ids, gt, 1),
        _recall_at(r_ids, gt, 3),
        _recall_at(r_ids, gt, 5),
        _recall_at(r_ids, gt, 10),
        1.0 if gt.issubset(set(r_ids[:5])) else 0.0,
        1.0 if gt.issubset(set(f_ids)) else 0.0,
        (1.0 / first) if first is not None else 0.0,
        _ndcg_at_10(r_ids, gt),
        sum(1 for d in f_ids if d in gt) / max(len(f_ids), 1),
    )


def _evaluate_candidate_rankings(
    items: list[dict[str, Any]], ranked_by_q: list[list[EvidenceCandidate]], feed_by_q: list[list[EvidenceCandidate]]
) -> dict[str, Any]:
    """Compute exact retrieval metrics strictly from immutable EvidenceCandidate source IDs."""
    totals = [0.0] * 9
    for it, r_cands, f_cands in zip(items, ranked_by_q, feed_by_q):
        vals = _score_single_candidate_row(
            set(it["image_paths"]), [c.source_id for c in r_cands], [c.source_id for c in f_cands]
        )
        totals = [a + b for a, b in zip(totals, vals)]
    n = max(len(items), 1)
    keys = (
        "recall_at_1",
        "recall_at_3",
        "recall_at_5",
        "recall_at_10",
        "all_required_recall_at_5",
        "all_required_recall_at_feed",
        "mrr_at_10",
        "ndcg_at_10",
        "evidence_precision_at_feed",
    )
    out: dict[str, Any] = {"queries": len(items), **{k: round(v / n, 4) for k, v in zip(keys, totals)}}
    out["avg_feed_images"] = round(sum(len(f) for f in feed_by_q) / n, 2)
    return out


def _select_relevance_aware(
    cands: list[EvidenceCandidate], query_vi: str, ocr_by_id: dict[str, str] | None
) -> list[EvidenceCandidate]:
    top_sc = cands[0].score if cands else 0.0
    comp = is_multi_image_query_cue(query_vi)
    out = [cands[0]]
    for c in cands[1:4]:
        ocr_ov = compute_ocr_token_overlap(query_vi, (ocr_by_id or {}).get(c.source_id, ""))
        if (top_sc > 0.0 and c.score >= 0.72 * top_sc) or ocr_ov >= 0.25 or (comp and len(out) < 2):
            out.append(c)
    return out


def select_candidates_by_policy(
    cands: list[EvidenceCandidate],
    query_vi: str,
    *,
    policy: str,
    top_k: int = 3,
    ocr_by_id: dict[str, str] | None = None,
    score_ratio_threshold: float = 0.85,
) -> list[EvidenceCandidate]:
    """GT-free evidence selection policy applied identically in benchmark & production."""
    if not cands:
        return []
    fixed_map = {"fixed_k2": 2, "fixed_k3": 3, "fixed_k4": 4, "fixed_top_k": max(1, min(top_k, 4))}
    if policy in fixed_map:
        return cands[: fixed_map[policy]]
    if policy == "adaptive_score_ratio":
        sel = select_evidence_adaptive(
            [c.source_id for c in cands],
            [c.score for c in cands],
            query_vi=query_vi,
            ocr_by_id=ocr_by_id,
            min_images=1,
            max_images=4,
            score_ratio_threshold=score_ratio_threshold,
        )
        chosen = set(sel["selected_ids"])
        return [c for c in cands if c.source_id in chosen]
    if policy == "relevance_aware_rrf":
        return _select_relevance_aware(cands, query_vi, ocr_by_id)
    raise ValueError(f"Unsupported evidence selection policy: {policy!r}")


def _has_ocr_answer_leak(ocr_raw: str, ans_norm: str, ans_tokens: list[str]) -> bool:
    ocr_norm = normalize_answer_vi(ocr_raw)
    if ans_norm and len(ans_norm) >= 2 and ans_norm in ocr_norm:
        return True
    return bool(ans_tokens and all(tok in ocr_norm for tok in ans_tokens))


def _find_clean_distractor(
    it: dict[str, Any], sims: np.ndarray, gallery_ids: list[str], ocr_by_id: dict[str, str]
) -> tuple[dict[str, Any], EvidenceCandidate, dict[str, Any]] | None:
    gt_set = set(it["image_paths"])
    ans_norm = normalize_answer_vi(it["answer"])
    ans_tokens = [t for t in ans_norm.split() if len(t) >= 2]
    order = np.argsort(sims)
    for j in order[: min(50, len(order))]:
        gid = gallery_ids[int(j)]
        if gid in gt_set or _has_ocr_answer_leak(ocr_by_id.get(gid, ""), ans_norm, ans_tokens):
            continue
        cand = EvidenceCandidate(
            evidence_id=gid,
            source_id=gid,
            score=round(float(sims[int(j)]), 6),
            rank=1,
            modality="verified_negative_distractor",
            parent_id=gid,
            text_snippet=ocr_by_id.get(gid, "")[:200],
        )
        meta = {"visual_sim": round(float(sims[int(j)]), 4), "ocr_answer_leak": False, "kind": "verified_negative"}
        return (it, cand, meta)
    return None


def _select_verified_negatives(
    items: list[dict[str, Any]],
    q_embs: np.ndarray,
    gallery_embs: np.ndarray,
    gallery_ids: list[str],
    ocr_by_id: dict[str, str],
    *,
    max_items: int = 12,
) -> list[tuple[dict[str, Any], EvidenceCandidate, dict[str, Any]]]:
    """Select verified negative distractors: lowest visual similarity AND zero answer-token OCR leak."""
    out: list[tuple[dict[str, Any], EvidenceCandidate, dict[str, Any]]] = []
    for idx, it in enumerate(items):
        if len(out) >= max_items:
            break
        hit = _find_clean_distractor(it, gallery_embs @ q_embs[idx], gallery_ids, ocr_by_id)
        if hit is not None:
            out.append(hit)
    return out
