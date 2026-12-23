"""Candidate ranking wrappers, OCR cache extraction, error taxonomy, and selection policies."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation.qa_metrics import normalize_answer_vi
from src.vietmedia.grounding import EvidenceCandidate
from src.vietmedia.qa import compute_ocr_token_overlap, is_multi_image_query_cue, select_evidence_adaptive

from ..common import sha256_file


def make_candidates_from_scores(
    doc_ids: list[str],
    scores: list[float],
    modality: str,
    *,
    ocr_by_id: dict[str, str] | None = None,
    top_n: int = 10,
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


def enrich_answer_sources_from_raw(items: list[dict[str, Any]], raw_root: Path) -> list[dict[str, Any]]:
    """Fill missing answer_source metadata strictly for subgroup reporting (never passed to model)."""
    lookup: dict[str, str] = {}
    search_roots = [raw_root, raw_root / "data", raw_root.parent / "data"]
    for fn in ("single_test.json", "multi_test.json", "single_train.json", "multi_train.json"):
        for base in search_roots:
            cand = base / fn
            if cand.is_file():
                for row in json.loads(cand.read_text(encoding="utf-8")):
                    qid = str(row.get("question_id", ""))
                    if qid and row.get("answer_source"):
                        lookup[qid] = str(row["answer_source"])
    out: list[dict[str, Any]] = []
    for it in items:
        if it.get("answer_source") in (None, "", "unknown"):
            raw_id = str(it["question_id"]).split("::")[-1]
            src = lookup.get(str(it["question_id"])) or lookup.get(raw_id)
            if src:
                it = {**it, "answer_source": src}
        out.append(it)
    return out


def build_or_load_ocr_cache(
    gallery_ids: list[str],
    path_by_rel: dict[str, Path],
    cache_path: Path,
    *,
    ocr_backend: str = "easyocr",
    max_side: int = 1280,
) -> tuple[dict[str, str], dict[str, list[dict[str, Any]]], list[float], dict[str, Any]]:
    """Index gallery images with canonical VietnameseOCRAdapter ONCE and cache with SHA-256."""
    if cache_path.is_file():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        cached_texts = payload.get("texts", {})
        cached_spans = payload.get("spans", {})
        if all(gid in cached_texts for gid in gallery_ids) and payload.get("backend", ocr_backend) == ocr_backend:
            return (
                {gid: cached_texts[gid] for gid in gallery_ids},
                {gid: cached_spans.get(gid, []) for gid in gallery_ids},
                list(payload.get("latencies_ms", [])),
                {
                    "source": "cache_hit",
                    "backend": payload.get("backend", ocr_backend),
                    "cache_path": str(cache_path),
                    "cache_sha256": sha256_file(cache_path),
                    "index_time_s": 0.0,
                    "non_empty_images": sum(1 for gid in gallery_ids if cached_texts.get(gid, "").strip()),
                    "total_images": len(gallery_ids),
                },
            )

    from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context

    t0 = time.perf_counter()
    adapter = VietnameseOCRAdapter(lang="vi", backend=ocr_backend, max_side=max_side)
    adapter.load()
    texts: dict[str, str] = {}
    spans_map: dict[str, list[dict[str, Any]]] = {}
    lats_ms: list[float] = []
    min_conf = 0.25 if ocr_backend == "easyocr" else 0.35
    for gid in gallery_ids:
        ti0 = time.perf_counter()
        spans = adapter.extract_text(path_by_rel[gid])
        lats_ms.append(round((time.perf_counter() - ti0) * 1000.0, 2))
        spans_map[gid] = spans
        texts[gid] = format_ocr_context(spans, min_confidence=min_conf, max_chars=2400)
    del adapter

    elapsed_s = round(time.perf_counter() - t0, 2)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "backend": ocr_backend,
                "count": len(texts),
                "texts": texts,
                "spans": spans_map,
                "latencies_ms": lats_ms,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return (
        texts,
        spans_map,
        lats_ms,
        {
            "source": "computed_once_at_index",
            "backend": ocr_backend,
            "cache_path": str(cache_path),
            "cache_sha256": sha256_file(cache_path),
            "index_time_s": elapsed_s,
            "non_empty_images": sum(1 for v in texts.values() if v.strip()),
            "total_images": len(texts),
        },
    )


def classify_rag_error(
    *,
    kind: str,
    gt_set: set[str],
    supplied_set: set[str],
    status: str,
    anls: float,
    oracle_anls: float | None = None,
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
    if oracle_anls is not None and oracle_anls >= 0.5 and anls < 0.5:
        return "irrelevant_evidence"
    return "reader_error"


def _evaluate_candidate_rankings(
    items: list[dict[str, Any]],
    ranked_by_q: list[list[EvidenceCandidate]],
    feed_by_q: list[list[EvidenceCandidate]],
) -> dict[str, Any]:
    """Compute exact retrieval metrics strictly from immutable EvidenceCandidate source IDs."""
    r1 = r3 = r5 = r10 = all_req5 = all_req_feed = mrr10 = ndcg10 = prec_feed = 0.0
    n = max(len(items), 1)
    for it, r_cands, f_cands in zip(items, ranked_by_q, feed_by_q):
        gt = set(it["image_paths"])
        denom = max(len(gt), 1)
        r_ids = [c.source_id for c in r_cands]
        f_ids = [c.source_id for c in f_cands]
        r1 += sum(1 for d in r_ids[:1] if d in gt) / denom
        r3 += sum(1 for d in r_ids[:3] if d in gt) / denom
        r5 += sum(1 for d in r_ids[:5] if d in gt) / denom
        r10 += sum(1 for d in r_ids[:10] if d in gt) / denom
        if gt.issubset(set(r_ids[:5])):
            all_req5 += 1.0
        if gt.issubset(set(f_ids)):
            all_req_feed += 1.0
        first = next((rank for rank, d in enumerate(r_ids[:10], start=1) if d in gt), None)
        if first is not None:
            mrr10 += 1.0 / first
        dcg = sum((1.0 / math.log2(rank + 1)) for rank, d in enumerate(r_ids[:10], start=1) if d in gt)
        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(gt), 10) + 1))
        ndcg10 += (dcg / idcg) if idcg > 0 else 0.0
        prec_feed += sum(1 for d in f_ids if d in gt) / max(len(f_ids), 1)
    return {
        "queries": len(items),
        "recall_at_1": round(r1 / n, 4),
        "recall_at_3": round(r3 / n, 4),
        "recall_at_5": round(r5 / n, 4),
        "recall_at_10": round(r10 / n, 4),
        "all_required_recall_at_5": round(all_req5 / n, 4),
        "all_required_recall_at_feed": round(all_req_feed / n, 4),
        "mrr_at_10": round(mrr10 / n, 4),
        "ndcg_at_10": round(ndcg10 / n, 4),
        "evidence_precision_at_feed": round(prec_feed / n, 4),
        "avg_feed_images": round(sum(len(f) for f in feed_by_q) / n, 2),
    }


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
    if policy == "fixed_k2":
        return cands[:2]
    if policy == "fixed_k3":
        return cands[:3]
    if policy == "fixed_k4":
        return cands[:4]
    if policy == "fixed_top_k":
        return cands[: max(1, min(top_k, 4))]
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
        # GT-free: keep rank-1 always; add rank 2..4 when close in RRF score, strong OCR overlap, or comparative cue.
        top_sc = cands[0].score if cands else 0.0
        comp = is_multi_image_query_cue(query_vi)
        out = [cands[0]]
        for c in cands[1:4]:
            ocr_ov = compute_ocr_token_overlap(query_vi, (ocr_by_id or {}).get(c.source_id, ""))
            if (top_sc > 0.0 and c.score >= 0.72 * top_sc) or ocr_ov >= 0.25 or (comp and len(out) < 2):
                out.append(c)
        return out
    raise ValueError(f"Unsupported evidence selection policy: {policy!r}")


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
        gt_set = set(it["image_paths"])
        ans_norm = normalize_answer_vi(it["answer"])
        ans_tokens = [t for t in ans_norm.split() if len(t) >= 2]
        sims = gallery_embs @ q_embs[idx]
        order = np.argsort(sims)
        for j in order[: min(50, len(order))]:
            gid = gallery_ids[int(j)]
            if gid in gt_set:
                continue
            ocr_norm = normalize_answer_vi(ocr_by_id.get(gid, ""))
            if ans_norm and len(ans_norm) >= 2 and ans_norm in ocr_norm:
                continue
            if ans_tokens and all(tok in ocr_norm for tok in ans_tokens):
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
            out.append(
                (
                    it,
                    cand,
                    {
                        "visual_sim": round(float(sims[int(j)]), 4),
                        "ocr_answer_leak": False,
                        "kind": "verified_negative",
                    },
                )
            )
            break
    return out
