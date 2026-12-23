"""Canonical RAG Parity, Evidence-Selection Optimization & Counterfactual Suite.

Zero hardcoded strategy selection and zero evaluation-split tuning:
- R0 (global visual), R1 (OCR-BM25), and R2 (hybrid RRF) run through the EXACT SAME V0 QA
  pipeline (same prompt, gallery, decoding, and 1.2M 32px token budget).
- Compares fixed top-k (2/3/4), confidence-adaptive top-k, and relevance-aware selection on
  dev_60 ONLY, optimizing end-to-end ANLS (never recall alone).
- Runs EasyOCR vs PaddleOCR on identical Vietnamese inputs before locking one canonical OCR.
- Runs paired counterfactual attribution (oracle, retrieved, relevant-only, 0.8M/1.2M/1.8M
  resolution, and A0/A1/A2_fast/A2_full/A3_crc selective answering).
- frozen_50 is strictly regression-only, executing the frozen RuntimePolicy zero-tuning.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from offline.evaluation import normalize_qa_items, score_qa_prediction, summarize_qa_predictions
from offline.evaluation.qa_metrics import normalize_answer_vi
from src.vietmedia.config import ReleaseLock, RuntimePolicy, canonical_json_sha256
from src.vietmedia.grounding import EvidenceCandidate, EvidenceItem
from src.vietmedia.qa import (
    SelectiveAnswerPolicy,
    build_ocr_bm25_index,
    build_selective_signal,
    compute_ece_and_brier,
    compute_ocr_token_overlap,
    compute_risk_coverage,
    fit_conformal_risk_threshold,
    hybrid_retrieve_rrf,
    is_multi_image_query_cue,
    select_evidence_adaptive,
    wrap_direct_answer_as_grounded_response,
)
from src.vietmedia.retrieval import (
    chunked_exact_topk,
    validate_and_normalize_embeddings,
)
from src.vietmedia.serving.runtime import AIRuntime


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


from .common import (
    G4_REF,
    THRESHOLDS,
    build_connected_component_splits,
    compute_paired_bootstrap_ci,
    find_input_file,
    gate,
    latency_stats,
    sha256_file,
)
from .counterfactual import attribute_counterfactual_gaps, run_ocr_backend_benchmark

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


def _eval_v0_qa(
    rt: AIRuntime,
    items: list[dict[str, Any]],
    cands_by_q: list[list[EvidenceCandidate]],
    path_by_rel: dict[str, Path],
    qa_root: Path,
    *,
    group_name: str,
    qa_mode: str = "QA-C1",
    total_pixel_budget: int | None = None,
    oracle_by_qid: dict[str, float] | None = None,
    return_logprobs: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run the EXACT canonical V0 QA pipeline (identical prompt, decoding, 32px grid)."""
    preds: list[dict[str, Any]] = []
    vis_toks: list[int] = []
    lats: list[float] = []
    token_parity_checked = 0
    token_parity_exact = 0

    for it, cands in zip(items, cands_by_q):
        gt_set = set(it["image_paths"])
        imgs = [
            Image.open(path_by_rel[c.source_id] if c.source_id in path_by_rel else qa_root / c.source_id).convert("RGB")
            for c in cands
        ]
        ev = [
            EvidenceItem(
                evidence_id=f"ev_{i}", source_image_id=c.source_id, media_type="image", ocr_text=c.text_snippet or None
            )
            for i, c in enumerate(cands)
        ]
        prompt = f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {it['question']}"
        # Verify scheduler's processor-derived token estimator matches actual inference tokens 100%.
        est_info = None
        if token_parity_checked < 5:
            est_info = rt.qa_adapter().estimate_request_tokens(prompt, imgs, total_pixel_budget=total_pixel_budget)
        raw_ans, lt, tstats = rt.generate_auxiliary_text(
            prompt=prompt,
            images=imgs,
            max_new_tokens=rt.effective_qa_config.max_new_tokens,
            use_adapter=True,
            total_pixel_budget=total_pixel_budget,
            return_logprobs=return_logprobs,
        )
        if est_info is not None:
            token_parity_checked += 1
            if (
                est_info.get("exact")
                and est_info["input_tokens"] == tstats["input_tokens"]
                and est_info["visual_tokens"] == tstats["visual_tokens"]
            ):
                token_parity_exact += 1

        resp = wrap_direct_answer_as_grounded_response(
            raw_ans,
            ev,
            qa_mode=qa_mode,
            latency_ms=lt,
            annotated_relevant_sources=gt_set if qa_mode == "QA-S" else None,
        )
        audit = resp.grounding_audit
        row = score_qa_prediction(
            it,
            pred_answer=resp.answer_vi,
            status=resp.status,
            latency_ms=resp.latency_ms,
            validation_error=resp.validation_error,
            citation_reference_valid=bool(audit.citation_reference_valid) if audit else False,
            citation_complete=bool(audit.citation_complete) if audit else False,
            source_correct=audit.source_correct if audit else None,
            semantic_claim_support_status="unannotated_not_evaluated",
        )
        row["suite_group"] = group_name
        row["supplied_images"] = [c.source_id for c in cands]
        row["gt_images"] = list(it["image_paths"])
        row["visual_tokens"] = tstats.get("visual_tokens", 0)
        row["spatial_factor"] = tstats.get("spatial_factor", 0)
        row["mean_logprob"] = tstats.get("mean_logprob")
        row["error_type"] = classify_rag_error(
            kind=it["kind"],
            gt_set=gt_set,
            supplied_set={c.source_id for c in cands},
            status=resp.status,
            anls=row["anls"],
            oracle_anls=oracle_by_qid.get(str(it["question_id"])) if oracle_by_qid else None,
        )
        preds.append(row)
        vis_toks.append(int(tstats.get("visual_tokens", 0)))
        lats.append(row["latency_ms"])

    meta = {
        "group_name": group_name,
        "total_pixel_budget": total_pixel_budget or rt.effective_qa_config.total_pixel_budget,
        "avg_visual_tokens": round(sum(vis_toks) / max(len(vis_toks), 1), 1),
        "token_estimate_parity": f"{token_parity_exact}/{token_parity_checked}",
        "latency": latency_stats(lats),
    }
    return preds, meta


def _collect_verification_signals(
    rt: AIRuntime,
    items: list[dict[str, Any]],
    cands_by_q: list[list[EvidenceCandidate]],
    ans_preds: list[dict[str, Any]],
    vis_top1_by_q: list[tuple[float, float]],
    bm25_top1_by_q: list[float],
    ocr_by_id: dict[str, str],
    path_by_rel: dict[str, Path],
    qa_root: Path,
    *,
    run_vlm_verify: bool = True,
) -> tuple[list[dict[str, Any]], list[float], list[float]]:
    signals: list[dict[str, Any]] = []
    a1_lats: list[float] = []
    a2_lats: list[float] = []
    for idx, (it, cands, pred_row) in enumerate(zip(items, cands_by_q, ans_preds)):
        ocrs = [ocr_by_id.get(c.source_id, "") for c in cands]
        suff_lbl = "unknown"
        ver_lbl = "unknown"
        lat_s = lat_v = 0.0
        if run_vlm_verify and cands:
            imgs = [
                Image.open(path_by_rel[c.source_id] if c.source_id in path_by_rel else qa_root / c.source_id).convert(
                    "RGB"
                )
                for c in cands
            ]
            suff_lbl, ver_lbl, lat_s, lat_v = rt.verify_evidence_labels(
                question_vi=it["question"],
                candidate_answer=pred_row["pred_answer"],
                images=imgs,
                ocr_snippets=ocrs,
            )
            a1_lats.append(lat_s)
            a2_lats.append(lat_v)

        top1_v, margin_v = vis_top1_by_q[idx]
        sig = build_selective_signal(
            question_vi=it["question"],
            ocr_snippets=ocrs,
            retrieval_signals={"top1_visual": top1_v, "visual_margin": margin_v, "bm25_top1": bm25_top1_by_q[idx]},
            source_count=len({c.source_id for c in cands}),
            mean_logprob=pred_row.get("mean_logprob"),
            sufficiency_label=suff_lbl,
            verification_label=ver_lbl,
        )
        signals.append(
            {
                "question_id": str(it["question_id"]),
                **sig,
                "a1_latency_ms": round(lat_s, 1),
                "a2_latency_ms": round(lat_v, 1),
            }
        )
    return signals, a1_lats, a2_lats


def _prepare_gallery_and_rankings(
    rt: AIRuntime,
    qa_items: list[dict[str, Any]],
    qa_root: Path,
    ocr_cache_path: Path,
    *,
    ocr_backend: str,
    max_gallery_images: int,
    gallery_seed: int,
    rrf_k: int = 60,
    bm25_top_k: int = 20,
    visual_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> dict[str, Any]:
    all_img_paths = sorted(
        p
        for p in (qa_root / "images").rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    total_avail = len(all_img_paths)
    if len(all_img_paths) > max_gallery_images:
        req_rels = {p for it in qa_items for p in it["image_paths"]}
        req_paths = [p for p in all_img_paths if p.relative_to(qa_root).as_posix() in req_rels]
        dist_paths = [p for p in all_img_paths if p.relative_to(qa_root).as_posix() not in req_rels]
        rng = random.Random(gallery_seed)
        rng.shuffle(dist_paths)
        selected_paths = sorted(
            req_paths + dist_paths[: max(0, max_gallery_images - len(req_paths))],
            key=lambda x: x.relative_to(qa_root).as_posix(),
        )
    else:
        selected_paths = all_img_paths

    gallery_ids = [p.relative_to(qa_root).as_posix() for p in selected_paths]
    path_by_rel = dict(zip(gallery_ids, selected_paths))

    rt.retrieval_encoder()
    rt.qa_adapter()

    ocr_by_id, _spans_by_id, ocr_lats_ms, ocr_meta = build_or_load_ocr_cache(
        gallery_ids, path_by_rel, ocr_cache_path, ocr_backend=ocr_backend
    )
    bm25_index = build_ocr_bm25_index(ocr_by_id)

    t_g0 = time.perf_counter()
    gallery_embs = validate_and_normalize_embeddings(
        rt.retrieval_encoder().encode_images(selected_paths), expected_dim=rt.embedding_dim
    )
    global_index_s = round(time.perf_counter() - t_g0, 2)
    q_embs = validate_and_normalize_embeddings(
        rt.retrieval_encoder().encode_texts([it["question"] for it in qa_items]), expected_dim=rt.embedding_dim
    )

    r0_cands: list[list[EvidenceCandidate]] = []
    r1_cands: list[list[EvidenceCandidate]] = []
    r2_cands: list[list[EvidenceCandidate]] = []
    vis_top1: list[tuple[float, float]] = []
    bm25_top1: list[float] = []
    q_lats_ms: list[float] = []

    for idx, it in enumerate(qa_items):
        tq0 = time.perf_counter()
        g_ids, g_sc = chunked_exact_topk(
            q_embs[idx : idx + 1], gallery_embs, gallery_ids, top_k=min(bm25_top_k, len(gallery_ids))
        )
        c_r0 = make_candidates_from_scores(
            g_ids[0], [float(x) for x in g_sc[0]], "global_visual", ocr_by_id=ocr_by_id, top_n=10
        )
        vis_top1.append((c_r0[0].score if c_r0 else 0.0, (c_r0[0].score - c_r0[1].score) if len(c_r0) > 1 else 0.0))

        bm_hits = bm25_index.search(it["question"], top_k=bm25_top_k)
        c_r1 = [
            EvidenceCandidate(
                evidence_id=doc_id,
                source_id=doc_id,
                score=round(float(sc), 6),
                rank=r,
                modality="ocr_bm25",
                parent_id=doc_id,
                text_snippet=ocr_by_id.get(doc_id, "")[:200],
            )
            for r, (doc_id, sc) in enumerate(bm_hits[:10], start=1)
        ]
        bm25_top1.append(c_r1[0].score if c_r1 else 0.0)

        rrf_hits = hybrid_retrieve_rrf(
            it["question"],
            g_ids[0],
            bm25_index,
            rrf_k=rrf_k,
            top_n=10,
            bm25_top_k=bm25_top_k,
            visual_weight=visual_weight,
            bm25_weight=bm25_weight,
        )
        c_r2 = [
            EvidenceCandidate(
                evidence_id=doc_id,
                source_id=doc_id,
                score=round(float(sc), 6),
                rank=r,
                modality="rrf_hybrid",
                parent_id=doc_id,
                text_snippet=ocr_by_id.get(doc_id, "")[:200],
            )
            for r, (doc_id, sc) in enumerate(rrf_hits, start=1)
        ]
        q_lats_ms.append((time.perf_counter() - tq0) * 1000.0)
        r0_cands.append(c_r0)
        r1_cands.append(c_r1)
        r2_cands.append(c_r2)

    return {
        "total_avail": total_avail,
        "gallery_ids": gallery_ids,
        "path_by_rel": path_by_rel,
        "gallery_embs": gallery_embs,
        "q_embs": q_embs,
        "ocr_by_id": ocr_by_id,
        "ocr_lats_ms": ocr_lats_ms,
        "ocr_meta": ocr_meta,
        "bm25_index": bm25_index,
        "global_index_s": global_index_s,
        "q_lats_ms": q_lats_ms,
        "r0_cands": r0_cands,
        "r1_cands": r1_cands,
        "r2_cands": r2_cands,
        "vis_top1": vis_top1,
        "bm25_top1": bm25_top1,
    }


def _evaluate_selective_variant(
    label: str,
    feature_keys: list[str],
    fit_sigs: list[dict[str, Any]],
    fit_y: list[int],
    cal_sigs: list[dict[str, Any]],
    cal_y: list[int],
    cal_rows: list[dict[str, Any]],
    eval_sigs: list[dict[str, Any]],
    eval_y: list[int],
    eval_rows: list[dict[str, Any]],
    missing_refused: int,
    *,
    lock: ReleaseLock,
    fit_split_label: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    policy = SelectiveAnswerPolicy.fit_logistic_calibrated(
        fit_sigs,
        fit_y,
        feature_keys=feature_keys,
        min_coverage=THRESHOLDS["answerable_coverage_min"],
        target_refusal_rate=THRESHOLDS["refusal_acc_min"],
    )
    cal_probs = [policy.score(s) for s in cal_sigs]
    eval_probs = [policy.score(s) for s in eval_sigs]
    eval_cand_bin = [1.0 if (y == 0 or float(r["anls"]) < 0.5) else 0.0 for y, r in zip(eval_y, eval_rows)]
    eval_cand_cont = [1.0 if y == 0 else (1.0 - float(r["anls"])) for y, r in zip(eval_y, eval_rows)]
    cal_losses_bin = [1.0 if (y == 0 or float(r["anls"]) < 0.5) else 0.0 for y, r in zip(cal_y, cal_rows)]

    rc_bin = compute_risk_coverage(eval_probs, eval_cand_bin)
    rc_cont = compute_risk_coverage(eval_probs, eval_cand_cont)
    cal_metrics = compute_ece_and_brier(eval_probs, eval_y)
    crc = fit_conformal_risk_threshold(cal_probs, cal_losses_bin, alpha=0.25, bound_b=1.0)
    # Use CRC threshold only when feasible; else calibrated fit threshold.
    thr = crc["threshold"] if crc["feasible"] else policy.threshold
    e_pos = [p >= thr for p, y in zip(eval_probs, eval_y) if y == 1]
    e_neg = [p >= thr for p, y in zip(eval_probs, eval_y) if y == 0]
    cov = sum(1 for ok in e_pos if ok) / max(len(e_pos), 1)
    neg_ref = sum(1 for ok in e_neg if not ok) / max(len(e_neg), 1)
    comb_ref = (sum(1 for ok in e_neg if not ok) + missing_refused) / max(len(e_neg) + 5, 1)
    acc_anls = [float(r["anls"]) for r, p, y in zip(eval_rows, eval_probs, eval_y) if y == 1 and p >= thr]
    false_ans = sum(1 for p, y in zip(eval_probs, eval_y) if y == 0 and p >= thr) / max(
        sum(1 for y in eval_y if y == 0), 1
    )

    report = {
        "variant": label,
        "feature_keys": feature_keys,
        "threshold_used": round(float(thr), 4),
        "fit_threshold": policy.threshold,
        "crc": crc,
        "calibration": cal_metrics,
        "risk_coverage_bin": rc_bin,
        "risk_coverage_cont": rc_cont,
        "eval_answerable_coverage": round(cov, 4),
        "eval_verified_neg_refusal": round(neg_ref, 4),
        "eval_combined_refusal": round(comb_ref, 4),
        "accepted_answer_avg_anls": round(sum(acc_anls) / max(len(acc_anls), 1), 4),
        "false_answer_rate": round(false_ans, 4),
    }
    sel_payload = {
        "enabled": True,
        "variant": label,
        "fit_split": fit_split_label,
        "threshold": round(float(thr), 4),
        "bias": policy.bias,
        "feature_schema": list(feature_keys),
        "weights": policy.weights,
        "model_revision": lock.qa.model_revision,
        "adapter_sha256": lock.qa.adapter.sha256 if lock.qa.adapter else None,
    }
    sel_payload["policy_sha256"] = canonical_json_sha256(sel_payload)
    return report, sel_payload


def run_rag_ablation_suite(
    rt: AIRuntime,
    torch_mod: Any,
    lock: ReleaseLock,
    work_dir: Path,
    *,
    dataset_substr: str = "vms-qlora-corpus-v2",
    split_filename: str = "dev_60.jsonl",
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    """Run Task 1 + Task 2 (OCR) + Task 3 counterfactuals strictly on dev_60."""
    data_file = find_input_file(split_filename, dataset_substr)
    items = normalize_qa_items(
        [json.loads(ln) for ln in data_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    )
    items = enrich_answer_sources_from_raw(items, data_file.parent)
    ds_hashes = {"dev_60_jsonl": sha256_file(data_file)}

    prep = _prepare_gallery_and_rankings(
        rt,
        items,
        data_file.parent,
        work_dir / "ocr_cache_v3_dev_60_easyocr.json",
        ocr_backend="easyocr",
        max_gallery_images=250,
        gallery_seed=42,
    )
    print(
        f"[rag] gallery_and_easyocr_done imgs={len(prep['gallery_ids'])} ocr_s={prep['ocr_meta']['index_time_s']} siglip_s={prep['global_index_s']}",
        flush=True,
    )
    gallery_ids = prep["gallery_ids"]
    path_by_rel = prep["path_by_rel"]
    ocr_by_id = prep["ocr_by_id"]
    r0_cands, r1_cands, r2_cands = prep["r0_cands"], prep["r1_cands"], prep["r2_cands"]

    # 1. OCR Head-to-Head on IDENTICAL unique GT images of dev_60 (113 imgs).
    gt_union = sorted({p for it in items for p in it["image_paths"] if p in path_by_rel})
    ocr_bench = run_ocr_backend_benchmark(
        gt_union,
        path_by_rel,
        items,
        work_dir,
        easyocr_texts=ocr_by_id,
        easyocr_lats_ms=prep["ocr_lats_ms"][: len(gt_union)] if prep["ocr_lats_ms"] else [],
        easyocr_device="cuda",
    )
    print(
        f"[rag] ocr_bench_done imgs={len(gt_union)} paddle_status={ocr_bench['paddleocr_status']} winner={ocr_bench['recommended_backend']}",
        flush=True,
    )

    # 2. Same-V0 QA across R0 (global visual), R1 (OCR-BM25), R2 (hybrid RRF) — ZERO hardcoding!
    oracle_cands = [
        [
            EvidenceCandidate(
                evidence_id=p,
                source_id=p,
                score=1.0,
                rank=r,
                modality="oracle",
                parent_id=p,
                text_snippet=ocr_by_id.get(p, "")[:200],
            )
            for r, p in enumerate(it["image_paths"], start=1)
        ]
        for it in items
    ]
    oracle_preds, oracle_meta = _eval_v0_qa(
        rt, items, oracle_cands, path_by_rel, data_file.parent, group_name="oracle_qa_s", qa_mode="QA-S"
    )
    oracle_by_qid = {r["question_id"]: r["anls"] for r in oracle_preds}
    print(f"[rag] oracle_done anls={summarize_qa_predictions(oracle_preds)['overall']['ANLS']}", flush=True)

    r0_k3 = [c[:3] for c in r0_cands]
    r1_k3 = [c[:3] for c in r1_cands]
    r2_k3 = [c[:3] for c in r2_cands]

    v0_r0_preds, v0_r0_meta = _eval_v0_qa(
        rt,
        items,
        r0_k3,
        path_by_rel,
        data_file.parent,
        group_name="v0_r0_global_k3",
        qa_mode="QA-C0",
        oracle_by_qid=oracle_by_qid,
    )
    v0_r1_preds, v0_r1_meta = _eval_v0_qa(
        rt,
        items,
        r1_k3,
        path_by_rel,
        data_file.parent,
        group_name="v0_r1_bm25_k3",
        qa_mode="QA-C1",
        oracle_by_qid=oracle_by_qid,
    )
    v0_r2_k3_preds, v0_r2_k3_meta = _eval_v0_qa(
        rt,
        items,
        r2_k3,
        path_by_rel,
        data_file.parent,
        group_name="v0_r2_rrf_k3",
        qa_mode="QA-C1",
        oracle_by_qid=oracle_by_qid,
    )
    print(
        f"[rag] r0_r1_r2_done r0={summarize_qa_predictions(v0_r0_preds)['overall']['ANLS']} r1={summarize_qa_predictions(v0_r1_preds)['overall']['ANLS']} r2={summarize_qa_predictions(v0_r2_k3_preds)['overall']['ANLS']}",
        flush=True,
    )

    ret_ablation = {
        "R0_global_visual_k3": _evaluate_candidate_rankings(items, r0_cands, r0_k3),
        "R1_ocr_bm25_k3": _evaluate_candidate_rankings(items, r1_cands, r1_k3),
        "R2_rrf_hybrid_k3": _evaluate_candidate_rankings(items, r2_cands, r2_k3),
    }

    # 3. Evidence selection comparison on R2 + EXACT SAME V0 QA (dev_60 ONLY!).
    sel_policies: dict[str, tuple[list[list[EvidenceCandidate]], list[dict[str, Any]], dict[str, Any]]] = {}
    sel_policies["fixed_k3"] = (r2_k3, v0_r2_k3_preds, v0_r2_k3_meta)
    for pol in ("fixed_k2", "fixed_k4", "adaptive_score_ratio", "relevance_aware_rrf"):
        feed = [
            select_candidates_by_policy(c, it["question"], policy=pol, ocr_by_id=ocr_by_id)
            for c, it in zip(r2_cands, items)
        ]
        p_rows, p_meta = _eval_v0_qa(
            rt,
            items,
            feed,
            path_by_rel,
            data_file.parent,
            group_name=f"v0_r2_{pol}",
            qa_mode="QA-C1",
            oracle_by_qid=oracle_by_qid,
        )
        sel_policies[pol] = (feed, p_rows, p_meta)
        ret_ablation[f"R2_{pol}"] = _evaluate_candidate_rankings(items, r2_cands, feed)
        print(f"[rag] sel_policy_done {pol} anls={summarize_qa_predictions(p_rows)['overall']['ANLS']}", flush=True)

    selection_table: dict[str, Any] = {}
    for pol, (feed, p_rows, p_meta) in sel_policies.items():
        sm = summarize_qa_predictions(p_rows)
        selection_table[pol] = {
            "overall": sm["overall"],
            "single_ANLS": sm["single"]["ANLS"],
            "multi_ANLS": sm["multi"]["ANLS"],
            "avg_images": round(sum(len(f) for f in feed) / max(len(feed), 1), 2),
            "all_required_recall_at_feed": ret_ablation["R2_rrf_hybrid_k3" if pol == "fixed_k3" else f"R2_{pol}"][
                "all_required_recall_at_feed"
            ],
            "evidence_precision_at_feed": ret_ablation["R2_rrf_hybrid_k3" if pol == "fixed_k3" else f"R2_{pol}"][
                "evidence_precision_at_feed"
            ],
            "meta": p_meta,
        }

    # Pick winner strictly on dev_60 end-to-end ANLS (tie-break: AllReq@feed, fewer images).
    winner_pol = max(
        selection_table.keys(),
        key=lambda k: (
            selection_table[k]["overall"]["ANLS"],
            selection_table[k]["all_required_recall_at_feed"],
            -selection_table[k]["avg_images"],
        ),
    )
    active_cands, active_preds, active_meta = sel_policies[winner_pol]
    # Also allow R0 or R1 to win honestly if R2 does not beat them on end-to-end ANLS.
    strategy_candidates = {
        "r0_global_visual": (r0_k3, v0_r0_preds, v0_r0_meta, "fixed_k3", "dense", 3),
        "r1_ocr_bm25": (r1_k3, v0_r1_preds, v0_r1_meta, "fixed_k3", "bm25", 3),
        "r2_rrf_hybrid": (
            active_cands,
            active_preds,
            active_meta,
            winner_pol,
            "hybrid",
            int(round(selection_table[winner_pol]["avg_images"])),
        ),
    }
    winner_strat = max(
        strategy_candidates.keys(),
        key=lambda s: summarize_qa_predictions(strategy_candidates[s][1])["overall"]["ANLS"],
    )
    active_cands, active_preds, active_meta, winner_sel_pol, winner_mode, winner_top_k = strategy_candidates[
        winner_strat
    ]
    winner_top_k = 2 if winner_sel_pol == "fixed_k2" else (4 if winner_sel_pol == "fixed_k4" else 3)

    # 4. Paired Counterfactual Diagnostics on dev_60:
    # (3) Retrieved relevant only (distractors removed — diagnosis ONLY, reuse oracle/active when identical!).
    rel_only_preds: list[dict[str, Any]] = []
    rel_eval_idx: list[int] = []
    rel_eval_items: list[dict[str, Any]] = []
    rel_eval_cands: list[list[EvidenceCandidate]] = []
    for i, (it, cands) in enumerate(zip(items, active_cands)):
        gt_set = set(it["image_paths"])
        rel = [c for c in cands if c.source_id in gt_set]
        if not rel:
            # Missing all sources: cannot run image QA on empty evidence.
            rel_only_preds.append({**active_preds[i], "suite_group": "cf_rel_only_empty_miss"})
        elif {c.source_id for c in rel} == gt_set:
            rel_only_preds.append({**oracle_preds[i], "suite_group": "cf_rel_only_reused_oracle"})
        elif len(rel) == len(cands):
            rel_only_preds.append({**active_preds[i], "suite_group": "cf_rel_only_reused_active"})
        else:
            rel_only_preds.append({})
            rel_eval_idx.append(i)
            rel_eval_items.append(it)
            rel_eval_cands.append(rel)
    if rel_eval_items:
        new_rel_preds, _ = _eval_v0_qa(
            rt,
            rel_eval_items,
            rel_eval_cands,
            path_by_rel,
            data_file.parent,
            group_name="cf_rel_only_no_distractors",
            qa_mode="QA-S",
            oracle_by_qid=oracle_by_qid,
        )
        for pos, row in zip(rel_eval_idx, new_rel_preds):
            rel_only_preds[pos] = row

    # (4) Resolution budget counterfactual on identical retrieved evidence (0.8M vs 1.2M vs 1.8M).
    res_low_preds, res_low_meta = _eval_v0_qa(
        rt,
        items,
        active_cands,
        path_by_rel,
        data_file.parent,
        group_name="cf_res_0p8m",
        qa_mode="QA-C1",
        total_pixel_budget=800_000,
        oracle_by_qid=oracle_by_qid,
        return_logprobs=False,
    )
    res_high_preds, res_high_meta = _eval_v0_qa(
        rt,
        items,
        active_cands,
        path_by_rel,
        data_file.parent,
        group_name="cf_res_1p8m",
        qa_mode="QA-C1",
        total_pixel_budget=1_800_000,
        oracle_by_qid=oracle_by_qid,
        return_logprobs=False,
    )
    print(
        f"[rag] counterfactuals_done res0p8={summarize_qa_predictions(res_low_preds)['overall']['ANLS']} res1p8={summarize_qa_predictions(res_high_preds)['overall']['ANLS']}",
        flush=True,
    )

    # 5. Verified negatives + missing evidence + Selective Answering (A0, A1, A2_fast, A2_full, A3_crc).
    neg_pairs = _select_verified_negatives(
        items, prep["q_embs"], prep["gallery_embs"], gallery_ids, ocr_by_id, max_items=10
    )
    neg_items = [x[0] for x in neg_pairs]
    neg_cands = [[x[1]] for x in neg_pairs]
    neg_preds, _ = _eval_v0_qa(
        rt, neg_items, neg_cands, path_by_rel, data_file.parent, group_name="negative_verified", qa_mode="QA-C1"
    )
    for row, (_, _, meta) in zip(neg_preds, neg_pairs):
        row["negative_verification"] = meta

    missing_refused = 0
    for _ in range(5):
        rm = rt.answer_qa(question_vi="không có bằng chứng", images=[], evidence=[], qa_mode="QA-C1")
        if rm.status == "insufficient_evidence" and not rm.cited_evidence_ids:
            missing_refused += 1

    pos_sigs, a1_lats, a2_lats = _collect_verification_signals(
        rt,
        items,
        active_cands,
        active_preds,
        prep["vis_top1"],
        prep["bm25_top1"],
        ocr_by_id,
        path_by_rel,
        data_file.parent,
        run_vlm_verify=True,
    )
    neg_vis = [(m["visual_sim"], 0.0) for _, _, m in neg_pairs]
    neg_bm25 = [float((prep["bm25_index"].search(it["question"], top_k=1) or [("", 0.0)])[0][1]) for it in neg_items]
    neg_sigs, _, _ = _collect_verification_signals(
        rt,
        neg_items,
        neg_cands,
        neg_preds,
        neg_vis,
        neg_bm25,
        ocr_by_id,
        path_by_rel,
        data_file.parent,
        run_vlm_verify=True,
    )
    for r, s in zip(active_preds, pos_sigs):
        r["signals"] = s
    for r, s in zip(neg_preds, neg_sigs):
        r["signals"] = s

    fit_idx, cal_idx, eval_idx = build_connected_component_splits(items, fractions=(0.4, 0.3, 0.3), seed=42)
    n_neg = len(neg_sigs)
    n_fit_neg = max(1, n_neg // 3)
    n_cal_neg = max(1, n_neg // 3)
    fit_sigs = [pos_sigs[i] for i in fit_idx] + neg_sigs[:n_fit_neg]
    fit_y = [1] * len(fit_idx) + [0] * n_fit_neg
    cal_sigs = [pos_sigs[i] for i in cal_idx] + neg_sigs[n_fit_neg : n_fit_neg + n_cal_neg]
    cal_y = [1] * len(cal_idx) + [0] * n_cal_neg
    cal_rows = [active_preds[i] for i in cal_idx] + neg_preds[n_fit_neg : n_fit_neg + n_cal_neg]
    eval_sigs = [pos_sigs[i] for i in eval_idx] + neg_sigs[n_fit_neg + n_cal_neg :]
    eval_y = [1] * len(eval_idx) + [0] * (n_neg - n_fit_neg - n_cal_neg)
    eval_rows = [active_preds[i] for i in eval_idx] + neg_preds[n_fit_neg + n_cal_neg :]

    eval_cand_bin = [1.0 if (y == 0 or float(r["anls"]) < 0.5) else 0.0 for y, r in zip(eval_y, eval_rows)]
    a1_eval_confs = [0.5 * s["ocr_overlap"] + 0.5 * max(0.0, s["top1_visual"]) for s in eval_sigs]
    a1_rc = compute_risk_coverage(a1_eval_confs, eval_cand_bin)

    a2_fast_rep, a2_fast_export = _evaluate_selective_variant(
        "a2_fast",
        _FAST_FEATURE_KEYS,
        fit_sigs,
        fit_y,
        cal_sigs,
        cal_y,
        cal_rows,
        eval_sigs,
        eval_y,
        eval_rows,
        missing_refused,
        lock=lock,
        fit_split_label="dev_60_disjoint_fit",
    )
    a2_full_rep, a2_full_export = _evaluate_selective_variant(
        "a2_full",
        _FULL_FEATURE_KEYS,
        fit_sigs,
        fit_y,
        cal_sigs,
        cal_y,
        cal_rows,
        eval_sigs,
        eval_y,
        eval_rows,
        missing_refused,
        lock=lock,
        fit_split_label="dev_60_disjoint_fit",
    )

    # Export both A2 candidates for honest promotion (prefer a2_fast if both meet refusal>=0.90 & cov>=0.85).
    fast_ok = (
        a2_fast_rep["eval_combined_refusal"] >= THRESHOLDS["refusal_acc_min"]
        and a2_fast_rep["eval_answerable_coverage"] >= THRESHOLDS["answerable_coverage_min"]
    )
    chosen_sel_rep, chosen_sel_export = (a2_fast_rep, a2_fast_export) if fast_ok else (a2_full_rep, a2_full_export)
    sel_policy_obj = SelectiveAnswerPolicy(
        weights=chosen_sel_export["weights"], bias=chosen_sel_export["bias"], threshold=chosen_sel_export["threshold"]
    )
    sel_flags_all = [sel_policy_obj.should_answer(s)[0] for s in pos_sigs]

    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "selective_policy_export.json").write_text(
        json.dumps(
            {"recommended": chosen_sel_export, "a2_fast": a2_fast_export, "a2_full": a2_full_export},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Counterfactual attribution table on dev_60.
    cf_report = attribute_counterfactual_gaps(
        items,
        oracle_preds=oracle_preds,
        rag_preds=active_preds,
        rel_only_preds=rel_only_preds,
        res_low_preds=res_low_preds,
        res_high_preds=res_high_preds,
        selective_flags=sel_flags_all,
        cands_by_q=active_cands,
    )

    oracle_sum = summarize_qa_predictions(oracle_preds)
    r0_sum = summarize_qa_predictions(v0_r0_preds)
    r1_sum = summarize_qa_predictions(v0_r1_preds)
    r2_k3_sum = summarize_qa_predictions(v0_r2_k3_preds)
    active_sum = summarize_qa_predictions(active_preds)
    paired_vs_r0 = compute_paired_bootstrap_ci(
        [r["anls"] for r in active_preds], [r["anls"] for r in v0_r0_preds], seed=42
    )
    paired_r2_vs_r0 = compute_paired_bootstrap_ci(
        [r["anls"] for r in v0_r2_k3_preds], [r["anls"] for r in v0_r0_preds], seed=42
    )
    paired_rel_vs_active = compute_paired_bootstrap_ci(
        [r["anls"] for r in rel_only_preds], [r["anls"] for r in active_preds], seed=42
    )
    active_ret_key = {
        "r0_global_visual": "R0_global_visual_k3",
        "r1_ocr_bm25": "R1_ocr_bm25_k3",
        "r2_rrf_hybrid": "R2_rrf_hybrid_k3" if winner_sel_pol == "fixed_k3" else f"R2_{winner_sel_pol}",
    }[winner_strat]
    active_ret = ret_ablation[active_ret_key]

    gates = [
        gate(
            "evidence_recall_at_5_active",
            active_ret["recall_at_5"] >= THRESHOLDS["evidence_recall5_min"],
            active_ret["recall_at_5"],
            THRESHOLDS["evidence_recall5_min"],
            note=f"strategy={winner_strat}/{winner_sel_pol} key={active_ret_key}",
        ),
        gate(
            "rag_anls_min",
            active_sum["overall"]["ANLS"] >= THRESHOLDS["rag_anls_min"],
            active_sum["overall"]["ANLS"],
            THRESHOLDS["rag_anls_min"],
            note=f"winner={winner_strat}/{winner_sel_pol} vs R0_k3={r0_sum['overall']['ANLS']} delta={paired_vs_r0['mean_delta']:+.4f} CI95=[{paired_vs_r0['ci_low']:+.4f},{paired_vs_r0['ci_high']:+.4f}]",
        ),
        gate(
            "oracle_qa_anls_vs_ref",
            oracle_sum["overall"]["ANLS"] >= 0.7004 - THRESHOLDS["max_oracle_anls_drop_pp"],
            oracle_sum["overall"]["ANLS"],
            round(0.7004 - THRESHOLDS["max_oracle_anls_drop_pp"], 4),
        ),
        gate(
            "verified_negative_refusal_accuracy",
            chosen_sel_rep["eval_combined_refusal"] >= THRESHOLDS["refusal_acc_min"],
            chosen_sel_rep["eval_combined_refusal"],
            THRESHOLDS["refusal_acc_min"],
        ),
        gate(
            "answerable_coverage_min",
            chosen_sel_rep["eval_answerable_coverage"] >= THRESHOLDS["answerable_coverage_min"],
            chosen_sel_rep["eval_answerable_coverage"],
            THRESHOLDS["answerable_coverage_min"],
        ),
        gate(
            "rag_schema_valid_rate",
            active_sum["overall"]["schema_valid_rate"] >= THRESHOLDS["schema_valid_min"],
            active_sum["overall"]["schema_valid_rate"],
            THRESHOLDS["schema_valid_min"],
        ),
        gate(
            "semantic_claim_support",
            None,
            "unannotated_not_evaluated",
            None,
            note="ViInfographicVQA lacks claim-level span annotations.",
        ),
    ]
    section = {
        "split_label": "dev_60_disjoint",
        "is_regression_only_observed": False,
        "qwen3_vl_spatial_factor": rt.qa_adapter().grid_spec.spatial_factor,
        "gallery_images_used": len(gallery_ids),
        "gallery_images_available": prep["total_avail"],
        "ocr_cache": prep["ocr_meta"],
        "ocr_backend_benchmark": ocr_bench,
        "retrieval_ablation": ret_ablation,
        "same_v0_strategy_comparison": {
            "R0_global_visual_k3": {
                "summary": r0_sum["overall"],
                "single": r0_sum["single"]["ANLS"],
                "multi": r0_sum["multi"]["ANLS"],
                "meta": v0_r0_meta,
            },
            "R1_ocr_bm25_k3": {
                "summary": r1_sum["overall"],
                "single": r1_sum["single"]["ANLS"],
                "multi": r1_sum["multi"]["ANLS"],
                "meta": v0_r1_meta,
            },
            "R2_rrf_hybrid_k3": {
                "summary": r2_k3_sum["overall"],
                "single": r2_k3_sum["single"]["ANLS"],
                "multi": r2_k3_sum["multi"]["ANLS"],
                "meta": v0_r2_k3_meta,
            },
            "paired_r2_k3_vs_r0_k3": paired_r2_vs_r0,
        },
        "selection_policy_comparison_r2": selection_table,
        "selected_winner": {
            "strategy": winner_strat,
            "mode": winner_mode,
            "selection_policy": winner_sel_pol,
            "top_k": winner_top_k,
            "ocr_backend": ocr_bench["recommended_backend"],
            "meta": active_meta,
        },
        "resolution_budget_ablation": {
            "budget_0p8m": {"summary": summarize_qa_predictions(res_low_preds)["overall"], "meta": res_low_meta},
            "budget_1p2m": {"summary": active_sum["overall"], "meta": active_meta},
            "budget_1p8m": {"summary": summarize_qa_predictions(res_high_preds)["overall"], "meta": res_high_meta},
        },
        "counterfactual_analysis": cf_report,
        "paired_rel_only_vs_active": paired_rel_vs_active,
        "oracle_qa_s": oracle_sum,
        "rag_v0_r0_baseline": r0_sum,
        "rag_active": active_sum,
        "paired_bootstrap_vs_r0": paired_vs_r0,
        "error_taxonomy": dict(Counter(r["error_type"] for r in active_preds)),
        "selective_answering": {
            "split_sizes": {
                "fit_pos": len(fit_idx),
                "cal_pos": len(cal_idx),
                "eval_pos": len(eval_idx),
                "fit_neg": n_fit_neg,
                "cal_neg": n_cal_neg,
                "eval_neg": n_neg - n_fit_neg - n_cal_neg,
            },
            "A0_always_answer_risk_bin": round(sum(eval_cand_bin) / max(len(eval_cand_bin), 1), 4),
            "A1_single_conf_aurc_bin": a1_rc["aurc"],
            "A2_fast": a2_fast_rep,
            "A2_full": a2_full_rep,
            "recommended_variant": chosen_sel_export["variant"],
            "recommended_policy_sha256": chosen_sel_export["policy_sha256"],
            "a1_verify_latency": latency_stats(a1_lats),
            "a2_verify_latency": latency_stats(a2_lats),
        },
        "missing_evidence_refused": f"{missing_refused}/5",
    }
    perf = {
        "gallery_images": len(gallery_ids),
        "global_index_s": prep["global_index_s"],
        "ocr_index_s": prep["ocr_meta"]["index_time_s"],
        "query_retrieval_latency": latency_stats(prep["q_lats_ms"]),
    }
    all_preds = (
        oracle_preds
        + v0_r0_preds
        + v0_r1_preds
        + active_preds
        + rel_only_preds
        + res_low_preds
        + res_high_preds
        + neg_preds
    )
    for pol, (_f, p_rows, _m) in sel_policies.items():
        if pol != winner_sel_pol:
            all_preds.extend(p_rows)
    return {"section": section, "gates": gates}, perf, all_preds, ds_hashes


def run_rag_regression_suite(
    rt: AIRuntime,
    torch_mod: Any,
    lock: ReleaseLock,
    work_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    """Run strictly zero-tuning regression on frozen_50 using the locked RuntimePolicy."""
    frozen_qa = find_input_file("frozen_qa.json", "vms-viinfographic-test")
    items = normalize_qa_items(json.loads(frozen_qa.read_text(encoding="utf-8")))
    items = enrich_answer_sources_from_raw(items, frozen_qa.parent)
    ds_hashes = {"frozen_50_json": sha256_file(frozen_qa)}

    rp: RuntimePolicy | None = rt.runtime_policy
    ret_cfg = (rp.retrieval if rp is not None else {}) or {}
    ocr_cfg = (rp.ocr if rp is not None else {}) or {}
    sel_mode = str(ret_cfg.get("strategy", "r2_rrf"))
    sel_pol = str(ret_cfg.get("selection_policy", "fixed_top_k"))
    top_k = int(ret_cfg.get("top_k", 3))
    ocr_backend = str(ocr_cfg.get("backend", "easyocr"))

    prep = _prepare_gallery_and_rankings(
        rt,
        items,
        frozen_qa.parent,
        work_dir / f"ocr_cache_v3_frozen_50_{ocr_backend}.json",
        ocr_backend=ocr_backend,
        max_gallery_images=250,
        gallery_seed=42,
        rrf_k=int(ret_cfg.get("rrf_k", 60)),
        bm25_top_k=int(ret_cfg.get("bm25_top_k", 20)),
        visual_weight=float(ret_cfg.get("visual_weight", 1.0)),
        bm25_weight=float(ret_cfg.get("bm25_weight", 1.0)),
    )
    path_by_rel = prep["path_by_rel"]
    ocr_by_id = prep["ocr_by_id"]

    ranked_map = {
        "r0_global_visual": prep["r0_cands"],
        "r1_ocr_bm25": prep["r1_cands"],
        "r2_rrf": prep["r2_cands"],
        "r2_rrf_hybrid": prep["r2_cands"],
    }
    chosen_ranked = ranked_map.get(sel_mode, prep["r2_cands"])
    active_feed = [
        select_candidates_by_policy(
            c,
            it["question"],
            policy=sel_pol,
            top_k=top_k,
            ocr_by_id=ocr_by_id,
            score_ratio_threshold=float(ret_cfg.get("score_ratio_threshold", 0.85)),
        )
        for c, it in zip(chosen_ranked, items)
    ]
    r0_k3 = [c[:3] for c in prep["r0_cands"]]

    oracle_cands = [
        [
            EvidenceCandidate(
                evidence_id=p,
                source_id=p,
                score=1.0,
                rank=r,
                modality="oracle",
                parent_id=p,
                text_snippet=ocr_by_id.get(p, "")[:200],
            )
            for r, p in enumerate(it["image_paths"], start=1)
        ]
        for it in items
    ]
    oracle_preds, oracle_meta = _eval_v0_qa(
        rt, items, oracle_cands, path_by_rel, frozen_qa.parent, group_name="oracle_qa_s", qa_mode="QA-S"
    )
    oracle_by_qid = {r["question_id"]: r["anls"] for r in oracle_preds}
    v0_r0_preds, v0_r0_meta = _eval_v0_qa(
        rt,
        items,
        r0_k3,
        path_by_rel,
        frozen_qa.parent,
        group_name="v0_r0_global_k3",
        qa_mode="QA-C0",
        oracle_by_qid=oracle_by_qid,
    )
    active_preds, active_meta = _eval_v0_qa(
        rt,
        items,
        active_feed,
        path_by_rel,
        frozen_qa.parent,
        group_name=f"v0_frozen_{sel_mode}_{sel_pol}",
        qa_mode="QA-C1",
        oracle_by_qid=oracle_by_qid,
    )

    neg_pairs = _select_verified_negatives(
        items, prep["q_embs"], prep["gallery_embs"], prep["gallery_ids"], ocr_by_id, max_items=10
    )
    neg_items = [x[0] for x in neg_pairs]
    neg_cands = [[x[1]] for x in neg_pairs]
    neg_preds, _ = _eval_v0_qa(
        rt, neg_items, neg_cands, path_by_rel, frozen_qa.parent, group_name="negative_verified", qa_mode="QA-C1"
    )

    missing_refused = 0
    for _ in range(5):
        rm = rt.answer_qa(question_vi="không có bằng chứng", images=[], evidence=[], qa_mode="QA-C1")
        if rm.status == "insufficient_evidence" and not rm.cited_evidence_ids:
            missing_refused += 1

    # Apply frozen RuntimePolicy selective gate ZERO-TUNING!
    need_vlm = bool(rp and (rp.selective or {}).get("variant", "a2_full") != "a2_fast")
    pos_sigs, a1_lats, a2_lats = _collect_verification_signals(
        rt,
        items,
        active_feed,
        active_preds,
        prep["vis_top1"],
        prep["bm25_top1"],
        ocr_by_id,
        path_by_rel,
        frozen_qa.parent,
        run_vlm_verify=need_vlm,
    )
    neg_vis = [(m["visual_sim"], 0.0) for _, _, m in neg_pairs]
    neg_bm25 = [float((prep["bm25_index"].search(it["question"], top_k=1) or [("", 0.0)])[0][1]) for it in neg_items]
    neg_sigs, _, _ = _collect_verification_signals(
        rt,
        neg_items,
        neg_cands,
        neg_preds,
        neg_vis,
        neg_bm25,
        ocr_by_id,
        path_by_rel,
        frozen_qa.parent,
        run_vlm_verify=need_vlm,
    )
    sel_report: dict[str, Any] = {
        "calibration_mode": "frozen_runtime_policy_zero_tuning",
        "missing_refusal": round(missing_refused / 5.0, 4),
    }
    if rt.selective_policy is not None:
        pos_probs = [rt.selective_policy.score(s) for s in pos_sigs]
        neg_probs = [rt.selective_policy.score(s) for s in neg_sigs]
        thr = rt.selective_policy.threshold
        pos_ans = [p >= thr for p in pos_probs]
        neg_rej = [p < thr for p in neg_probs]
        cov = sum(1 for ok in pos_ans if ok) / max(len(pos_ans), 1)
        neg_ref = sum(1 for ok in neg_rej if ok) / max(len(neg_rej), 1)
        comb_ref = (sum(1 for ok in neg_rej if ok) + missing_refused) / max(len(neg_rej) + 5, 1)
        all_p = pos_probs + neg_probs
        all_y = [1] * len(pos_probs) + [0] * len(neg_probs)
        all_l = [1.0 if float(r["anls"]) < 0.5 else 0.0 for r in active_preds] + [1.0] * len(neg_probs)
        rc = compute_risk_coverage(all_p, all_l)
        sel_report.update(
            {
                "policy_id": rp.policy_id if rp else None,
                "policy_sha256": rp.selective.get("policy_sha256") if rp else None,
                "variant": rp.selective.get("variant") if rp else None,
                "threshold": thr,
                "answerable_coverage": round(cov, 4),
                "verified_neg_refusal": round(neg_ref, 4),
                "combined_refusal": round(comb_ref, 4),
                "risk_coverage_bin": rc,
                "calibration": compute_ece_and_brier(all_p, all_y),
                "a1_verify_latency": latency_stats(a1_lats),
                "a2_verify_latency": latency_stats(a2_lats),
            }
        )
    else:
        cov = 1.0
        comb_ref = missing_refused / max(len(neg_sigs) + 5, 1)

    oracle_sum = summarize_qa_predictions(oracle_preds)
    r0_sum = summarize_qa_predictions(v0_r0_preds)
    active_sum = summarize_qa_predictions(active_preds)
    ret_active = _evaluate_candidate_rankings(items, chosen_ranked, active_feed)
    paired_vs_r0 = compute_paired_bootstrap_ci(
        [r["anls"] for r in active_preds], [r["anls"] for r in v0_r0_preds], seed=42
    )

    gates = [
        gate(
            "evidence_recall_at_5_frozen",
            ret_active["recall_at_5"] >= THRESHOLDS["evidence_recall5_min"],
            ret_active["recall_at_5"],
            THRESHOLDS["evidence_recall5_min"],
        ),
        gate(
            "rag_anls_min",
            active_sum["overall"]["ANLS"] >= THRESHOLDS["rag_anls_min"],
            active_sum["overall"]["ANLS"],
            THRESHOLDS["rag_anls_min"],
            note=f"policy={sel_mode}/{sel_pol} vs R0_k3={r0_sum['overall']['ANLS']} delta={paired_vs_r0['mean_delta']:+.4f} CI95=[{paired_vs_r0['ci_low']:+.4f},{paired_vs_r0['ci_high']:+.4f}]",
        ),
        gate(
            "oracle_qa_anls_vs_g4",
            oracle_sum["overall"]["ANLS"] >= G4_REF["oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"],
            oracle_sum["overall"]["ANLS"],
            round(G4_REF["oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"], 4),
        ),
        gate(
            "verified_negative_refusal_accuracy",
            comb_ref >= THRESHOLDS["refusal_acc_min"],
            round(comb_ref, 4),
            THRESHOLDS["refusal_acc_min"],
        ),
        gate(
            "answerable_coverage_min",
            cov >= THRESHOLDS["answerable_coverage_min"],
            round(cov, 4),
            THRESHOLDS["answerable_coverage_min"],
        ),
        gate(
            "rag_schema_valid_rate",
            active_sum["overall"]["schema_valid_rate"] >= THRESHOLDS["schema_valid_min"],
            active_sum["overall"]["schema_valid_rate"],
            THRESHOLDS["schema_valid_min"],
        ),
        gate(
            "semantic_claim_support",
            None,
            "unannotated_not_evaluated",
            None,
            note="ViInfographicVQA lacks claim-level span annotations.",
        ),
    ]
    section = {
        "split_label": "frozen_50_observed_regression_only",
        "is_regression_only_observed": True,
        "runtime_policy_id": rp.policy_id if rp else None,
        "effective_config": {
            "strategy": sel_mode,
            "selection_policy": sel_pol,
            "top_k": top_k,
            "ocr_backend": ocr_backend,
            "patch_multiple": rt.effective_qa_config.patch_multiple,
        },
        "gallery_images_used": len(prep["gallery_ids"]),
        "ocr_cache": prep["ocr_meta"],
        "retrieval_metrics_active": ret_active,
        "oracle_qa_s": oracle_sum,
        "rag_v0_r0_baseline": r0_sum,
        "rag_active": active_sum,
        "active_meta": active_meta,
        "v0_r0_meta": v0_r0_meta,
        "oracle_meta": oracle_meta,
        "paired_bootstrap_vs_r0": paired_vs_r0,
        "error_taxonomy": dict(Counter(r["error_type"] for r in active_preds)),
        "selective_answering": sel_report,
        "missing_evidence_refused": f"{missing_refused}/5",
    }
    perf = {
        "gallery_images": len(prep["gallery_ids"]),
        "global_index_s": prep["global_index_s"],
        "ocr_index_s": prep["ocr_meta"]["index_time_s"],
        "query_retrieval_latency": latency_stats(prep["q_lats_ms"]),
    }
    return {"section": section, "gates": gates}, perf, oracle_preds + v0_r0_preds + active_preds + neg_preds, ds_hashes
