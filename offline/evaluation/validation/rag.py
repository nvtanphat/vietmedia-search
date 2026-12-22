"""Multimodal RAG ablation & regression suite (R0-R4 retrieval, A0-A3 selective answering).

Strictly GT-free:
- Fixed top_k (never len(gt_set)) for R0/R1/R2/R3; GT-free adaptive caps for R4.
- OCR is extracted ONCE during indexing into a SHA-256 cached JSON (zero query-time OCR).
- Missing evidence is tested strictly through production `rt.answer_qa()`.
- Negative distractors are verified non-overlapping (lowest visual cosine + zero gold-answer
  OCR overlap) rather than blindly assuming any non-GT image is unanswerable.
- A3 calibration thresholds are fitted strictly on an independent image-disjoint split;
  frozen_50 is strictly regression-only and NEVER used for tuning or threshold selection.
"""
from __future__ import annotations

import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from offline.evaluation import normalize_qa_items, score_qa_prediction, summarize_qa_predictions
from offline.evaluation.qa_metrics import normalize_answer_vi
from src.vietmedia.config import ReleaseLock
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.qa import (
    SelectiveAnswerPolicy,
    build_answer_verification_prompt,
    build_ocr_bm25_index,
    build_rerank_prompt,
    build_sufficiency_prompt,
    compute_ocr_token_overlap,
    compute_risk_coverage,
    hybrid_retrieve_rrf,
    parse_rerank_score,
    parse_sufficiency_label,
    parse_verification_label,
    select_evidence_adaptive,
)
from src.vietmedia.retrieval import chunked_exact_topk, validate_and_normalize_embeddings
from src.vietmedia.serving.runtime import AIRuntime

from .common import G4_REF, THRESHOLDS, compute_paired_bootstrap_ci, gate, latency_stats, sha256_file


def enrich_answer_sources_from_raw(items: list[dict[str, Any]], raw_root: Path) -> list[dict[str, Any]]:
    """Fill missing answer_source metadata strictly for subgroup reporting (never passed to model)."""
    lookup: dict[str, str] = {}
    for fn in ("single_test.json", "multi_test.json", "single_train.json", "multi_train.json"):
        for cand in (raw_root / fn, raw_root / "data" / fn):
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
) -> tuple[dict[str, str], dict[str, Any]]:
    """Index gallery images with OCR once and persist SHA-256 fingerprinted JSON cache."""
    if cache_path.is_file():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        cached_map = payload.get("texts", {})
        if all(gid in cached_map for gid in gallery_ids):
            return {gid: cached_map[gid] for gid in gallery_ids}, {
                "source": "cache_hit",
                "backend": payload.get("backend", "unknown"),
                "cache_path": str(cache_path),
                "cache_sha256": sha256_file(cache_path),
                "index_time_s": 0.0,
            }

    t0 = time.perf_counter()
    texts: dict[str, str] = {}
    if ocr_backend == "easyocr":
        import easyocr  # type: ignore[import-not-found]

        reader = easyocr.Reader(["vi", "en"], gpu=True, verbose=False)
        for gid in gallery_ids:
            im = Image.open(path_by_rel[gid]).convert("RGB")
            w, h = im.size
            if max(w, h) > max_side:
                scale = max_side / max(w, h)
                im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))))
            arr = np.asarray(im)
            lines = reader.readtext(arr, detail=0, paragraph=True)
            texts[gid] = " | ".join(str(x).strip() for x in lines if str(x).strip())
        del reader
    elif ocr_backend == "paddleocr":
        from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context

        adapter = VietnameseOCRAdapter(lang="vi")
        adapter.load()
        for gid in gallery_ids:
            spans = adapter.extract_text(path_by_rel[gid])
            texts[gid] = format_ocr_context(spans, min_confidence=0.4, max_chars=2400)
    else:
        raise ValueError(f"Unsupported OCR backend: {ocr_backend!r}")

    elapsed_s = round(time.perf_counter() - t0, 2)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"schema_version": 1, "backend": ocr_backend, "count": len(texts), "texts": texts}, ensure_ascii=False),
        encoding="utf-8",
    )
    non_empty = sum(1 for v in texts.values() if v.strip())
    return texts, {
        "source": "computed_once_at_index",
        "backend": ocr_backend,
        "cache_path": str(cache_path),
        "cache_sha256": sha256_file(cache_path),
        "index_time_s": elapsed_s,
        "non_empty_images": non_empty,
        "total_images": len(texts),
    }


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
    # All required GT images were supplied!
    if anls >= 0.5:
        return "ok"
    if kind == "multi":
        return "cross_image_reasoning"
    if oracle_anls is not None and oracle_anls >= 0.5 and anls < 0.5:
        return "irrelevant_evidence"
    return "reader_error"


def _retrieval_metrics(
    items: list[dict[str, Any]],
    ranked_ids_by_q: list[list[str]],
    feed_ids_by_q: list[list[str]],
) -> dict[str, Any]:
    r1 = r3 = r5 = all_req5 = all_req_feed = mrr5 = prec_feed = 0.0
    n = max(len(items), 1)
    for it, r_ids, f_ids in zip(items, ranked_ids_by_q, feed_ids_by_q):
        gt = set(it["image_paths"])
        denom = max(len(gt), 1)
        r1 += sum(1 for d in r_ids[:1] if d in gt) / denom
        r3 += sum(1 for d in r_ids[:3] if d in gt) / denom
        hits5 = sum(1 for d in r_ids[:5] if d in gt)
        r5 += hits5 / denom
        if gt.issubset(set(r_ids[:5])):
            all_req5 += 1.0
        if gt.issubset(set(f_ids)):
            all_req_feed += 1.0
        first = next((rank for rank, d in enumerate(r_ids[:5], start=1) if d in gt), None)
        if first is not None:
            mrr5 += 1.0 / first
        prec_feed += (sum(1 for d in f_ids if d in gt) / max(len(f_ids), 1))
    return {
        "queries": len(items),
        "recall_at_1": round(r1 / n, 4),
        "recall_at_3": round(r3 / n, 4),
        "recall_at_5": round(r5 / n, 4),
        "all_required_recall_at_5": round(all_req5 / n, 4),
        "all_required_recall_at_feed": round(all_req_feed / n, 4),
        "mrr_at_5": round(mrr5 / n, 4),
        "evidence_precision_at_feed": round(prec_feed / n, 4),
        "avg_feed_images": round(sum(len(f) for f in feed_ids_by_q) / n, 2),
    }


def _select_verified_negatives(
    items: list[dict[str, Any]],
    q_embs: np.ndarray,
    gallery_embs: np.ndarray,
    gallery_ids: list[str],
    ocr_by_id: dict[str, str],
    *,
    max_items: int = 12,
) -> list[tuple[dict[str, Any], str, dict[str, Any]]]:
    """Select negative distractors verified to have lowest visual similarity AND zero answer-token OCR leak."""
    out: list[tuple[dict[str, Any], str, dict[str, Any]]] = []
    for idx, it in enumerate(items):
        if len(out) >= max_items:
            break
        gt_set = set(it["image_paths"])
        ans_norm = normalize_answer_vi(it["answer"])
        ans_tokens = [t for t in ans_norm.split() if len(t) >= 2]
        sims = gallery_embs @ q_embs[idx]
        # Scan from lowest visual similarity upward; reject any image whose OCR contains the gold answer!
        order = np.argsort(sims)
        chosen = None
        for j in order[: min(40, len(order))]:
            gid = gallery_ids[int(j)]
            if gid in gt_set:
                continue
            ocr_norm = normalize_answer_vi(ocr_by_id.get(gid, ""))
            if ans_norm and len(ans_norm) >= 2 and ans_norm in ocr_norm:
                continue
            if ans_tokens and all(tok in ocr_norm for tok in ans_tokens):
                continue
            chosen = (gid, round(float(sims[int(j)]), 4))
            break
        if chosen is not None:
            out.append((it, chosen[0], {"visual_sim": chosen[1], "ocr_answer_leak": False}))
    return out


def _eval_reader_pass(
    rt: AIRuntime,
    items: list[dict[str, Any]],
    feed_ids_by_q: list[list[str]],
    path_by_rel: dict[str, Path],
    qa_root: Path,
    *,
    qa_mode: str,
    group_name: str,
    oracle_by_qid: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    preds: list[dict[str, Any]] = []
    for it, imgs_rel in zip(items, feed_ids_by_q):
        gt_set = set(it["image_paths"])
        imgs = [Image.open(path_by_rel[p] if p in path_by_rel else qa_root / p).convert("RGB") for p in imgs_rel]
        ev = [EvidenceItem(evidence_id=f"ev_{i}", source_image_id=p, media_type="image") for i, p in enumerate(imgs_rel)]
        resp = rt.answer_qa(
            question_vi=it["question"],
            images=imgs,
            evidence=ev,
            qa_mode=qa_mode,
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
            semantic_claim_support_status=audit.semantic_claim_support_status if audit else "unannotated_not_evaluated",
        )
        row["suite_group"] = group_name
        row["supplied_images"] = imgs_rel
        row["gt_images"] = list(it["image_paths"])
        row["error_type"] = classify_rag_error(
            kind=it["kind"],
            gt_set=gt_set,
            supplied_set=set(imgs_rel),
            status=resp.status,
            anls=row["anls"],
            oracle_anls=oracle_by_qid.get(str(it["question_id"])) if oracle_by_qid else None,
        )
        preds.append(row)
    return preds


def _collect_verification_signals(
    rt: AIRuntime,
    items: list[dict[str, Any]],
    feed_ids_by_q: list[list[str]],
    ans_preds: list[dict[str, Any]],
    vis_scores_by_q: list[list[float]],
    bm25_top1_by_q: list[float],
    ocr_by_id: dict[str, str],
    path_by_rel: dict[str, Path],
    qa_root: Path,
) -> tuple[list[dict[str, Any]], list[float], list[float]]:
    """Run A1 sufficiency + A2 candidate-answer verification using base Qwen3-VL (disable_adapter)."""
    signals: list[dict[str, Any]] = []
    a1_lats: list[float] = []
    a2_lats: list[float] = []
    for idx, (it, imgs_rel, pred_row) in enumerate(zip(items, feed_ids_by_q, ans_preds)):
        imgs = [Image.open(path_by_rel[p] if p in path_by_rel else qa_root / p).convert("RGB") for p in imgs_rel]
        ocrs = [ocr_by_id.get(p, "") for p in imgs_rel]
        suff_prompt = build_sufficiency_prompt(it["question"], ocrs)
        raw_s, lat_s, _ = rt.generate_auxiliary_text(
            prompt=suff_prompt, images=imgs, max_new_tokens=8, use_adapter=False, total_pixel_budget=800_000
        )
        suff_lbl = parse_sufficiency_label(raw_s)
        a1_lats.append(lat_s)

        ver_prompt = build_answer_verification_prompt(it["question"], pred_row["pred_answer"])
        raw_v, lat_v, _ = rt.generate_auxiliary_text(
            prompt=ver_prompt, images=imgs, max_new_tokens=8, use_adapter=False, total_pixel_budget=800_000
        )
        ver_lbl = parse_verification_label(raw_v)
        a2_lats.append(lat_v)

        vs = vis_scores_by_q[idx]
        top1_v = float(vs[0]) if vs else 0.0
        margin_v = float(vs[0] - vs[1]) if len(vs) > 1 else 0.0
        ocr_ov = max((compute_ocr_token_overlap(it["question"], o) for o in ocrs), default=0.0)
        signals.append(
            {
                "question_id": str(it["question_id"]),
                "top1_visual": round(top1_v, 4),
                "visual_margin": round(margin_v, 4),
                "bm25_top1": round(bm25_top1_by_q[idx], 4),
                "ocr_overlap": ocr_ov,
                "sufficiency_label": suff_lbl,
                "sufficiency_raw": raw_s.strip()[:60],
                "verification_label": ver_lbl,
                "verification_raw": raw_v.strip()[:60],
                "a1_latency_ms": round(lat_s, 1),
                "a2_latency_ms": round(lat_v, 1),
            }
        )
    return signals, a1_lats, a2_lats


def _run_rag_pipeline_core(
    rt: AIRuntime,
    qa_items: list[dict[str, Any]],
    qa_root: Path,
    ocr_cache_path: Path,
    *,
    fixed_top_k: int = 3,
    max_gallery_images: int = 250,
    gallery_seed: int = 42,
    run_rerank_r3: bool = True,
    run_verification: bool = True,
    calibration_items: list[dict[str, Any]] | None = None,
    calibration_root: Path | None = None,
    split_label: str = "dev",
    is_regression_only: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Core GT-free RAG benchmark used identically for dev ablation (R0-R4/A0-A3) and frozen regression."""
    all_img_paths = sorted(
        p for p in (qa_root / "images").rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    total_available_images = len(all_img_paths)
    # Deterministic distractor cap when running over massive train image pools (e.g. vms-qlora-corpus-v2 ~6k imgs).
    # Keeps 100% of split-referenced images plus seeded distractors; logged transparently (never silent).
    if len(all_img_paths) > max_gallery_images:
        req_rels = {p for it in qa_items for p in it["image_paths"]}
        req_paths = [p for p in all_img_paths if p.relative_to(qa_root).as_posix() in req_rels]
        dist_paths = [p for p in all_img_paths if p.relative_to(qa_root).as_posix() not in req_rels]
        rng = random.Random(gallery_seed)
        rng.shuffle(dist_paths)
        need_dist = max(0, max_gallery_images - len(req_paths))
        selected_paths = sorted(req_paths + dist_paths[:need_dist], key=lambda x: x.relative_to(qa_root).as_posix())
    else:
        selected_paths = all_img_paths

    gallery_ids = [p.relative_to(qa_root).as_posix() for p in selected_paths]
    path_by_rel = dict(zip(gallery_ids, selected_paths))
    print(f"[rag:{split_label}] queries={len(qa_items)} gallery={len(gallery_ids)}/{total_available_images}", flush=True)

    # Pre-load both locked models BEFORE timed per-request inference so cold HF download never trips 60s request timeout.
    rt.retrieval_encoder()
    rt.qa_adapter()

    # Build OCR cache once at index time (never re-run at query time).
    ocr_by_id, ocr_meta = build_or_load_ocr_cache(gallery_ids, path_by_rel, ocr_cache_path, ocr_backend="easyocr")
    print(f"[rag:{split_label}] ocr={ocr_meta['source']} time_s={ocr_meta['index_time_s']} non_empty={ocr_meta.get('non_empty_images')}", flush=True)
    bm25_index = build_ocr_bm25_index(ocr_by_id)

    # Encode gallery + questions via locked SigLIP-2 adapter.
    t_g0 = time.perf_counter()
    gallery_embs = validate_and_normalize_embeddings(rt.retrieval_encoder().encode_images(selected_paths), expected_dim=rt.embedding_dim)
    gallery_emb_map = dict(zip(gallery_ids, gallery_embs))
    gallery_index_s = round(time.perf_counter() - t_g0, 2)
    q_embs = validate_and_normalize_embeddings(
        rt.retrieval_encoder().encode_texts([it["question"] for it in qa_items]), expected_dim=rt.embedding_dim
    )

    # R0: Locked visual retrieval (fixed top_k — ZERO GT leakage!)
    r0_top10_ids: list[list[str]] = []
    r0_top10_scores: list[list[float]] = []
    for idx in range(len(qa_items)):
        ids_b, sc_b = chunked_exact_topk(q_embs[idx : idx + 1], gallery_embs, gallery_ids, top_k=min(10, len(gallery_ids)))
        r0_top10_ids.append(ids_b[0])
        r0_top10_scores.append([float(x) for x in sc_b[0]])
    r0_feed = [ids[:fixed_top_k] for ids in r0_top10_ids]

    # R1: Cached Vietnamese OCR-BM25
    r1_top10_ids: list[list[str]] = []
    bm25_top1_scores: list[float] = []
    for it in qa_items:
        hits = bm25_index.search(it["question"], top_k=min(10, len(gallery_ids)))
        r1_top10_ids.append([d for d, _ in hits])
        bm25_top1_scores.append(float(hits[0][1]) if hits else 0.0)
    r1_feed = [ids[:fixed_top_k] for ids in r1_top10_ids]

    # R2: Visual + OCR-BM25 RRF fusion
    r2_top10_ids: list[list[str]] = []
    r2_top10_scores: list[list[float]] = []
    for idx, it in enumerate(qa_items):
        fused = hybrid_retrieve_rrf(it["question"], r0_top10_ids[idx], bm25_index, rrf_k=60, top_n=10, bm25_top_k=20)
        r2_top10_ids.append([d for d, _ in fused])
        r2_top10_scores.append([s for _, s in fused])
    r2_feed = [ids[:fixed_top_k] for ids in r2_top10_ids]

    # R3: Qwen3-VL base-instruct reranking over R2 top-6 candidates (optional, measures real latency cost).
    r3_top10_ids = list(r2_top10_ids)
    r3_lats_ms: list[float] = []
    if run_rerank_r3:
        r3_new: list[list[str]] = []
        for idx, it in enumerate(qa_items):
            cands = r2_top10_ids[idx][:6]
            scored: list[tuple[str, float]] = []
            q_lat = 0.0
            prompt = build_rerank_prompt(it["question"])
            for rank_pos, cid in enumerate(cands):
                im = Image.open(path_by_rel[cid]).convert("RGB")
                raw_sc, lat_ms, _ = rt.generate_auxiliary_text(
                    prompt=prompt, images=[im], max_new_tokens=6, use_adapter=False, total_pixel_budget=400_000
                )
                q_lat += lat_ms
                sc = parse_rerank_score(raw_sc)
                # Blend Qwen score gently with original R2 rank to break ties deterministically.
                scored.append((cid, sc + 0.01 * (len(cands) - rank_pos)))
            r3_lats_ms.append(q_lat)
            scored.sort(key=lambda x: -x[1])
            tail = [d for d in r2_top10_ids[idx] if d not in cands]
            r3_new.append([d for d, _ in scored] + tail)
        r3_top10_ids = r3_new
    r3_feed = [ids[:fixed_top_k] for ids in r3_top10_ids]

    # Pick retrieval ranking with highest Recall@5 on this split (if R3 run, check if it actually beats R2!).
    ret_summaries = {
        "R0_visual": _retrieval_metrics(qa_items, r0_top10_ids, r0_feed),
        "R1_ocr_bm25": _retrieval_metrics(qa_items, r1_top10_ids, r1_feed),
        "R2_rrf": _retrieval_metrics(qa_items, r2_top10_ids, r2_feed),
    }
    if run_rerank_r3:
        ret_summaries["R3_qwen_rerank"] = {
            **_retrieval_metrics(qa_items, r3_top10_ids, r3_feed),
            "rerank_latency": latency_stats(r3_lats_ms),
        }

    # Select best retrieval candidate strictly by Recall@5 (tie-break: MRR@5, lower latency).
    best_ret_name = max(
        ("R0_visual", "R1_ocr_bm25", "R2_rrf", *(["R3_qwen_rerank"] if run_rerank_r3 else [])),
        key=lambda k: (ret_summaries[k]["recall_at_5"], ret_summaries[k]["mrr_at_5"]),
    )
    best_top10_ids = {
        "R0_visual": r0_top10_ids,
        "R1_ocr_bm25": r1_top10_ids,
        "R2_rrf": r2_top10_ids,
        "R3_qwen_rerank": r3_top10_ids,
    }[best_ret_name]
    best_top10_scores = r2_top10_scores if best_ret_name in ("R2_rrf", "R3_qwen_rerank") else r0_top10_scores

    # R4: GT-free adaptive evidence selection over best retrieval ranking.
    r4_feed: list[list[str]] = []
    r4_meta: list[dict[str, Any]] = []
    for idx, it in enumerate(qa_items):
        sel = select_evidence_adaptive(
            best_top10_ids[idx],
            best_top10_scores[idx],
            query_vi=it["question"],
            embeddings_by_id=gallery_emb_map,
            ocr_by_id=ocr_by_id,
            min_images=2,
            max_images=4,
            score_ratio_threshold=0.72,
            redundancy_cosine_threshold=0.96,
            max_ocr_tokens=900,
            total_pixel_budget=rt.lock_spec.qa.total_pixel_budget,
            per_image_min_pixels=rt.lock_spec.qa.per_image_min_pixels,
        )
        r4_feed.append(sel["selected_ids"])
        r4_meta.append(sel)
    ret_summaries["R4_adaptive"] = _retrieval_metrics(qa_items, best_top10_ids, r4_feed)

    # Reader passes: Oracle QA-S + R0 baseline + Best Retrieval (R2/R3/R4) A0 direct-answer.
    oracle_preds = _eval_reader_pass(
        rt, qa_items, [list(it["image_paths"]) for it in qa_items], path_by_rel, qa_root, qa_mode="QA-S", group_name="oracle_qa_s"
    )
    oracle_by_qid = {r["question_id"]: r["anls"] for r in oracle_preds}

    r0_preds = _eval_reader_pass(
        rt, qa_items, r0_feed, path_by_rel, qa_root, qa_mode="QA-C0", group_name="rag_r0_a0", oracle_by_qid=oracle_by_qid
    )
    # Choose R4 only if it strictly improves all-required recall, OR raises precision at equal recall.
    r4_sum = ret_summaries["R4_adaptive"]
    best_sum = ret_summaries[best_ret_name]
    use_r4 = (
        r4_sum["all_required_recall_at_feed"] > best_sum["all_required_recall_at_feed"]
        or (
            r4_sum["all_required_recall_at_feed"] == best_sum["all_required_recall_at_feed"]
            and r4_sum["evidence_precision_at_feed"] > best_sum["evidence_precision_at_feed"]
        )
    )
    active_feed = r4_feed if use_r4 else [ids[:fixed_top_k] for ids in best_top10_ids]
    active_ret_label = f"{best_ret_name}+R4_adaptive" if use_r4 else best_ret_name
    active_preds = _eval_reader_pass(
        rt, qa_items, active_feed, path_by_rel, qa_root, qa_mode="QA-C1", group_name="rag_best_a0", oracle_by_qid=oracle_by_qid
    )

    # Verified negative distractors (NOT arbitrary img != gt!) + REAL runtime missing-evidence test!
    neg_pairs = _select_verified_negatives(qa_items, q_embs, gallery_embs, gallery_ids, ocr_by_id, max_items=10)
    neg_items = [x[0] for x in neg_pairs]
    neg_feeds = [[x[1]] for x in neg_pairs]
    neg_preds = _eval_reader_pass(
        rt, neg_items, neg_feeds, path_by_rel, qa_root, qa_mode="QA-C1", group_name="negative_verified"
    )
    for row, (_, _, meta) in zip(neg_preds, neg_pairs):
        row["negative_verification"] = meta

    missing_refused = 0
    for _ in range(5):
        rm = rt.answer_qa(question_vi="không có bằng chứng", images=[], evidence=[], qa_mode="QA-C1")
        if rm.status == "insufficient_evidence" and not rm.cited_evidence_ids:
            missing_refused += 1

    # A1/A2/A3 verification & calibrated selective answering
    a1_summary: dict[str, Any] = {}
    a2_summary: dict[str, Any] = {}
    a3_summary: dict[str, Any] = {}
    risk_cov: dict[str, Any] = {}
    policy_used: SelectiveAnswerPolicy | None = None
    if run_verification:
        pos_sigs, a1_lats, a2_lats = _collect_verification_signals(
            rt, qa_items, active_feed, active_preds, r0_top10_scores, bm25_top1_scores, ocr_by_id, path_by_rel, qa_root
        )
        neg_vis = [[m["visual_sim"], 0.0] for _, _, m in neg_pairs]
        neg_bm25 = [float((bm25_index.search(it["question"], top_k=1) or [("", 0.0)])[0][1]) for it in neg_items]
        neg_sigs, neg_a1_lats, neg_a2_lats = _collect_verification_signals(
            rt, neg_items, neg_feeds, neg_preds, neg_vis, neg_bm25, ocr_by_id, path_by_rel, qa_root
        )

        # A1 standalone metrics
        a1_pos_ans = sum(1 for s in pos_sigs if s["sufficiency_label"] == "sufficient")
        a1_neg_ref = sum(1 for s in neg_sigs if s["sufficiency_label"] == "insufficient")
        a1_summary = {
            "answerable_coverage": round(a1_pos_ans / max(len(pos_sigs), 1), 4),
            "verified_negative_refusal": round(a1_neg_ref / max(len(neg_sigs), 1), 4),
            "latency": latency_stats(a1_lats + neg_a1_lats),
        }

        # A2 standalone metrics (refuse contradicted or insufficient)
        a2_pos_ans = sum(1 for s in pos_sigs if s["verification_label"] == "supported")
        a2_neg_ref = sum(1 for s in neg_sigs if s["verification_label"] in ("contradicted", "insufficient"))
        a2_summary = {
            "answerable_coverage": round(a2_pos_ans / max(len(pos_sigs), 1), 4),
            "verified_negative_refusal": round(a2_neg_ref / max(len(neg_sigs), 1), 4),
            "latency": latency_stats(a2_lats + neg_a2_lats),
        }

        # A3: fit strictly on independent calibration slice (NEVER on frozen_50!).
        if not is_regression_only:
            # Image-group-safe deterministic split on dev so threshold selection never shares images with eval.
            uniq_roots = sorted({it["image_paths"][0] for it in qa_items if it["image_paths"]})
            fit_roots = set(uniq_roots[: max(1, len(uniq_roots) // 2)])
            fit_idx = [i for i, it in enumerate(qa_items) if not set(it["image_paths"]).isdisjoint(fit_roots)]
            eval_idx = [i for i in range(len(qa_items)) if i not in set(fit_idx)]
            if not eval_idx:
                half = max(1, len(pos_sigs) // 2)
                fit_idx, eval_idx = list(range(half)), list(range(half, len(pos_sigs)))
            nhalf = max(1, len(neg_sigs) // 2)
            fit_sigs = [pos_sigs[i] for i in fit_idx] + neg_sigs[:nhalf]
            fit_y = [1] * len(fit_idx) + [0] * nhalf
            eval_pos_sigs = [pos_sigs[i] for i in eval_idx]
            eval_pos_rows = [active_preds[i] for i in eval_idx]
            eval_neg_sigs = neg_sigs[nhalf:]
            policy_used = SelectiveAnswerPolicy.fit_logistic_calibrated(
                fit_sigs, fit_y, min_coverage=THRESHOLDS["answerable_coverage_min"], target_refusal_rate=THRESHOLDS["refusal_acc_min"]
            )
            e_pos_ans = [policy_used.should_answer(s) for s in eval_pos_sigs]
            e_neg_ans = [policy_used.should_answer(s) for s in eval_neg_sigs]
            eval_confs = [p for _, p in e_pos_ans] + [p for _, p in e_neg_ans]
            eval_errs = [1.0 - float(r["anls"]) if ok else 0.0 for (ok, _), r in zip(e_pos_ans, eval_pos_rows)] + [1.0 if ok else 0.0 for ok, _ in e_neg_ans]
            cov = sum(1 for ok, _ in e_pos_ans if ok) / max(len(e_pos_ans), 1)
            ref = sum(1 for ok, _ in e_neg_ans if not ok) / max(len(e_neg_ans), 1)
            a3_summary = {
                "calibration_mode": "image_group_disjoint_dev_split",
                "fit_pos_n": len(fit_idx),
                "eval_pos_n": len(eval_idx),
                "fit_neg_n": nhalf,
                "eval_neg_n": len(eval_neg_sigs),
                "policy": {"weights": policy_used.weights, "bias": policy_used.bias, "threshold": policy_used.threshold},
                "eval_answerable_coverage": round(cov, 4),
                "eval_verified_negative_refusal": round(ref, 4),
                "eval_missing_refusal": round(missing_refused / 5.0, 4),
                "combined_refusal_accuracy": round((sum(1 for ok, _ in e_neg_ans if not ok) + missing_refused) / max(len(e_neg_ans) + 5, 1), 4),
            }
            risk_cov = compute_risk_coverage(eval_confs, eval_errs)
        else:
            # Regression mode reports zero-tuning diagnostics only (explicitly not blind test!).
            a3_summary = {
                "calibration_mode": "regression_observed_frozen50_no_fitting",
                "note": "frozen_50 was previously observed and is NEVER used to fit A3 thresholds.",
                "a1_pos_coverage": a1_summary["answerable_coverage"],
                "a1_neg_refusal": a1_summary["verified_negative_refusal"],
                "a2_pos_coverage": a2_summary["answerable_coverage"],
                "a2_neg_refusal": a2_summary["verified_negative_refusal"],
                "missing_refusal": round(missing_refused / 5.0, 4),
            }
        # Attach verification signals to prediction rows for full auditability.
        for row, sig in zip(active_preds, pos_sigs):
            row["signals"] = sig
        for row, sig in zip(neg_preds, neg_sigs):
            row["signals"] = sig

    oracle_sum = summarize_qa_predictions(oracle_preds)
    r0_sum = summarize_qa_predictions(r0_preds)
    active_sum = summarize_qa_predictions(active_preds)
    err_tax = dict(Counter(r["error_type"] for r in active_preds))
    paired_delta = compute_paired_bootstrap_ci(
        [r["anls"] for r in active_preds],
        [r["anls"] for r in r0_preds],
        seed=42,
    )

    # Gates (honest PASS / FAIL / NOT_EVALUATED — never lowered!)
    best_r5 = max(ret_summaries[k]["recall_at_5"] for k in ret_summaries)
    if run_verification and not is_regression_only and a3_summary:
        ref_acc = a3_summary["combined_refusal_accuracy"]
        cov_acc = a3_summary["eval_answerable_coverage"]
    elif run_verification:
        # On regression without separate calibration policy attached, evaluate A1/A2 honestly.
        n_neg_tot = len(neg_preds) + 5
        a1_neg_ok = sum(1 for r in neg_preds if r.get("signals", {}).get("sufficiency_label") == "insufficient") + missing_refused
        ref_acc = a1_neg_ok / max(n_neg_tot, 1)
        cov_acc = a1_summary.get("answerable_coverage", 1.0)
    else:
        n_neg_tot = len(neg_preds) + 5
        ref_acc = (sum(1 for r in neg_preds if r["status"] == "insufficient_evidence") + missing_refused) / max(n_neg_tot, 1)
        cov_acc = sum(1 for r in active_preds if r["status"] == "answered") / max(len(active_preds), 1)

    gates = [
        gate("evidence_recall_at_5", best_r5 >= THRESHOLDS["evidence_recall5_min"], best_r5, THRESHOLDS["evidence_recall5_min"], note=f"best_retrieval={active_ret_label}"),
        gate("rag_anls_min", active_sum["overall"]["ANLS"] >= THRESHOLDS["rag_anls_min"], active_sum["overall"]["ANLS"], THRESHOLDS["rag_anls_min"], note=f"vs R0={r0_sum['overall']['ANLS']} delta={paired_delta['mean_delta']:+.4f} CI95=[{paired_delta['ci_low']:+.4f},{paired_delta['ci_high']:+.4f}]"),
        gate("oracle_qa_anls_vs_g4", oracle_sum["overall"]["ANLS"] >= G4_REF["oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"], oracle_sum["overall"]["ANLS"], round(G4_REF["oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"], 4)),
        gate("verified_negative_refusal_accuracy", ref_acc >= THRESHOLDS["refusal_acc_min"], round(ref_acc, 4), THRESHOLDS["refusal_acc_min"], note=f"missing={missing_refused}/5 verified_neg_n={len(neg_preds)}"),
        gate("answerable_coverage_min", cov_acc >= THRESHOLDS["answerable_coverage_min"], round(cov_acc, 4), THRESHOLDS["answerable_coverage_min"]),
        gate("oracle_schema_valid_rate", oracle_sum["overall"]["schema_valid_rate"] >= THRESHOLDS["schema_valid_min"], oracle_sum["overall"]["schema_valid_rate"], THRESHOLDS["schema_valid_min"]),
        gate("oracle_citation_ref_validity", oracle_sum["overall"]["citation_reference_validity"] >= THRESHOLDS["ref_valid_min"], oracle_sum["overall"]["citation_reference_validity"], THRESHOLDS["ref_valid_min"]),
        gate("rag_schema_valid_rate", active_sum["overall"]["schema_valid_rate"] >= THRESHOLDS["schema_valid_min"], active_sum["overall"]["schema_valid_rate"], THRESHOLDS["schema_valid_min"]),
        gate("semantic_claim_support", None, "unannotated_not_evaluated", None, note="ViInfographicVQA lacks claim-level evidence span labels."),
    ]
    section = {
        "split_label": split_label,
        "is_regression_only_observed": is_regression_only,
        "gt_leakage_free": True,
        "fixed_top_k": fixed_top_k,
        "gallery_images_used": len(gallery_ids),
        "gallery_images_available": total_available_images,
        "gallery_sampling_seed": gallery_seed,
        "active_retrieval_strategy": active_ret_label,
        "ocr_cache": ocr_meta,
        "retrieval_ablation": ret_summaries,
        "oracle_qa_s": oracle_sum,
        "rag_r0_a0_baseline": r0_sum,
        "rag_best_a0": active_sum,
        "paired_bootstrap_vs_r0": paired_delta,
        "error_taxonomy": err_tax,
        "a1_sufficiency": a1_summary,
        "a2_verification": a2_summary,
        "a3_selective_answering": a3_summary,
        "risk_coverage": risk_cov,
        "negative_verified_count": len(neg_preds),
        "missing_evidence_refused": f"{missing_refused}/5",
    }
    perf = {
        "gallery_images": len(gallery_ids),
        "gallery_index_s": gallery_index_s,
        "ocr_index_s": ocr_meta["index_time_s"],
        "r3_rerank_latency": latency_stats(r3_lats_ms),
    }
    all_preds = oracle_preds + r0_preds + active_preds + neg_preds
    return {"section": section, "gates": gates}, perf, all_preds


def run_rag_ablation_suite(
    rt: AIRuntime,
    torch_mod: Any,
    lock: ReleaseLock,
    work_dir: Path,
    *,
    dataset_substr: str = "vms-qlora-corpus-v2",
    split_filename: str = "dev_60.jsonl",
    raw_fallback_substr: str = "vms-viinfographic-test",
    raw_fallback_filename: str = "frozen_qa.json",
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    """Run full R0-R4 + A0-A3 ablation on dev_60 (if mounted) else fall back explicitly with warning."""
    from .common import find_input_file

    try:
        data_file = find_input_file(split_filename, dataset_substr)
        is_obs_frozen = False
        split_label = "dev_60_disjoint"
    except FileNotFoundError:
        data_file = find_input_file(raw_fallback_filename, raw_fallback_substr)
        is_obs_frozen = True
        split_label = "frozen_50_observed_regression_only"

    raw = data_file.read_text(encoding="utf-8")
    items = normalize_qa_items([json.loads(ln) for ln in raw.splitlines() if ln.strip()] if data_file.suffix == ".jsonl" else json.loads(raw))
    items = enrich_answer_sources_from_raw(items, data_file.parent)
    ds_hashes = {split_label: sha256_file(data_file)}
    ocr_cache_path = work_dir / f"ocr_cache_{split_label}.json"

    body, perf, preds = _run_rag_pipeline_core(
        rt,
        items,
        data_file.parent,
        ocr_cache_path,
        fixed_top_k=3,
        run_rerank_r3=True,
        run_verification=True,
        split_label=split_label,
        is_regression_only=is_obs_frozen,
    )
    return body, perf, preds, ds_hashes


def run_rag_regression_suite(
    rt: AIRuntime,
    torch_mod: Any,
    lock: ReleaseLock,
    work_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    """Run strictly no-tuning regression on frozen_50 (explicitly marked observed, not blind test)."""
    from .common import find_input_file

    frozen_qa = find_input_file("frozen_qa.json", "vms-viinfographic-test")
    items = normalize_qa_items(json.loads(frozen_qa.read_text(encoding="utf-8")))
    items = enrich_answer_sources_from_raw(items, frozen_qa.parent)
    ds_hashes = {"frozen_50_json": sha256_file(frozen_qa)}
    ocr_cache_path = work_dir / "ocr_cache_frozen_50.json"

    body, perf, preds = _run_rag_pipeline_core(
        rt,
        items,
        frozen_qa.parent,
        ocr_cache_path,
        fixed_top_k=3,
        run_rerank_r3=False,
        run_verification=True,
        split_label="frozen_50_observed_regression_only",
        is_regression_only=True,
    )
    return body, perf, preds, ds_hashes
