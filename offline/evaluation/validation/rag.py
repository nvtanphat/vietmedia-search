"""Canonical Hierarchical RAG, Evidence-Aware VQA, and Risk-Controlled Selective Answering Suite.

Fixes every Task 0 defect:
- ZERO positional score misalignment: every retrieval strategy passes immutable EvidenceCandidates.
- ZERO evaluation-split strategy selection or threshold tuning: frozen_50 is strictly regression-only.
- Connected-component disjoint (fit, cal, eval) splits across ALL referenced images per question.
- True selective risk computed from PRE-ABSTENTION candidate prediction losses (never zeroing abstentions).
- Reuses production `src.vietmedia.retrieval.hierarchical`, `src.vietmedia.qa.evidence_qa`, and
  `src.vietmedia.qa.rag` directly (zero duplicate implementations).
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
from src.vietmedia.config import ReleaseLock
from src.vietmedia.grounding import EvidenceCandidate, EvidenceItem
from src.vietmedia.qa import (
    SelectiveAnswerPolicy,
    build_answer_verification_prompt,
    build_coarse_to_fine_inputs,
    build_observation_prompt,
    build_ocr_bm25_index,
    build_sufficiency_prompt,
    build_synthesis_prompt,
    compute_ece_and_brier,
    compute_ocr_token_overlap,
    compute_risk_coverage,
    fit_conformal_risk_threshold,
    parse_sufficiency_label,
    parse_verification_label,
    wrap_direct_answer_as_grounded_response,
)
from src.vietmedia.retrieval import (
    RegionRecord,
    build_ocr_aware_regions,
    chunked_exact_topk,
    hierarchical_retrieve,
    make_candidates_from_scores,
    select_evidence_mmr,
    validate_and_normalize_embeddings,
)
from src.vietmedia.serving.runtime import AIRuntime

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
) -> tuple[dict[str, str], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Index gallery images with bounding-box OCR ONCE and persist SHA-256 cached JSON."""
    if cache_path.is_file():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        cached_texts = payload.get("texts", {})
        cached_spans = payload.get("spans", {})
        if all(gid in cached_texts for gid in gallery_ids):
            return (
                {gid: cached_texts[gid] for gid in gallery_ids},
                {gid: cached_spans.get(gid, []) for gid in gallery_ids},
                {
                    "source": "cache_hit",
                    "backend": payload.get("backend", "unknown"),
                    "cache_path": str(cache_path),
                    "cache_sha256": sha256_file(cache_path),
                    "index_time_s": 0.0,
                    "non_empty_images": sum(1 for gid in gallery_ids if cached_texts.get(gid, "").strip()),
                    "total_images": len(gallery_ids),
                },
            )

    t0 = time.perf_counter()
    texts: dict[str, str] = {}
    spans_map: dict[str, list[dict[str, Any]]] = {}
    if ocr_backend == "easyocr":
        import easyocr  # type: ignore[import-not-found]

        reader = easyocr.Reader(["vi", "en"], gpu=True, verbose=False)
        for gid in gallery_ids:
            im = Image.open(path_by_rel[gid]).convert("RGB")
            orig_w, orig_h = im.size
            scale = 1.0
            if max(orig_w, orig_h) > max_side:
                scale = max_side / max(orig_w, orig_h)
                im = im.resize((max(1, int(orig_w * scale)), max(1, int(orig_h * scale))))
            arr = np.asarray(im)
            # detail=1 extracts spatial bounding boxes for OCR-aware hierarchical regions.
            raw_items = reader.readtext(arr, detail=1, paragraph=False)
            spans: list[dict[str, Any]] = []
            parts: list[str] = []
            inv = 1.0 / scale
            for box, txt, conf in raw_items:
                s_txt = str(txt).strip()
                if not s_txt:
                    continue
                orig_poly = [[round(float(pt[0]) * inv, 1), round(float(pt[1]) * inv, 1)] for pt in box]
                spans.append({"text": s_txt, "confidence": round(float(conf), 4), "polygon": orig_poly})
                if float(conf) >= 0.25:
                    parts.append(s_txt)
            spans_map[gid] = spans
            texts[gid] = " | ".join(parts)
        del reader
    elif ocr_backend == "paddleocr":
        from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context

        adapter = VietnameseOCRAdapter(lang="vi")
        adapter.load()
        for gid in gallery_ids:
            spans = adapter.extract_text(path_by_rel[gid])
            spans_map[gid] = spans
            texts[gid] = format_ocr_context(spans, min_confidence=0.35, max_chars=2400)
    else:
        raise ValueError(f"Unsupported OCR backend: {ocr_backend!r}")

    elapsed_s = round(time.perf_counter() - t0, 2)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"schema_version": 2, "backend": ocr_backend, "count": len(texts), "texts": texts, "spans": spans_map}, ensure_ascii=False),
        encoding="utf-8",
    )
    return (
        texts,
        spans_map,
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
            out.append((it, cand, {"visual_sim": round(float(sims[int(j)]), 4), "ocr_answer_leak": False, "kind": "verified_negative"}))
            break
    return out


def _build_region_index(
    rt: AIRuntime,
    gallery_ids: list[str],
    path_by_rel: dict[str, Path],
    spans_by_id: dict[str, list[dict[str, Any]]],
    *,
    max_regions_per_image: int = 3,
) -> tuple[list[RegionRecord], dict[str, RegionRecord], np.ndarray, float]:
    """Build bounded OCR-aware parent-child region records and encode them with locked SigLIP-2."""
    t0 = time.perf_counter()
    records: list[RegionRecord] = []
    crops: list[Image.Image] = []
    for gid in gallery_ids:
        im = Image.open(path_by_rel[gid]).convert("RGB")
        w, h = im.size
        regs = build_ocr_aware_regions(gid, w, h, spans_by_id.get(gid, []), max_regions=max_regions_per_image)
        for reg in regs:
            bx0, by0, bx1, by1 = reg.bbox_norm
            x0, y0 = max(0, min(w - 1, int(round(bx0 * w)))), max(0, min(h - 1, int(round(by0 * h))))
            x1, y1 = max(x0 + 1, min(w, int(round(bx1 * w)))), max(y0 + 1, min(h, int(round(by1 * h))))
            crops.append(im.crop((x0, y0, x1, y1)))
            records.append(reg)
    if not crops:
        return [], {}, np.zeros((0, rt.embedding_dim), dtype=np.float32), 0.0
    # Batch encode in chunks of 32 to bound GPU memory cleanly.
    chunks: list[np.ndarray] = []
    for i in range(0, len(crops), 32):
        emb = rt.retrieval_encoder().encode_pil_images(crops[i : i + 32])
        chunks.append(validate_and_normalize_embeddings(emb, expected_dim=rt.embedding_dim))
    reg_embs = np.concatenate(chunks, axis=0)
    reg_by_id = {r.region_id: r for r in records}
    return records, reg_by_id, reg_embs, round(time.perf_counter() - t0, 2)


def _eval_vqa_variant(
    rt: AIRuntime,
    items: list[dict[str, Any]],
    cands_by_q: list[list[EvidenceCandidate]],
    path_by_rel: dict[str, Path],
    qa_root: Path,
    *,
    variant: str,  # V0 | V1 | V2 | V3 | V4 | oracle
    group_name: str,
    qa_mode: str = "QA-C1",
    oracle_by_qid: dict[str, float] | None = None,
    return_logprobs: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one canonical Visual QA variant using production Qwen3VLAdapter (never duplicated)."""
    preds: list[dict[str, Any]] = []
    vis_toks: list[int] = []
    lats: list[float] = []
    for it, cands in zip(items, cands_by_q):
        gt_set = set(it["image_paths"])
        loader = lambda sid: Image.open(path_by_rel[sid] if sid in path_by_rel else qa_root / sid).convert("RGB")  # noqa: E731
        if variant == "V0" or variant == "oracle":
            imgs = [loader(c.source_id) for c in cands]
            ev = [EvidenceItem(evidence_id=f"ev_{i}", source_image_id=c.source_id, media_type="image", ocr_text=c.text_snippet or None) for i, c in enumerate(cands)]
            alloc_w = None
        elif variant == "V1":
            imgs, ev, alloc_w = build_coarse_to_fine_inputs(cands, loader, max_global_images=len(cands), max_crops=2, use_crops=True, evidence_aware_weights=False)
        elif variant == "V2":
            imgs, ev, alloc_w = build_coarse_to_fine_inputs(cands, loader, max_global_images=len(cands), max_crops=2, use_crops=True, evidence_aware_weights=True)
        elif variant in ("V3", "V4"):
            # V3/V4: extract concise source-linked observations per global image, then synthesize.
            obs_list: list[tuple[str, str]] = []
            obs_lat = 0.0
            for c in cands[:3]:
                im_g = loader(c.source_id)
                obs_txt, lt_o, _ = rt.generate_auxiliary_text(
                    prompt=build_observation_prompt(it["question"], c.source_id),
                    images=[im_g],
                    max_new_tokens=48,
                    use_adapter=False,
                    total_pixel_budget=500_000,
                )
                obs_lat += lt_o
                if "không có" not in obs_txt.lower():
                    obs_list.append((c.source_id, obs_txt))
            imgs, ev, alloc_w = build_coarse_to_fine_inputs(cands, loader, max_global_images=len(cands), max_crops=1 if variant == "V4" else 0, use_crops=(variant == "V4"), evidence_aware_weights=(variant == "V4"))
            synth_prompt = build_synthesis_prompt(it["question"], obs_list)
            raw_ans, lt_s, tstats = rt.generate_auxiliary_text(
                prompt=synth_prompt,
                images=imgs,
                max_new_tokens=rt.lock_spec.qa.max_new_tokens,
                use_adapter=True,
                allocation_weights=alloc_w,
                return_logprobs=return_logprobs,
            )
            resp = wrap_direct_answer_as_grounded_response(raw_ans, ev, qa_mode=qa_mode, latency_ms=obs_lat + lt_s, annotated_relevant_sources=gt_set if qa_mode == "QA-S" else None)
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
            row["error_type"] = classify_rag_error(kind=it["kind"], gt_set=gt_set, supplied_set={c.source_id for c in cands}, status=resp.status, anls=row["anls"], oracle_anls=oracle_by_qid.get(str(it["question_id"])) if oracle_by_qid else None)
            preds.append(row)
            vis_toks.append(int(tstats.get("visual_tokens", 0)))
            lats.append(row["latency_ms"])
            continue
        else:
            raise ValueError(f"Unknown VQA variant: {variant!r}")

        prompt = f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {it['question']}"
        raw_ans, lt, tstats = rt.generate_auxiliary_text(
            prompt=prompt,
            images=imgs,
            max_new_tokens=rt.lock_spec.qa.max_new_tokens,
            use_adapter=True,
            allocation_weights=alloc_w,
            return_logprobs=return_logprobs,
        )
        resp = wrap_direct_answer_as_grounded_response(raw_ans, ev, qa_mode=qa_mode, latency_ms=lt, annotated_relevant_sources=gt_set if qa_mode == "QA-S" else None)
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
        row["error_type"] = classify_rag_error(kind=it["kind"], gt_set=gt_set, supplied_set={c.source_id for c in cands}, status=resp.status, anls=row["anls"], oracle_anls=oracle_by_qid.get(str(it["question_id"])) if oracle_by_qid else None)
        preds.append(row)
        vis_toks.append(int(tstats.get("visual_tokens", 0)))
        lats.append(row["latency_ms"])

    meta = {
        "variant": variant,
        "avg_visual_tokens": round(sum(vis_toks) / max(len(vis_toks), 1), 1),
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
) -> tuple[list[dict[str, Any]], list[float], list[float]]:
    signals: list[dict[str, Any]] = []
    a1_lats: list[float] = []
    a2_lats: list[float] = []
    for idx, (it, cands, pred_row) in enumerate(zip(items, cands_by_q, ans_preds)):
        imgs = [Image.open(path_by_rel[c.source_id] if c.source_id in path_by_rel else qa_root / c.source_id).convert("RGB") for c in cands]
        ocrs = [ocr_by_id.get(c.source_id, "") for c in cands]
        raw_s, lat_s, _ = rt.generate_auxiliary_text(
            prompt=build_sufficiency_prompt(it["question"], ocrs),
            images=imgs,
            max_new_tokens=8,
            use_adapter=False,
            total_pixel_budget=800_000,
        )
        suff_lbl = parse_sufficiency_label(raw_s)
        a1_lats.append(lat_s)

        raw_v, lat_v, _ = rt.generate_auxiliary_text(
            prompt=build_answer_verification_prompt(it["question"], pred_row["pred_answer"]),
            images=imgs,
            max_new_tokens=8,
            use_adapter=False,
            total_pixel_budget=800_000,
        )
        ver_lbl = parse_verification_label(raw_v)
        a2_lats.append(lat_v)

        top1_v, margin_v = vis_top1_by_q[idx]
        ocr_ov = max((compute_ocr_token_overlap(it["question"], o) for o in ocrs), default=0.0)
        # Evidence agreement: both visual top-1 and OCR overlap align cleanly.
        agree = round(0.5 * float(suff_lbl == "sufficient") + 0.5 * float(ver_lbl == "supported"), 4)
        src_cov = round(min(1.0, len({c.source_id for c in cands}) / 2.0), 4)
        signals.append(
            {
                "question_id": str(it["question_id"]),
                "top1_visual": round(top1_v, 4),
                "visual_margin": round(margin_v, 4),
                "bm25_top1": round(bm25_top1_by_q[idx], 4),
                "ocr_overlap": ocr_ov,
                "mean_logprob": pred_row.get("mean_logprob"),
                "evidence_agreement": agree,
                "source_coverage": src_cov,
                "sufficiency_label": suff_lbl,
                "verification_label": ver_lbl,
                "a1_latency_ms": round(lat_s, 1),
                "a2_latency_ms": round(lat_v, 1),
            }
        )
    return signals, a1_lats, a2_lats


def _run_hierarchical_rag_core(
    rt: AIRuntime,
    qa_items: list[dict[str, Any]],
    qa_root: Path,
    ocr_cache_path: Path,
    *,
    fixed_top_k: int = 3,
    max_gallery_images: int = 250,
    gallery_seed: int = 42,
    run_vqa_variants: bool = True,
    split_label: str = "dev_60_disjoint",
    is_regression_only: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    all_img_paths = sorted(
        p for p in (qa_root / "images").rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    total_avail = len(all_img_paths)
    if len(all_img_paths) > max_gallery_images:
        req_rels = {p for it in qa_items for p in it["image_paths"]}
        req_paths = [p for p in all_img_paths if p.relative_to(qa_root).as_posix() in req_rels]
        dist_paths = [p for p in all_img_paths if p.relative_to(qa_root).as_posix() not in req_rels]
        rng = random.Random(gallery_seed)
        rng.shuffle(dist_paths)
        selected_paths = sorted(req_paths + dist_paths[: max(0, max_gallery_images - len(req_paths))], key=lambda x: x.relative_to(qa_root).as_posix())
    else:
        selected_paths = all_img_paths

    gallery_ids = [p.relative_to(qa_root).as_posix() for p in selected_paths]
    path_by_rel = dict(zip(gallery_ids, selected_paths))

    # Pre-load BOTH locked models BEFORE timed per-request inference.
    rt.retrieval_encoder()
    rt.qa_adapter()

    # Cache bounding-box OCR once at indexing time.
    ocr_by_id, spans_by_id, ocr_meta = build_or_load_ocr_cache(gallery_ids, path_by_rel, ocr_cache_path, ocr_backend="easyocr")
    bm25_index = build_ocr_bm25_index(ocr_by_id)

    # Encode global images + questions.
    t_g0 = time.perf_counter()
    gallery_embs = validate_and_normalize_embeddings(rt.retrieval_encoder().encode_images(selected_paths), expected_dim=rt.embedding_dim)
    gallery_emb_map = dict(zip(gallery_ids, gallery_embs))
    global_index_s = round(time.perf_counter() - t_g0, 2)
    q_embs = validate_and_normalize_embeddings(rt.retrieval_encoder().encode_texts([it["question"] for it in qa_items]), expected_dim=rt.embedding_dim)

    # Build bounded OCR-aware parent-child region index (cached embeddings).
    reg_records, reg_by_id, reg_embs, reg_index_s = _build_region_index(rt, gallery_ids, path_by_rel, spans_by_id, max_regions_per_image=3)
    reg_ids = [r.region_id for r in reg_records]

    # Immutable EvidenceCandidate retrieval across R0 -> R1 -> R2 -> R3 -> R4 -> R5.
    r0_cands: list[list[EvidenceCandidate]] = []
    r1_cands: list[list[EvidenceCandidate]] = []
    r2_cands: list[list[EvidenceCandidate]] = []
    r3_cands: list[list[EvidenceCandidate]] = []
    r4_cands: list[list[EvidenceCandidate]] = []
    r5_feed: list[list[EvidenceCandidate]] = []
    vis_top1: list[tuple[float, float]] = []
    bm25_top1: list[float] = []
    q_lats_ms: list[float] = []

    for idx, it in enumerate(qa_items):
        tq0 = time.perf_counter()
        g_ids, g_sc = chunked_exact_topk(q_embs[idx : idx + 1], gallery_embs, gallery_ids, top_k=min(20, len(gallery_ids)))
        g_list = make_candidates_from_scores(g_ids[0], [float(x) for x in g_sc[0]], "global_visual", ocr_by_id=ocr_by_id, top_n=20)
        vis_top1.append((g_list[0].score if g_list else 0.0, (g_list[0].score - g_list[1].score) if len(g_list) > 1 else 0.0))

        reg_list: list[EvidenceCandidate] = []
        if len(reg_embs) > 0:
            ri, rs = chunked_exact_topk(q_embs[idx : idx + 1], reg_embs, reg_ids, top_k=min(30, len(reg_ids)))
            reg_list = make_candidates_from_scores(ri[0], [float(x) for x in rs[0]], "region_visual", region_by_id=reg_by_id, top_n=30)

        c_r0, _ = hierarchical_retrieve(it["question"], g_list, bm25_index, reg_list, mode="r0_visual", top_n=10, ocr_by_id=ocr_by_id)
        c_r1, _ = hierarchical_retrieve(it["question"], g_list, bm25_index, reg_list, mode="r1_bm25", top_n=10, ocr_by_id=ocr_by_id)
        c_r2, _ = hierarchical_retrieve(it["question"], g_list, bm25_index, reg_list, mode="r2_rrf", top_n=10, ocr_by_id=ocr_by_id)
        c_r3, _ = hierarchical_retrieve(it["question"], g_list, bm25_index, reg_list, mode="r3_hier", top_n=10, ocr_by_id=ocr_by_id)
        c_r4, _ = hierarchical_retrieve(it["question"], g_list, bm25_index, reg_list, mode="r4_adaptive", top_n=10, ocr_by_id=ocr_by_id)
        bm25_top1.append(c_r1[0].score if c_r1 else 0.0)
        mmr = select_evidence_mmr(c_r4, query_vi=it["question"], embeddings_by_id=gallery_emb_map, max_images=fixed_top_k, min_images=1, lambda_diversity=0.72)
        q_lats_ms.append((time.perf_counter() - tq0) * 1000.0)

        r0_cands.append(c_r0)
        r1_cands.append(c_r1)
        r2_cands.append(c_r2)
        r3_cands.append(c_r3)
        r4_cands.append(c_r4)
        r5_feed.append(mmr["selected"])

    ret_ablation = {
        "R0_global_visual": _evaluate_candidate_rankings(qa_items, r0_cands, [c[:fixed_top_k] for c in r0_cands]),
        "R1_ocr_bm25": _evaluate_candidate_rankings(qa_items, r1_cands, [c[:fixed_top_k] for c in r1_cands]),
        "R2_rrf_hybrid": _evaluate_candidate_rankings(qa_items, r2_cands, [c[:fixed_top_k] for c in r2_cands]),
        "R3_hierarchical_region": _evaluate_candidate_rankings(qa_items, r3_cands, [c[:fixed_top_k] for c in r3_cands]),
        "R4_query_adaptive_fusion": _evaluate_candidate_rankings(qa_items, r4_cands, [c[:fixed_top_k] for c in r4_cands]),
        "R5_mmr_diversity": _evaluate_candidate_rankings(qa_items, r4_cands, r5_feed),
    }

    # Fixed pre-declared canonical production pipeline (NEVER selected by peeking at eval split!).
    # R4_query_adaptive_fusion + MMR (fixed_top_k=3) is tested directly against R0 baseline.
    oracle_cands = [
        [EvidenceCandidate(evidence_id=p, source_id=p, score=1.0, rank=r, modality="oracle", parent_id=p, text_snippet=ocr_by_id.get(p, "")[:200]) for r, p in enumerate(it["image_paths"], start=1)]
        for it in qa_items
    ]
    oracle_preds, oracle_meta = _eval_vqa_variant(rt, qa_items, oracle_cands, path_by_rel, qa_root, variant="oracle", group_name="oracle_qa_s", qa_mode="QA-S")
    oracle_by_qid = {r["question_id"]: r["anls"] for r in oracle_preds}

    v0_r0_preds, v0_r0_meta = _eval_vqa_variant(rt, qa_items, [c[:fixed_top_k] for c in r0_cands], path_by_rel, qa_root, variant="V0", group_name="v0_r0_baseline", qa_mode="QA-C0", oracle_by_qid=oracle_by_qid, return_logprobs=True)
    v0_r4_preds, v0_r4_meta = _eval_vqa_variant(rt, qa_items, r5_feed, path_by_rel, qa_root, variant="V0", group_name="v0_r4_mmr", qa_mode="QA-C1", oracle_by_qid=oracle_by_qid, return_logprobs=True)

    vqa_variants: dict[str, Any] = {"V0_r0_baseline": v0_r0_meta, "V0_r4_mmr": v0_r4_meta, "oracle": oracle_meta}
    active_preds = v0_r4_preds
    active_cands = r5_feed
    extra_preds: list[dict[str, Any]] = []
    if run_vqa_variants:
        v1_preds, v1_meta = _eval_vqa_variant(rt, qa_items, r5_feed, path_by_rel, qa_root, variant="V1", group_name="v1_crops_uniform", qa_mode="QA-C1", oracle_by_qid=oracle_by_qid, return_logprobs=True)
        v2_preds, v2_meta = _eval_vqa_variant(rt, qa_items, r5_feed, path_by_rel, qa_root, variant="V2", group_name="v2_evidence_tokens", qa_mode="QA-C1", oracle_by_qid=oracle_by_qid, return_logprobs=True)
        v3_preds, v3_meta = _eval_vqa_variant(rt, qa_items, r5_feed, path_by_rel, qa_root, variant="V3", group_name="v3_extract_synth", qa_mode="QA-C1", oracle_by_qid=oracle_by_qid, return_logprobs=True)
        vqa_variants.update({
            "V1_crops_uniform": {"meta": v1_meta, "summary": summarize_qa_predictions(v1_preds)["overall"]},
            "V2_evidence_tokens": {"meta": v2_meta, "summary": summarize_qa_predictions(v2_preds)["overall"]},
            "V3_extract_synth": {"meta": v3_meta, "summary": summarize_qa_predictions(v3_preds)["overall"]},
        })
        extra_preds.extend(v1_preds + v2_preds + v3_preds)
        active_preds = v2_preds

    # Verified negatives (zero OCR answer leak) + real missing evidence via production runtime.
    neg_pairs = _select_verified_negatives(qa_items, q_embs, gallery_embs, gallery_ids, ocr_by_id, max_items=10)
    neg_items = [x[0] for x in neg_pairs]
    neg_cands = [[x[1]] for x in neg_pairs]
    neg_preds, _ = _eval_vqa_variant(rt, neg_items, neg_cands, path_by_rel, qa_root, variant="V0", group_name="negative_verified", qa_mode="QA-C1", return_logprobs=True)
    for row, (_, _, meta) in zip(neg_preds, neg_pairs):
        row["negative_verification"] = meta

    missing_refused = 0
    for _ in range(5):
        rm = rt.answer_qa(question_vi="không có bằng chứng", images=[], evidence=[], qa_mode="QA-C1")
        if rm.status == "insufficient_evidence" and not rm.cited_evidence_ids:
            missing_refused += 1

    # Verification signals & Risk-Controlled Selective Answering (A0 -> A1 -> A2 -> A3 CRC)
    pos_sigs, a1_lats, a2_lats = _collect_verification_signals(rt, qa_items, active_cands, active_preds, vis_top1, bm25_top1, ocr_by_id, path_by_rel, qa_root)
    neg_vis = [(m["visual_sim"], 0.0) for _, _, m in neg_pairs]
    neg_bm25 = [float((bm25_index.search(it["question"], top_k=1) or [("", 0.0)])[0][1]) for it in neg_items]
    neg_sigs, _, _ = _collect_verification_signals(rt, neg_items, neg_cands, neg_preds, neg_vis, neg_bm25, ocr_by_id, path_by_rel, qa_root)
    for r, s in zip(active_preds, pos_sigs):
        r["signals"] = s
    for r, s in zip(neg_preds, neg_sigs):
        r["signals"] = s

    # Connected-component disjoint (fit, cal, eval) across ALL referenced images per question!
    selective_report: dict[str, Any] = {}
    if not is_regression_only:
        fit_idx, cal_idx, eval_idx = build_connected_component_splits(qa_items, fractions=(0.4, 0.3, 0.3), seed=42)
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

        # A0: always answer (baseline)
        eval_cand_losses_bin = [1.0 if (y == 0 or float(r["anls"]) < 0.5) else 0.0 for y, r in zip(eval_y, eval_rows)]
        eval_cand_losses_cont = [1.0 if y == 0 else (1.0 - float(r["anls"])) for y, r in zip(eval_y, eval_rows)]

        # A1: single confidence threshold (ocr_overlap + visual top1 proxy)
        a1_eval_confs = [0.5 * s["ocr_overlap"] + 0.5 * max(0.0, s["top1_visual"]) for s in eval_sigs]
        a1_rc = compute_risk_coverage(a1_eval_confs, eval_cand_losses_bin)

        # A2: multivariate logistic calibration fitted strictly on fit partition!
        policy = SelectiveAnswerPolicy.fit_logistic_calibrated(fit_sigs, fit_y, min_coverage=THRESHOLDS["answerable_coverage_min"], target_refusal_rate=THRESHOLDS["refusal_acc_min"])
        cal_probs = [policy.score(s) for s in cal_sigs]
        eval_probs = [policy.score(s) for s in eval_sigs]
        a2_rc_bin = compute_risk_coverage(eval_probs, eval_cand_losses_bin)
        a2_rc_cont = compute_risk_coverage(eval_probs, eval_cand_losses_cont)
        cal_metrics = compute_ece_and_brier(eval_probs, eval_y)

        # A3: Conformal Risk Control threshold selected strictly on independent cal partition!
        cal_losses_bin = [1.0 if (y == 0 or float(r["anls"]) < 0.5) else 0.0 for y, r in zip(cal_y, cal_rows)]
        crc = fit_conformal_risk_threshold(cal_probs, cal_losses_bin, alpha=0.25, bound_b=1.0)
        thr = crc["threshold"] if crc["feasible"] else policy.threshold
        e_pos = [(p >= thr, p) for p, y in zip(eval_probs, eval_y) if y == 1]
        e_neg = [(p >= thr, p) for p, y in zip(eval_probs, eval_y) if y == 0]
        cov = sum(1 for ok, _ in e_pos if ok) / max(len(e_pos), 1)
        neg_ref = sum(1 for ok, _ in e_neg if not ok) / max(len(e_neg), 1)
        comb_ref = (sum(1 for ok, _ in e_neg if not ok) + missing_refused) / max(len(e_neg) + 5, 1)
        acc_anls = [float(r["anls"]) for r, p, y in zip(eval_rows, eval_probs, eval_y) if y == 1 and p >= thr]
        false_ans = sum(1 for p, y in zip(eval_probs, eval_y) if y == 0 and p >= thr) / max(sum(1 for y in eval_y if y == 0), 1)

        selective_report = {
            "split_sizes": {"fit_pos": len(fit_idx), "cal_pos": len(cal_idx), "eval_pos": len(eval_idx), "fit_neg": n_fit_neg, "cal_neg": n_cal_neg, "eval_neg": n_neg - n_fit_neg - n_cal_neg},
            "A0_always_answer_risk_bin": round(sum(eval_cand_losses_bin) / max(len(eval_cand_losses_bin), 1), 4),
            "A1_single_conf_aurc_bin": a1_rc["aurc"],
            "A2_logistic_policy": {"weights": policy.weights, "bias": policy.bias, "fit_threshold": policy.threshold},
            "A2_risk_coverage_bin": a2_rc_bin,
            "A2_risk_coverage_cont": a2_rc_cont,
            "A2_calibration": cal_metrics,
            "A3_crc": crc,
            "A3_eval_answerable_coverage": round(cov, 4),
            "A3_eval_verified_neg_refusal": round(neg_ref, 4),
            "A3_eval_combined_refusal": round(comb_ref, 4),
            "A3_accepted_answer_avg_anls": round(sum(acc_anls) / max(len(acc_anls), 1), 4),
            "A3_false_answer_rate": round(false_ans, 4),
            "a1_verify_latency": latency_stats(a1_lats),
            "a2_verify_latency": latency_stats(a2_lats),
        }
    else:
        selective_report = {
            "calibration_mode": "regression_observed_frozen50_no_fitting",
            "note": "frozen_50 is observed regression-only; thresholds never fitted on it.",
            "a1_pos_coverage": round(sum(1 for s in pos_sigs if s["sufficiency_label"] == "sufficient") / max(len(pos_sigs), 1), 4),
            "a1_neg_refusal": round(sum(1 for s in neg_sigs if s["sufficiency_label"] == "insufficient") / max(len(neg_sigs), 1), 4),
            "missing_refusal": round(missing_refused / 5.0, 4),
        }

    oracle_sum = summarize_qa_predictions(oracle_preds)
    r0_sum = summarize_qa_predictions(v0_r0_preds)
    active_sum = summarize_qa_predictions(active_preds)
    paired_delta = compute_paired_bootstrap_ci([r["anls"] for r in active_preds], [r["anls"] for r in v0_r0_preds], seed=42)
    r4_r5 = ret_ablation["R4_query_adaptive_fusion"]

    ref_val = selective_report.get("A3_eval_combined_refusal", (sum(1 for s in neg_sigs if s["sufficiency_label"] == "insufficient") + missing_refused) / max(len(neg_sigs) + 5, 1))
    cov_val = selective_report.get("A3_eval_answerable_coverage", selective_report.get("a1_pos_coverage", 1.0))

    gates = [
        gate("evidence_recall_at_5_r4", r4_r5["recall_at_5"] >= THRESHOLDS["evidence_recall5_min"], r4_r5["recall_at_5"], THRESHOLDS["evidence_recall5_min"]),
        gate("rag_anls_min", active_sum["overall"]["ANLS"] >= THRESHOLDS["rag_anls_min"], active_sum["overall"]["ANLS"], THRESHOLDS["rag_anls_min"], note=f"vs V0_r0={r0_sum['overall']['ANLS']} delta={paired_delta['mean_delta']:+.4f} CI95=[{paired_delta['ci_low']:+.4f},{paired_delta['ci_high']:+.4f}]"),
        gate("oracle_qa_anls_vs_ref", oracle_sum["overall"]["ANLS"] >= (G4_REF["oracle_qa_anls"] if is_regression_only else 0.7004) - THRESHOLDS["max_oracle_anls_drop_pp"], oracle_sum["overall"]["ANLS"], round((G4_REF["oracle_qa_anls"] if is_regression_only else 0.7004) - THRESHOLDS["max_oracle_anls_drop_pp"], 4)),
        gate("verified_negative_refusal_accuracy", ref_val >= THRESHOLDS["refusal_acc_min"], round(ref_val, 4), THRESHOLDS["refusal_acc_min"]),
        gate("answerable_coverage_min", cov_val >= THRESHOLDS["answerable_coverage_min"], round(cov_val, 4), THRESHOLDS["answerable_coverage_min"]),
        gate("rag_schema_valid_rate", active_sum["overall"]["schema_valid_rate"] >= THRESHOLDS["schema_valid_min"], active_sum["overall"]["schema_valid_rate"], THRESHOLDS["schema_valid_min"]),
        gate("semantic_claim_support", None, "unannotated_not_evaluated", None, note="ViInfographicVQA lacks claim-level span annotations."),
    ]
    section = {
        "split_label": split_label,
        "is_regression_only_observed": is_regression_only,
        "qwen3_vl_spatial_factor": rt.qa_adapter().grid_spec.spatial_factor,
        "gallery_images_used": len(gallery_ids),
        "gallery_images_available": total_avail,
        "region_index_count": len(reg_records),
        "ocr_cache": ocr_meta,
        "retrieval_ablation": ret_ablation,
        "vqa_variants": vqa_variants,
        "oracle_qa_s": oracle_sum,
        "rag_v0_r0_baseline": r0_sum,
        "rag_active": active_sum,
        "paired_bootstrap_vs_r0": paired_delta,
        "error_taxonomy": dict(Counter(r["error_type"] for r in active_preds)),
        "selective_answering": selective_report,
        "missing_evidence_refused": f"{missing_refused}/5",
    }
    perf = {
        "gallery_images": len(gallery_ids),
        "region_count": len(reg_records),
        "global_index_s": global_index_s,
        "region_index_s": reg_index_s,
        "ocr_index_s": ocr_meta["index_time_s"],
        "query_retrieval_latency": latency_stats(q_lats_ms),
    }
    all_preds = oracle_preds + v0_r0_preds + v0_r4_preds + extra_preds + neg_preds
    return {"section": section, "gates": gates}, perf, all_preds


def run_rag_ablation_suite(
    rt: AIRuntime,
    torch_mod: Any,
    lock: ReleaseLock,
    work_dir: Path,
    *,
    dataset_substr: str = "vms-qlora-corpus-v2",
    split_filename: str = "dev_60.jsonl",
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    data_file = find_input_file(split_filename, dataset_substr)
    raw = data_file.read_text(encoding="utf-8")
    items = normalize_qa_items([json.loads(ln) for ln in raw.splitlines() if ln.strip()])
    items = enrich_answer_sources_from_raw(items, data_file.parent)
    ds_hashes = {"dev_60_jsonl": sha256_file(data_file)}
    body, perf, preds = _run_hierarchical_rag_core(
        rt, items, data_file.parent, work_dir / "ocr_cache_v2_dev_60.json",
        fixed_top_k=3, max_gallery_images=250, gallery_seed=42, run_vqa_variants=True,
        split_label="dev_60_disjoint", is_regression_only=False,
    )
    return body, perf, preds, ds_hashes


def run_rag_regression_suite(
    rt: AIRuntime,
    torch_mod: Any,
    lock: ReleaseLock,
    work_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    frozen_qa = find_input_file("frozen_qa.json", "vms-viinfographic-test")
    items = normalize_qa_items(json.loads(frozen_qa.read_text(encoding="utf-8")))
    items = enrich_answer_sources_from_raw(items, frozen_qa.parent)
    ds_hashes = {"frozen_50_json": sha256_file(frozen_qa)}
    body, perf, preds = _run_hierarchical_rag_core(
        rt, items, frozen_qa.parent, work_dir / "ocr_cache_v2_frozen_50.json",
        fixed_top_k=3, max_gallery_images=250, gallery_seed=42, run_vqa_variants=False,
        split_label="frozen_50_observed_regression_only", is_regression_only=True,
    )
    return body, perf, preds, ds_hashes
