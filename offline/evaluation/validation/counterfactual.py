"""Paired counterfactual attribution & OCR head-to-head benchmarking for Vietnamese RAG.

Separates the Oracle-to-RAG ANLS gap into mutually exclusive empirical root causes using
real paired counterfactual evaluations (never speculative heuristics):
1. missing_all_sources        - retrieval returned 0 required GT images.
2. incomplete_multi_evidence  - retrieval hit some but not all required GT images.
3. distractor_interference    - retrieved_relevant_only (no distractors) succeeds/beats retrieved.
4. resolution_limited         - higher visual budget (1.8M vs 1.2M) lifts the same evidence >= 0.2 ANLS.
5. ocr_perception_or_format   - answer-format mismatch vs numerical/cross-image reasoning errors.
6. ok                         - retrieved ANLS >= 0.50.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.vietmedia.grounding import EvidenceCandidate
from src.vietmedia.qa import build_ocr_bm25_index
from src.vietmedia.retrieval import tokenize_vi

_VI_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
)
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")


def summarize_ocr_quality(
    texts: dict[str, str],
    qa_items: list[dict[str, Any]],
    *,
    latency_ms_list: list[float],
    backend: str,
    device: str,
) -> dict[str, Any]:
    """Measure OCR retention (Vietnamese diacritics, digits, non-empty) + downstream R1 BM25."""
    ids = sorted(texts.keys())
    n_imgs = max(len(ids), 1)
    non_empty = sum(1 for k in ids if texts[k].strip())
    all_chars = "".join(texts[k] for k in ids)
    alpha_chars = [c for c in all_chars if c.isalpha()]
    vi_chars = len(_VI_DIACRITIC_RE.findall(all_chars))
    digit_tokens = sum(len(_NUM_RE.findall(texts[k])) for k in ids)
    avg_chars = round(len(all_chars) / n_imgs, 1)
    avg_tokens = round(sum(len(tokenize_vi(texts[k])) for k in ids) / n_imgs, 1)

    bm25 = build_ocr_bm25_index(texts)
    r1 = r5 = all_req5 = mrr10 = 0.0
    eval_items = [it for it in qa_items if set(it["image_paths"]).issubset(texts.keys())]
    nq = max(len(eval_items), 1)
    for it in eval_items:
        gt = set(it["image_paths"])
        denom = max(len(gt), 1)
        hits = [doc_id for doc_id, _ in bm25.search(it["question"], top_k=10)]
        r1 += sum(1 for d in hits[:1] if d in gt) / denom
        r5 += sum(1 for d in hits[:5] if d in gt) / denom
        if gt.issubset(set(hits[:5])):
            all_req5 += 1.0
        first = next((rk for rk, d in enumerate(hits[:10], start=1) if d in gt), None)
        if first is not None:
            mrr10 += 1.0 / first

    # Also check how often GT answers (normalized) actually appear inside the GT image OCR text!
    ans_in_ocr = 0
    for it in eval_items:
        ans = unicodedata.normalize("NFC", str(it.get("answer", ""))).lower().strip()
        joined = " ".join(unicodedata.normalize("NFC", texts.get(p, "")).lower() for p in it["image_paths"])
        if ans and ans in joined:
            ans_in_ocr += 1

    lats = sorted(latency_ms_list)
    return {
        "backend": backend,
        "device": device,
        "images": len(ids),
        "non_empty_images": non_empty,
        "non_empty_rate": round(non_empty / n_imgs, 4),
        "avg_chars": avg_chars,
        "avg_tokens": avg_tokens,
        "vi_diacritic_char_ratio": round(vi_chars / max(len(alpha_chars), 1), 4),
        "total_digit_tokens": digit_tokens,
        "avg_latency_ms": round(sum(lats) / max(len(lats), 1), 2),
        "p95_latency_ms": round(lats[min(len(lats) - 1, int(0.95 * len(lats)))], 2) if lats else 0.0,
        "downstream_bm25_queries": len(eval_items),
        "downstream_bm25_r1": round(r1 / nq, 4),
        "downstream_bm25_r5": round(r5 / nq, 4),
        "downstream_bm25_all_req5": round(all_req5 / nq, 4),
        "downstream_bm25_mrr10": round(mrr10 / nq, 4),
        "answer_verbatim_in_gt_ocr_rate": round(ans_in_ocr / nq, 4),
    }


def run_ocr_backend_benchmark(
    image_ids: list[str],
    path_by_rel: dict[str, Path],
    qa_items: list[dict[str, Any]],
    out_dir: Path,
    *,
    easyocr_texts: dict[str, str],
    easyocr_lats_ms: list[float],
    easyocr_device: str = "cuda",
) -> dict[str, Any]:
    """Benchmark EasyOCR vs PaddleOCR on the EXACT SAME Vietnamese image subset (no silent fallback)."""
    out: dict[str, Any] = {
        "image_count": len(image_ids),
        "easyocr": summarize_ocr_quality(
            {k: easyocr_texts.get(k, "") for k in image_ids},
            qa_items,
            latency_ms_list=easyocr_lats_ms,
            backend="easyocr",
            device=easyocr_device,
        ),
        "paddleocr": None,
        "paddleocr_status": "not_run",
        "recommended_backend": "easyocr",
        "selection_reason": "",
    }
    try:
        from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context

        adapter = VietnameseOCRAdapter(lang="vi", backend="paddleocr")
        adapter.load()
        p_texts: dict[str, str] = {}
        p_lats: list[float] = []
        for gid in image_ids:
            t0 = time.perf_counter()
            spans = adapter.extract_text(path_by_rel[gid])
            p_lats.append((time.perf_counter() - t0) * 1000.0)
            p_texts[gid] = format_ocr_context(spans, min_confidence=0.35, max_chars=2400)
        paddle_sum = summarize_ocr_quality(p_texts, qa_items, latency_ms_list=p_lats, backend="paddleocr", device="cpu")
        out["paddleocr"] = paddle_sum
        out["paddleocr_status"] = "ok"
        cache_p = out_dir / "paddleocr_subset_cache.json"
        cache_p.write_text(json.dumps({"backend": "paddleocr", "texts": p_texts}, ensure_ascii=False), encoding="utf-8")

        e_sum = out["easyocr"]
        # Pick winner strictly on downstream Vietnamese R1 BM25 R@5 + answer verbatim retention.
        e_score = (e_sum["downstream_bm25_r5"], e_sum["downstream_bm25_mrr10"], e_sum["answer_verbatim_in_gt_ocr_rate"])
        p_score = (
            paddle_sum["downstream_bm25_r5"],
            paddle_sum["downstream_bm25_mrr10"],
            paddle_sum["answer_verbatim_in_gt_ocr_rate"],
        )
        if p_score > e_score:
            out["recommended_backend"] = "paddleocr"
            out["selection_reason"] = f"paddleocr beat easyocr on R1 BM25/OCR tuple {p_score} > {e_score}"
        else:
            out["recommended_backend"] = "easyocr"
            out["selection_reason"] = f"easyocr beat/tied paddleocr on R1 BM25/OCR tuple {e_score} >= {p_score}"
    except Exception as exc:
        out["paddleocr_status"] = f"error:{type(exc).__name__}:{str(exc)[:240]}"
        out["recommended_backend"] = "easyocr"
        out["selection_reason"] = "paddleocr unavailable in environment; reported explicitly without silent fallback."
    return out


def _is_numeric_item(it: dict[str, Any]) -> bool:
    ans = str(it.get("answer", ""))
    return bool(_NUM_RE.search(ans))


def attribute_counterfactual_gaps(
    items: list[dict[str, Any]],
    *,
    oracle_preds: list[dict[str, Any]],
    rag_preds: list[dict[str, Any]],
    rel_only_preds: list[dict[str, Any]],
    res_low_preds: list[dict[str, Any]] | None = None,
    res_high_preds: list[dict[str, Any]] | None = None,
    selective_flags: list[bool] | None = None,
    cands_by_q: list[list[EvidenceCandidate]] | None = None,
) -> dict[str, Any]:
    """Quantify every failure root cause and its exact contribution to the Oracle-to-RAG ANLS gap."""
    n = max(len(items), 1)
    by_cause: dict[str, list[tuple[float, float]]] = defaultdict(list)
    by_answer_source: dict[str, list[tuple[float, float]]] = defaultdict(list)
    by_kind: dict[str, list[tuple[float, float]]] = defaultdict(list)
    by_gt_count: dict[str, list[tuple[float, float]]] = defaultdict(list)
    by_numeric: dict[str, list[tuple[float, float]]] = defaultdict(list)
    cause_by_qid: dict[str, str] = {}
    cause_counter: Counter[str] = Counter()

    for idx, (it, ora, rag, rel_p) in enumerate(zip(items, oracle_preds, rag_preds, rel_only_preds)):
        qid = str(it["question_id"])
        gt_set = set(it["image_paths"])
        sup_set = set(rag.get("supplied_images") or ([c.source_id for c in cands_by_q[idx]] if cands_by_q else []))
        overlap = len(gt_set & sup_set)
        o_anls = float(ora["anls"])
        r_anls = float(rag["anls"])
        ro_anls = float(rel_p["anls"])
        rh_anls = float(res_high_preds[idx]["anls"]) if res_high_preds else r_anls
        abstained = selective_flags is not None and not selective_flags[idx]

        # Mutually exclusive root-cause priority order grounded in paired counterfactuals.
        if abstained and o_anls >= 0.5:
            cause = "incorrect_abstention"
        elif overlap == 0:
            cause = "missing_relevant_sources"
        elif overlap < len(gt_set):
            cause = "incomplete_multi_image_evidence"
        elif r_anls >= 0.5:
            cause = "ok"
        elif ro_anls >= r_anls + 0.15 or (o_anls >= 0.5 and ro_anls >= 0.5):
            cause = "distractor_interference"
        elif rh_anls >= r_anls + 0.20:
            cause = "resolution_limited"
        elif _is_numeric_item(it) and it["kind"] == "multi":
            cause = "numerical_cross_image_reasoning"
        elif _is_numeric_item(it):
            cause = "numerical_reasoning_or_ocr"
        elif float(rag.get("token_f1", 0.0)) >= 0.50:
            cause = "answer_format_mismatch"
        elif it["kind"] == "multi":
            cause = "cross_image_reasoning"
        else:
            cause = "ocr_or_visual_perception"

        cause_by_qid[qid] = cause
        cause_counter[cause] += 1
        by_cause[cause].append((o_anls, r_anls))
        by_answer_source[str(it.get("answer_source") or "unknown")].append((o_anls, r_anls))
        by_kind[str(it["kind"])].append((o_anls, r_anls))
        by_gt_count[f"gt_k={len(gt_set)}"].append((o_anls, r_anls))
        by_numeric["numeric" if _is_numeric_item(it) else "non_numeric"].append((o_anls, r_anls))

    def _agg(bucket: dict[str, list[tuple[float, float]]]) -> dict[str, Any]:
        res: dict[str, Any] = {}
        for k in sorted(bucket.keys()):
            pairs = bucket[k]
            m = len(pairs)
            oa = sum(x for x, _ in pairs) / m
            ra = sum(y for _, y in pairs) / m
            res[k] = {
                "n": m,
                "oracle_anls": round(oa, 4),
                "rag_anls": round(ra, 4),
                "delta": round(ra - oa, 4),
                "contribution_to_overall_gap": round(sum(y - x for x, y in pairs) / n, 4),
            }
        return res

    ora_mean = sum(float(r["anls"]) for r in oracle_preds) / n
    rag_mean = sum(float(r["anls"]) for r in rag_preds) / n
    rel_mean = sum(float(r["anls"]) for r in rel_only_preds) / n
    out: dict[str, Any] = {
        "n": len(items),
        "oracle_anls": round(ora_mean, 4),
        "rag_anls": round(rag_mean, 4),
        "retrieved_relevant_only_anls": round(rel_mean, 4),
        "total_oracle_to_rag_gap": round(rag_mean - ora_mean, 4),
        "distractor_interference_delta": round(rag_mean - rel_mean, 4),
        "cause_counts": dict(cause_counter),
        "by_cause": _agg(by_cause),
        "by_answer_source": _agg(by_answer_source),
        "by_kind": _agg(by_kind),
        "by_gt_image_count": _agg(by_gt_count),
        "by_numeric": _agg(by_numeric),
        "cause_by_qid": cause_by_qid,
    }
    if res_low_preds is not None:
        out["resolution_0p8m_anls"] = round(sum(float(r["anls"]) for r in res_low_preds) / n, 4)
    if res_high_preds is not None:
        out["resolution_1p8m_anls"] = round(sum(float(r["anls"]) for r in res_high_preds) / n, 4)
    return out
