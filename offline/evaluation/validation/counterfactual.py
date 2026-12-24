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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.vietmedia.grounding import EvidenceCandidate
from src.vietmedia.retrieval import tokenize_vi

_VI_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
)
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")


def summarize_ocr_quality(
    texts: dict[str, str], qa_items: list[dict[str, Any]], *, latency_ms_list: list[float], backend: str, device: str
) -> dict[str, Any]:
    """Measure OCR retention (Vietnamese diacritics, digits, non-empty) + downstream R1 BM25."""
    ids, lats = sorted(texts.keys()), sorted(latency_ms_list)
    n_imgs, all_chars = max(len(ids), 1), "".join(texts[k] for k in sorted(texts.keys()))
    alpha_count = sum(c.isalpha() for c in all_chars)
    eval_items = [it for it in qa_items if set(it["image_paths"]).issubset(texts.keys())]
    non_empty = sum(bool(texts[k].strip()) for k in ids)
    p95 = round(lats[min(len(lats) - 1, int(0.95 * len(lats)))], 2) if lats else 0.0
    from offline.evaluation.validation.rag.diag_outputs import eval_bm25_downstream

    return {
        "backend": backend,
        "device": device,
        "images": len(ids),
        "non_empty_images": non_empty,
        "non_empty_rate": round(non_empty / n_imgs, 4),
        "avg_chars": round(len(all_chars) / n_imgs, 1),
        "avg_tokens": round(sum(len(tokenize_vi(texts[k])) for k in ids) / n_imgs, 1),
        "vi_diacritic_char_ratio": round(len(_VI_DIACRITIC_RE.findall(all_chars)) / max(alpha_count, 1), 4),
        "total_digit_tokens": sum(len(_NUM_RE.findall(texts[k])) for k in ids),
        "avg_latency_ms": round(sum(lats) / max(len(lats), 1), 2),
        "p95_latency_ms": p95,
        **eval_bm25_downstream(texts, eval_items),
    }


def _select_ocr_winner(e_sum: dict[str, Any], paddle_sum: dict[str, Any]) -> tuple[str, str]:
    e_score = (e_sum["downstream_bm25_r5"], e_sum["downstream_bm25_mrr10"], e_sum["answer_verbatim_in_gt_ocr_rate"])
    p_score = (
        paddle_sum["downstream_bm25_r5"],
        paddle_sum["downstream_bm25_mrr10"],
        paddle_sum["answer_verbatim_in_gt_ocr_rate"],
    )
    if p_score > e_score:
        return "paddleocr", f"paddleocr beat easyocr on R1 BM25/OCR tuple {p_score} > {e_score}"
    return "easyocr", f"easyocr beat/tied paddleocr on R1 BM25/OCR tuple {e_score} >= {p_score}"


def _run_paddleocr_benchmark(
    image_ids: list[str],
    path_by_rel: dict[str, Path],
    qa_items: list[dict[str, Any]],
    out_dir: Path,
    e_sum: dict[str, Any],
) -> dict[str, Any]:
    from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context

    adapter = VietnameseOCRAdapter(lang="vi", backend="paddleocr")
    adapter.load()
    p_texts, p_lats = {}, []
    for gid in image_ids:
        t0 = time.perf_counter()
        spans = adapter.extract_text(path_by_rel[gid])
        p_lats.append((time.perf_counter() - t0) * 1000.0)
        p_texts[gid] = format_ocr_context(spans, min_confidence=0.35, max_chars=2400)
    paddle_sum = summarize_ocr_quality(p_texts, qa_items, latency_ms_list=p_lats, backend="paddleocr", device="cpu")
    (out_dir / "paddleocr_subset_cache.json").write_text(
        json.dumps({"backend": "paddleocr", "texts": p_texts}, ensure_ascii=False), encoding="utf-8"
    )
    rec_backend, reason = _select_ocr_winner(e_sum, paddle_sum)
    return {
        "paddleocr": paddle_sum,
        "paddleocr_status": "ok",
        "recommended_backend": rec_backend,
        "selection_reason": reason,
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
    e_sum = summarize_ocr_quality(
        {k: easyocr_texts.get(k, "") for k in image_ids},
        qa_items,
        latency_ms_list=easyocr_lats_ms,
        backend="easyocr",
        device=easyocr_device,
    )
    out: dict[str, Any] = {
        "image_count": len(image_ids),
        "easyocr": e_sum,
        "paddleocr": None,
        "paddleocr_status": "not_run",
        "recommended_backend": "easyocr",
        "selection_reason": "",
    }
    try:
        out.update(_run_paddleocr_benchmark(image_ids, path_by_rel, qa_items, out_dir, e_sum))
    except Exception as exc:
        out["paddleocr_status"] = f"error:{type(exc).__name__}:{str(exc)[:240]}"
        out["selection_reason"] = "paddleocr unavailable in environment; reported explicitly without silent fallback."
    return out


def _is_numeric_item(it: dict[str, Any]) -> bool:
    ans = str(it.get("answer", ""))
    return bool(_NUM_RE.search(ans))


def _classify_gap_cause(
    it: dict[str, Any],
    ora: dict[str, Any],
    rag: dict[str, Any],
    rel_p: dict[str, Any],
    rh_anls: float,
    overlap: int,
    gt_len: int,
    abstained: bool,
) -> str:
    o_anls, r_anls, ro_anls = float(ora["anls"]), float(rag["anls"]), float(rel_p["anls"])
    if abstained and o_anls >= 0.5:
        return "incorrect_abstention"
    if overlap == 0:
        return "missing_relevant_sources"
    if overlap < gt_len:
        return "incomplete_multi_image_evidence"
    if r_anls >= 0.5:
        return "ok"
    if ro_anls >= r_anls + 0.15 or (o_anls >= 0.5 and ro_anls >= 0.5):
        return "distractor_interference"
    return _classify_perception_or_reasoning_gap(it, rag, r_anls, rh_anls)


def _classify_perception_or_reasoning_gap(
    it: dict[str, Any], rag: dict[str, Any], r_anls: float, rh_anls: float
) -> str:
    if rh_anls >= r_anls + 0.20:
        return "resolution_limited"
    if _is_numeric_item(it):
        return "numerical_cross_image_reasoning" if it["kind"] == "multi" else "numerical_reasoning_or_ocr"
    if float(rag.get("token_f1", 0.0)) >= 0.50:
        return "answer_format_mismatch"
    return "cross_image_reasoning" if it["kind"] == "multi" else "ocr_or_visual_perception"


def _aggregate_gap_bucket(bucket: dict[str, list[tuple[float, float]]], total_n: int) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for k in sorted(bucket.keys()):
        pairs = bucket[k]
        m = len(pairs)
        oa, ra = sum(x for x, _ in pairs) / m, sum(y for _, y in pairs) / m
        contrib = round(sum(y - x for x, y in pairs) / total_n, 4)
        res[k] = {
            "n": m,
            "oracle_anls": round(oa, 4),
            "rag_anls": round(ra, 4),
            "delta": round(ra - oa, 4),
            "contribution_to_overall_gap": contrib,
        }
    return res


def _record_gap_sample(
    idx: int,
    it: dict[str, Any],
    ora: dict[str, Any],
    rag: dict[str, Any],
    rel_p: dict[str, Any],
    res_high_preds: list[dict[str, Any]] | None,
    selective_flags: list[bool] | None,
    cands_by_q: list[list[EvidenceCandidate]] | None,
    buckets: dict[str, dict[str, list[tuple[float, float]]]],
    cause_by_qid: dict[str, str],
    cause_counter: Counter[str],
) -> None:
    gt_set = set(it["image_paths"])
    raw_sup = rag.get("supplied_images")
    sup_set = set(raw_sup if raw_sup else ([c.source_id for c in cands_by_q[idx]] if cands_by_q else []))
    rh_anls = float(res_high_preds[idx]["anls"]) if res_high_preds else float(rag["anls"])
    abstained = selective_flags is not None and not selective_flags[idx]
    cause = _classify_gap_cause(it, ora, rag, rel_p, rh_anls, len(gt_set & sup_set), len(gt_set), abstained)
    cause_by_qid[str(it["question_id"])] = cause
    cause_counter[cause] += 1
    pair = (float(ora["anls"]), float(rag["anls"]))
    buckets["by_cause"][cause].append(pair)
    buckets["by_answer_source"][str(it.get("answer_source") or "unknown")].append(pair)
    buckets["by_kind"][str(it["kind"])].append(pair)
    buckets["by_gt_image_count"][f"gt_k={len(gt_set)}"].append(pair)
    buckets["by_numeric"]["numeric" if _is_numeric_item(it) else "non_numeric"].append(pair)


def _summarize_gap_outputs(
    items: list[dict[str, Any]],
    oracle_preds: list[dict[str, Any]],
    rag_preds: list[dict[str, Any]],
    rel_only_preds: list[dict[str, Any]],
    res_low_preds: list[dict[str, Any]] | None,
    res_high_preds: list[dict[str, Any]] | None,
    buckets: dict[str, dict[str, list[tuple[float, float]]]],
    cause_counter: Counter[str],
    cause_by_qid: dict[str, str],
) -> dict[str, Any]:
    n = max(len(items), 1)
    ora_mean = sum(float(r["anls"]) for r in oracle_preds) / n
    rag_mean = sum(float(r["anls"]) for r in rag_preds) / n
    rel_mean = sum(float(r["anls"]) for r in rel_only_preds) / n
    res_pairs = {
        k: round(sum(float(r["anls"]) for r in preds) / n, 4)
        for k, preds in (("resolution_0p8m_anls", res_low_preds), ("resolution_1p8m_anls", res_high_preds))
        if preds is not None
    }
    return {
        "n": len(items),
        "oracle_anls": round(ora_mean, 4),
        "rag_anls": round(rag_mean, 4),
        "retrieved_relevant_only_anls": round(rel_mean, 4),
        "total_oracle_to_rag_gap": round(rag_mean - ora_mean, 4),
        "distractor_interference_delta": round(rag_mean - rel_mean, 4),
        "cause_counts": dict(cause_counter),
        **{k: _aggregate_gap_bucket(v, n) for k, v in buckets.items()},
        "cause_by_qid": cause_by_qid,
        **res_pairs,
    }


def attribute_counterfactual_gaps(
    items: list[dict[str, Any]],
    *,
    oracle_preds: list[dict[str, Any]],
    rag_preds: list[dict[str, Any]],
    rel_only_preds: list[dict[str, Any]],
    **kw: Any,
) -> dict[str, Any]:
    """Quantify every failure root cause and its exact contribution to the Oracle-to-RAG ANLS gap."""
    res_low, res_high = kw.get("res_low_preds"), kw.get("res_high_preds")
    sel_flags, cands = kw.get("selective_flags"), kw.get("cands_by_q")
    buckets: dict[str, dict[str, list[tuple[float, float]]]] = {
        k: defaultdict(list) for k in ("by_cause", "by_answer_source", "by_kind", "by_gt_image_count", "by_numeric")
    }
    cause_by_qid: dict[str, str] = {}
    cause_counter: Counter[str] = Counter()
    for idx, (it, ora, rag, rel_p) in enumerate(zip(items, oracle_preds, rag_preds, rel_only_preds)):
        _record_gap_sample(idx, it, ora, rag, rel_p, res_high, sel_flags, cands, buckets, cause_by_qid, cause_counter)
    return _summarize_gap_outputs(
        items, oracle_preds, rag_preds, rel_only_preds, res_low, res_high, buckets, cause_counter, cause_by_qid
    )
