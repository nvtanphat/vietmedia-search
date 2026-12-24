"""Per-config evaluation, VRAM scoping, and selective-answering helpers for multi-hop RAG."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from offline.evaluation import score_qa_prediction, summarize_qa_predictions
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.serving.runtime import AIRuntime

from ..common import latency_stats
from ..rag import _evaluate_candidate_rankings, classify_rag_error, make_candidates_from_scores
from .ocr_plans import answer_evidence_conditioned
from .retrieval import retrieve_evidence_aware
from .selective_ops import eval_selective_on_split, score_selective_policy  # noqa: F401


def _summarize_with_breakdown(rows: list[dict[str, Any]]) -> dict[str, Any]:
    s = summarize_qa_predictions(rows)["overall"]
    by_kind: dict[str, list[float]] = {"single": [], "multi": []}
    by_src: dict[str, list[float]] = {}
    lats: list[float] = []
    feed_total = 0
    for r in rows:
        anls_val = float(r["anls"])
        by_kind.setdefault(r["kind"], []).append(anls_val)
        by_src.setdefault(str(r.get("answer_source") or "unknown"), []).append(anls_val)
        lats.append(float(r.get("latency_ms") or 0.0))
        feed_total += len(r.get("supplied_images") or [])
    by_src_summary = {k: {"n": len(v), "ANLS": round(sum(v) / len(v), 4)} for k, v in sorted(by_src.items())}
    sing, mult = by_kind["single"], by_kind["multi"]
    return {
        **s,
        "single_anls": round(sum(sing) / len(sing), 4) if sing else 0.0,
        "multi_anls": round(sum(mult) / len(mult), 4) if mult else 0.0,
        "by_answer_source": by_src_summary,
        "avg_feed_images": round(feed_total / max(len(rows), 1), 2),
        "latency": latency_stats(lats),
        "throughput_qps": round(len(rows) / max(sum(lats) / 1000.0, 1e-6), 4),
    }


def _peak_reserved_bytes(torch_mod: Any) -> int:
    return int(torch_mod.cuda.max_memory_reserved(0)) if torch_mod is not None and torch_mod.cuda.is_available() else 0


def _reset_peak_vram(torch_mod: Any) -> None:
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.reset_peak_memory_stats(0)


def _infer_plan_item(
    rt: AIRuntime, item: dict[str, Any], sel_ids: list[str], img_map: dict[str, Path], use_r3: bool
) -> tuple[dict[str, Any], dict[str, Any]]:
    imgs = [Image.open(img_map[p]).convert("RGB") for p in sel_ids]
    ev = [EvidenceItem(evidence_id=f"ev_{i}", source_image_id=p, media_type="image") for i, p in enumerate(sel_ids)]
    if use_r3:
        resp, r3_meta = answer_evidence_conditioned(
            rt, question_vi=item["question"], images=imgs, evidence=ev, qa_mode="QA-C0", return_logprobs=True
        )
    else:
        resp = rt.answer_qa(
            question_vi=item["question"], images=imgs, evidence=ev, qa_mode="QA-C0", return_logprobs=True
        )
        r3_meta = {"triggered": False, "dropped_distractors": [], "calc_result": None, "all_absent": False}
    ev_set = {e.evidence_id for e in ev}
    valid_cites = bool(resp.cited_evidence_ids) and all(cid in ev_set for cid in resp.cited_evidence_ids)
    scored = score_qa_prediction(
        item,
        pred_answer=resp.answer_vi if resp.status == "answered" else "",
        status=resp.status,
        latency_ms=float(resp.latency_ms or 0.0),
        validation_error=resp.validation_error,
        citation_reference_valid=(resp.status != "answered") or valid_cites,
    )
    row = {
        **scored,
        "supplied_images": list(sel_ids),
        "gt_images": list(item["image_paths"]),
        "mean_logprob": resp.mean_logprob,
    }
    return row, r3_meta


def _eval_single_plan_item(
    rt: AIRuntime,
    item: dict[str, Any],
    sel_ids: list[str],
    extra_ms: float,
    img_map: dict[str, Path],
    use_r3: bool,
    target_cache: dict[tuple[Any, ...], tuple[dict[str, Any], dict[str, Any]]],
    plan_name: str,
    split_tag: str,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    cache_key = (item["question_id"], tuple(sel_ids), "r3" if use_r3 else "v0")
    if cache_key in target_cache:
        cached_row, r3_meta = target_cache[cache_key]
        row = {
            **cached_row,
            "suite_group": f"{split_tag}:{plan_name}",
            "latency_ms": round(float(cached_row["latency_ms"]) + float(extra_ms), 2),
        }
        return row, r3_meta, True
    raw_row, r3_meta = _infer_plan_item(rt, item, sel_ids, img_map, use_r3)
    target_cache[cache_key] = (dict(raw_row), dict(r3_meta))
    row = {
        **raw_row,
        "suite_group": f"{split_tag}:{plan_name}",
        "latency_ms": round(float(raw_row["latency_ms"]) + float(extra_ms), 2),
    }
    return row, r3_meta, False


def _summarize_plan_run(
    items: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    ranked_by_q: list[list[str]],
    sel_ids_by_q: list[list[str]],
    r3_stats: Counter[str],
    dropped_total: int,
    calc_hits: int,
    cache_hits: int,
    torch_mod: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    ranked_cands = [
        make_candidates_from_scores(rk, [1.0 / (i + 1) for i in range(len(rk))], "multihop") for rk in ranked_by_q
    ]
    feed_cands = [
        make_candidates_from_scores(sd, [1.0 / (i + 1) for i in range(len(sd))], "multihop") for sd in sel_ids_by_q
    ]
    err_tax = Counter(
        classify_rag_error(
            kind=it["kind"],
            gt_set=set(it["image_paths"]),
            supplied_set=set(sids),
            status=r["status"],
            anls=float(r["anls"]),
        )
        for it, r, sids in zip(items, rows, sel_ids_by_q)
    )
    meta = {
        "r3_triggered": int(r3_stats["triggered"]),
        "r3_all_absent_refused": int(r3_stats["all_absent_refused"]),
        "r3_dropped_distractors": dropped_total,
        "r3_calc_hits": calc_hits,
        "cache_hits": cache_hits,
        "peak_vram_reserved_bytes": _peak_reserved_bytes(torch_mod),
        "error_taxonomy": dict(err_tax),
    }
    return {
        **_summarize_with_breakdown(rows),
        "retrieval": _evaluate_candidate_rankings(items, ranked_cands, feed_cands),
    }, meta


def eval_plan(
    rt: AIRuntime,
    items: list[dict[str, Any]],
    plan_name: str,
    *,
    sel_ids_by_q: list[list[str]],
    ranked_by_q: list[list[str]],
    extra_lat_ms_by_q: list[float],
    img_map: dict[str, Path],
    use_r3: bool,
    qa_cache: dict[tuple[Any, ...], tuple[dict[str, Any], dict[str, Any]]],
    r3_cache: dict[tuple[Any, ...], tuple[dict[str, Any], dict[str, Any]]],
    preds_out: list[dict[str, Any]],
    split_tag: str,
    torch_mod: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    _reset_peak_vram(torch_mod)
    rows: list[dict[str, Any]] = []
    r3_stats: Counter[str] = Counter()
    dropped_total = calc_hits = cache_hits = 0
    target_cache = r3_cache if use_r3 else qa_cache
    for item, sel_ids, extra_ms in zip(items, sel_ids_by_q, extra_lat_ms_by_q):
        row, r3_meta, is_hit = _eval_single_plan_item(
            rt, item, sel_ids, extra_ms, img_map, use_r3, target_cache, plan_name, split_tag
        )
        cache_hits += int(is_hit)
        r3_stats["triggered"] += int(bool(r3_meta.get("triggered")))
        r3_stats["all_absent_refused"] += int(bool(r3_meta.get("all_absent")))
        dropped_total += len(r3_meta.get("dropped_distractors") or [])
        calc_hits += int(r3_meta.get("calc_result") is not None)
        rows.append(row)
        preds_out.append(row)
    summary, meta = _summarize_plan_run(
        items, rows, ranked_by_q, sel_ids_by_q, r3_stats, dropped_total, calc_hits, cache_hits, torch_mod
    )
    return rows, summary, meta


def build_retrieval_plans(
    items: list[dict[str, Any]],
    *,
    vis_ranked_by_q: dict[str, list[str]],
    bm25_idx: Any,
    emb_by_id: dict[str, np.ndarray],
    ocr_by_id: dict[str, str],
    subqs_by_q: dict[str, tuple[list[str], float, dict[str, Any]]],
    use_r1: bool,
    use_r2: bool,
    single_margin_ratio: float = 0.80,
    multi_margin_ratio: float = 0.72,
    fixed_k: int = 3,
) -> tuple[list[list[str]], list[list[str]], list[float]]:
    sel_all, ranked_all, extra_ms_all = [], [], []
    for it in items:
        q = it["question"]
        subqs, lat_ms = (subqs_by_q[q][0], subqs_by_q[q][1]) if use_r1 else ([q], 0.0)
        out = retrieve_evidence_aware(
            q,
            subqs,
            vis_ranked_by_q,
            bm25_idx,
            embeddings_by_id=emb_by_id if use_r2 else None,
            ocr_by_id=ocr_by_id,
            use_visual=use_r2,
            min_images=1 if use_r2 else fixed_k,
            max_images=4 if use_r2 else fixed_k,
            single_margin_ratio=single_margin_ratio,
            multi_margin_ratio=multi_margin_ratio,
            enable_distractor_suppression=use_r2,
        )
        sel_all.append(out["selected_ids"] if use_r2 else [d for d, _ in out["ranked"][:fixed_k]])
        ranked_all.append([d for d, _ in out["ranked"]])
        extra_ms_all.append(float(lat_ms))
    return sel_all, ranked_all, extra_ms_all
