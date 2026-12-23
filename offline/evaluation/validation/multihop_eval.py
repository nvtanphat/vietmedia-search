"""Helper routines for the offline multi-hop Multimodal RAG ablation suite."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from offline.evaluation import score_qa_prediction, summarize_qa_predictions, write_json
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context
from src.vietmedia.qa import (
    SelectiveAnswerPolicy,
    build_selective_signal,
    compute_risk_coverage,
    wrap_direct_answer_as_grounded_response,
)
from src.vietmedia.retrieval.hybrid import tokenize_vi
from src.vietmedia.serving.runtime import AIRuntime

from .common import latency_stats, sha256_file
from .multihop_reasoning import (
    build_conditioned_qa_question,
    build_evidence_extract_prompt,
    needs_evidence_conditioning,
    parse_evidence_extraction,
    safe_eval_arithmetic,
)
from .multihop_retrieval import (
    build_decomposition_prompt,
    needs_decomposition,
    parse_subqueries,
    retrieve_evidence_aware,
)
from .rag import _evaluate_candidate_rankings, classify_rag_error, make_candidates_from_scores


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def locate_image_map(root: Path) -> dict[str, Path]:
    img_dir = root / "images"
    out: dict[str, Path] = {}
    if img_dir.is_dir():
        for p in sorted(img_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                out[p.relative_to(root).as_posix()] = p
    return out


def extract_or_load_ocr(
    gallery_ids: list[str],
    img_map: dict[str, Path],
    cache_path: Path,
    *,
    tag: str,
) -> tuple[dict[str, str], dict[str, Any]]:
    if cache_path.is_file():
        blob = json.loads(cache_path.read_text(encoding="utf-8"))
        texts = {k: str(v) for k, v in blob.get("texts", {}).items()}
        if all(gid in texts for gid in gallery_ids):
            return texts, {
                "source": "cache",
                "path": str(cache_path),
                "sha256": sha256_file(cache_path),
                "count": len(gallery_ids),
            }
    t0 = time.perf_counter()
    adapter = VietnameseOCRAdapter(lang="vi", backend="easyocr")
    adapter.load()
    texts: dict[str, str] = {}
    non_empty = 0
    for gid in gallery_ids:
        txt = format_ocr_context(
            adapter.extract_text(img_map[gid]), source_image_id=None, min_confidence=0.25, max_chars=2400
        )
        texts[gid] = txt
        if txt.strip():
            non_empty += 1
    if hasattr(adapter, "unload"):
        adapter.unload()
    el_s = round(time.perf_counter() - t0, 2)
    write_json(
        cache_path,
        {
            "schema_version": 1,
            "tag": tag,
            "backend": "easyocr",
            "count": len(gallery_ids),
            "non_empty": non_empty,
            "elapsed_s": el_s,
            "texts": texts,
        },
    )
    return texts, {
        "source": "extracted",
        "path": str(cache_path),
        "sha256": sha256_file(cache_path),
        "count": len(gallery_ids),
        "non_empty": non_empty,
        "elapsed_s": el_s,
    }


def decompose_query(
    rt: AIRuntime, question_vi: str, *, max_new_tokens: int = 96
) -> tuple[list[str], float, dict[str, Any]]:
    """Offline R1 wrapper calling AIRuntime's base model (text-only) + anti-drift parser."""
    if not needs_decomposition(question_vi):
        return (
            [question_vi],
            0.0,
            {
                "triggered": False,
                "parse_ok": True,
                "used_fallback": False,
                "dropped_drift": 0,
                "dropped_invented_number": 0,
            },
        )
    raw, lat_ms, _ = rt.generate_auxiliary_text(
        prompt=build_decomposition_prompt(question_vi),
        images=[],
        max_new_tokens=max_new_tokens,
        use_adapter=False,
    )
    subqs, meta = parse_subqueries(raw, question_vi)
    return subqs, float(lat_ms), {"triggered": True, **meta}


def answer_evidence_conditioned(
    rt: AIRuntime,
    *,
    question_vi: str,
    images: list[Any],
    evidence: list[EvidenceItem],
    qa_mode: str = "QA-C0",
    return_logprobs: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Offline R3 wrapper: single joint extraction + AST math + FullCorpus synthesis."""
    if not images or not evidence or not needs_evidence_conditioning(question_vi, len(images)):
        resp = rt.answer_qa(
            question_vi=question_vi, images=images, evidence=evidence, qa_mode=qa_mode, return_logprobs=return_logprobs
        )
        return resp, {"triggered": False, "dropped_distractors": [], "calc_result": None, "all_absent": False}

    ev_ids = [e.evidence_id for e in evidence]
    raw, ext_ms, _ = rt.generate_auxiliary_text(
        prompt=build_evidence_extract_prompt(question_vi, ev_ids),
        images=images,
        max_new_tokens=160,
        use_adapter=False,
    )
    parsed = parse_evidence_extraction(raw, ev_ids)
    if parsed["all_absent"]:
        return (
            wrap_direct_answer_as_grounded_response("", [], qa_mode=qa_mode, latency_ms=round(float(ext_ms), 2)),
            {
                "triggered": True,
                "dropped_distractors": parsed["dropped_distractors"],
                "calc_result": None,
                "all_absent": True,
            },
        )
    kept_set = set(parsed["relevant_ids"])
    kept_imgs = [im for im, ev in zip(images, evidence) if ev.evidence_id in kept_set]
    kept_ev = [ev for ev in evidence if ev.evidence_id in kept_set]
    notes_blob = " ".join(parsed["notes"].get(eid, "") for eid in parsed["relevant_ids"])
    calc_res = safe_eval_arithmetic(parsed["expr"], notes_blob) if parsed["expr"] else None
    cond_q = build_conditioned_qa_question(question_vi, parsed["notes"], parsed["relevant_ids"], calc_res)
    resp = rt.answer_qa(
        question_vi=cond_q, images=kept_imgs, evidence=kept_ev, qa_mode=qa_mode, return_logprobs=return_logprobs
    )
    resp.latency_ms = round(float(resp.latency_ms or 0.0) + float(ext_ms), 2)
    return resp, {
        "triggered": True,
        "dropped_distractors": parsed["dropped_distractors"],
        "calc_result": calc_res,
        "all_absent": False,
    }


def _find_verified_negative(item: dict[str, Any], vis_ranked: list[str], ocr_by_id: dict[str, str]) -> str | None:
    gt_set = set(item["image_paths"])
    ans_toks = {t for t in tokenize_vi(item["answer"]) if len(t) >= 2}
    for cand in reversed(vis_ranked):
        if cand in gt_set:
            continue
        if ans_toks and (ans_toks & set(tokenize_vi(ocr_by_id.get(cand, "")))):
            continue
        return cand
    return None


def _summarize_with_breakdown(rows: list[dict[str, Any]]) -> dict[str, Any]:
    s = summarize_qa_predictions(rows)["overall"]
    sing = [r["anls"] for r in rows if r["kind"] == "single"]
    mult = [r["anls"] for r in rows if r["kind"] == "multi"]
    by_src: dict[str, dict[str, Any]] = {}
    for src in sorted({str(r.get("answer_source") or "unknown") for r in rows}):
        sub = [r["anls"] for r in rows if str(r.get("answer_source") or "unknown") == src]
        by_src[src] = {"n": len(sub), "ANLS": round(sum(sub) / len(sub), 4)}
    lats = latency_stats([float(r.get("latency_ms") or 0.0) for r in rows])
    return {
        **s,
        "single_anls": round(sum(sing) / len(sing), 4) if sing else 0.0,
        "multi_anls": round(sum(mult) / len(mult), 4) if mult else 0.0,
        "by_answer_source": by_src,
        "avg_feed_images": round(sum(len(r.get("supplied_images") or []) for r in rows) / max(len(rows), 1), 2),
        "latency": lats,
        "throughput_qps": round(
            len(rows) / max(sum(float(r.get("latency_ms") or 0.0) for r in rows) / 1000.0, 1e-6), 4
        ),
    }


def _peak_reserved_bytes(torch_mod: Any) -> int:
    return int(torch_mod.cuda.max_memory_reserved(0)) if torch_mod is not None and torch_mod.cuda.is_available() else 0


def _reset_peak_vram(torch_mod: Any) -> None:
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.reset_peak_memory_stats(0)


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
    dropped_total = 0
    calc_hits = 0
    cache_hits = 0
    for item, sel_ids, extra_ms in zip(items, sel_ids_by_q, extra_lat_ms_by_q):
        qid = item["question_id"]
        cache_key = (qid, tuple(sel_ids), "r3" if use_r3 else "v0")
        target_cache = r3_cache if use_r3 else qa_cache
        if cache_key in target_cache:
            cached_row, r3_meta = target_cache[cache_key]
            row = {
                **cached_row,
                "suite_group": f"{split_tag}:{plan_name}",
                "latency_ms": round(float(cached_row["latency_ms"]) + float(extra_ms), 2),
            }
            cache_hits += 1
        else:
            imgs = [Image.open(img_map[p]).convert("RGB") for p in sel_ids]
            ev = [
                EvidenceItem(evidence_id=f"ev_{i}", source_image_id=p, media_type="image")
                for i, p in enumerate(sel_ids)
            ]
            if use_r3:
                resp, r3_meta = answer_evidence_conditioned(
                    rt, question_vi=item["question"], images=imgs, evidence=ev, qa_mode="QA-C0", return_logprobs=True
                )
            else:
                resp = rt.answer_qa(
                    question_vi=item["question"], images=imgs, evidence=ev, qa_mode="QA-C0", return_logprobs=True
                )
                r3_meta = {"triggered": False, "dropped_distractors": [], "calc_result": None, "all_absent": False}
            valid_cites = bool(resp.cited_evidence_ids) and all(
                cid in {e.evidence_id for e in ev} for cid in resp.cited_evidence_ids
            )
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
                "suite_group": f"{split_tag}:{plan_name}",
            }
            target_cache[cache_key] = (dict(row), dict(r3_meta))
            row["latency_ms"] = round(float(row["latency_ms"]) + float(extra_ms), 2)

        if r3_meta.get("triggered"):
            r3_stats["triggered"] += 1
        if r3_meta.get("all_absent"):
            r3_stats["all_absent_refused"] += 1
        dropped_total += len(r3_meta.get("dropped_distractors") or [])
        if r3_meta.get("calc_result") is not None:
            calc_hits += 1
        rows.append(row)
        preds_out.append(row)

    peak_bytes = _peak_reserved_bytes(torch_mod)
    summary = _summarize_with_breakdown(rows)
    ranked_cands = [
        make_candidates_from_scores(rk, [1.0 / (i + 1) for i in range(len(rk))], "multihop") for rk in ranked_by_q
    ]
    feed_cands = [
        make_candidates_from_scores(sd, [1.0 / (i + 1) for i in range(len(sd))], "multihop") for sd in sel_ids_by_q
    ]
    ret_metrics = _evaluate_candidate_rankings(items, ranked_cands, feed_cands)
    err_tax: Counter[str] = Counter(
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
        "peak_vram_reserved_bytes": peak_bytes,
        "error_taxonomy": dict(err_tax),
    }
    return rows, {**summary, "retrieval": ret_metrics}, meta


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
        if use_r2:
            out = retrieve_evidence_aware(
                q,
                subqs,
                vis_ranked_by_q,
                bm25_idx,
                embeddings_by_id=emb_by_id,
                ocr_by_id=ocr_by_id,
                use_visual=True,
                max_images=4,
                single_margin_ratio=single_margin_ratio,
                multi_margin_ratio=multi_margin_ratio,
                enable_distractor_suppression=True,
            )
            sel_all.append(out["selected_ids"])
        else:
            out = retrieve_evidence_aware(
                q,
                subqs,
                vis_ranked_by_q,
                bm25_idx,
                embeddings_by_id=None,
                ocr_by_id=ocr_by_id,
                use_visual=False,
                min_images=fixed_k,
                max_images=fixed_k,
                enable_distractor_suppression=False,
            )
            sel_all.append([d for d, _ in out["ranked"][:fixed_k]])
        ranked_all.append([d for d, _ in out["ranked"]])
        extra_ms_all.append(float(lat_ms))
    return sel_all, ranked_all, extra_ms_all


def eval_selective_on_split(
    rt: AIRuntime,
    items: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    *,
    vis_ranked_by_q: dict[str, list[str]],
    vis_scores_by_q: dict[str, list[float]],
    bm25_idx: Any,
    ocr_by_id: dict[str, str],
    img_map: dict[str, Path],
    max_negatives: int = 20,
) -> tuple[list[dict[str, Any]], list[int], list[dict[str, Any]], list[int]]:
    pos_sigs, pos_lbls, neg_sigs, neg_lbls = [], [], [], []
    for it, row in zip(items, rows):
        q = it["question"]
        vs = vis_scores_by_q.get(q, [])
        bm = bm25_idx.search(q, top_k=1)
        rsig = {
            "top1_visual": float(vs[0]) if vs else 0.0,
            "visual_margin": float(vs[0] - vs[1]) if len(vs) > 1 else 0.0,
            "bm25_top1": float(bm[0][1]) if bm else 0.0,
        }
        sel_ids = row["supplied_images"]
        imgs = [Image.open(img_map[p]).convert("RGB") for p in sel_ids]
        ocrs = [ocr_by_id.get(p, "") for p in sel_ids]
        s_lbl, v_lbl, _, _ = rt.verify_evidence_labels(
            question_vi=q, candidate_answer=row["pred_answer"], images=imgs, ocr_snippets=ocrs
        )
        pos_sigs.append(
            build_selective_signal(
                question_vi=q,
                ocr_snippets=ocrs,
                retrieval_signals=rsig,
                source_count=len(sel_ids),
                mean_logprob=row.get("mean_logprob"),
                sufficiency_label=s_lbl,
                verification_label=v_lbl,
            )
        )
        pos_lbls.append(1 if row["anls"] >= 0.5 else 0)

        neg_id = _find_verified_negative(it, vis_ranked_by_q.get(q, []), ocr_by_id)
        if neg_id is not None and len(neg_sigs) < max_negatives:
            neg_img = [Image.open(img_map[neg_id]).convert("RGB")]
            ns, nv, _, _ = rt.verify_evidence_labels(
                question_vi=q, candidate_answer="không rõ", images=neg_img, ocr_snippets=[ocr_by_id.get(neg_id, "")]
            )
            neg_sigs.append(
                build_selective_signal(
                    question_vi=q,
                    ocr_snippets=[ocr_by_id.get(neg_id, "")],
                    retrieval_signals={
                        "top1_visual": float(vs[-1]) if vs else 0.0,
                        "visual_margin": 0.0,
                        "bm25_top1": 0.0,
                    },
                    source_count=1,
                    # Do NOT fabricate generation log-prob on ungenerated negative probes.
                    mean_logprob=None,
                    sufficiency_label=ns,
                    verification_label=nv,
                )
            )
            neg_lbls.append(0)
    return pos_sigs, pos_lbls, neg_sigs, neg_lbls


def score_selective_policy(
    pol: SelectiveAnswerPolicy, pos_sigs: list[dict[str, Any]], pos_anls: list[float], neg_sigs: list[dict[str, Any]]
) -> dict[str, Any]:
    p_pos = [pol.score(s) for s in pos_sigs]
    p_neg = [pol.score(s) for s in neg_sigs]
    cov = sum(1 for p in p_pos if p >= pol.threshold) / max(len(p_pos), 1)
    ref = sum(1 for p in p_neg if p < pol.threshold) / max(len(p_neg), 1)
    rc = compute_risk_coverage(p_pos, [1.0 if a < 0.5 else 0.0 for a in pos_anls])
    brier = sum((p - (1.0 if a >= 0.5 else 0.0)) ** 2 for p, a in zip(p_pos, pos_anls)) / max(len(p_pos), 1)
    return {
        "threshold": pol.threshold,
        "answerable_coverage": round(cov, 4),
        "verified_neg_refusal": round(ref, 4),
        "n_pos": len(pos_sigs),
        "n_neg": len(neg_sigs),
        "aurc": rc["aurc"],
        "brier": round(brier, 4),
    }
