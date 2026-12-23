"""Final Multimodal RAG optimization benchmark (B0 -> B3 + LOO + selective + frozen_50).

Strict scientific protocol on 1x Tesla T4:
- Uses `val_300` (0 overlap vs `eligible_full` 16,119 train & `dev_60` & `frozen_50`)
  partitioned via connected components into image-group-disjoint:
    selection (120) / calibration (60) / holdout (120).
- Evaluates B0 (E0+OCR-BM25 k=3), B1 (+R1 query decomp), B2 (+R2 evidence-aware retrieval),
  B3 (+R3 evidence-conditioned reasoning), and leave-one-out ablations on identical
  476-image gallery, EasyOCR cache, 1.2M 32px grid, and temperature=0.0 decoding.
- Locks winning configuration strictly on `selection`, calibrates A2 strictly on `calibration`,
  evaluates blindly on `holdout`, and runs zero-tuning regression on `frozen_50`.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFile

from offline.evaluation import (
    normalize_qa_items,
    score_qa_prediction,
    summarize_qa_predictions,
    write_json,
)
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context
from src.vietmedia.qa import (
    SelectiveAnswerPolicy,
    build_ocr_bm25_index,
    build_selective_signal,
    compute_risk_coverage,
    wrap_direct_answer_as_grounded_response,
)
from src.vietmedia.retrieval import validate_and_normalize_embeddings
from src.vietmedia.retrieval.hybrid import tokenize_vi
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
from .multihop_ops import (
    build_conditioned_qa_question,
    build_decomposition_prompt,
    build_evidence_extract_prompt,
    needs_decomposition,
    needs_evidence_conditioning,
    parse_evidence_extraction,
    parse_subqueries,
    retrieve_evidence_aware,
    safe_eval_arithmetic,
)
from .rag import _evaluate_candidate_rankings, classify_rag_error, make_candidates_from_scores

_MULTI_ANLS_MIN = 0.60


def _decompose_query(rt: AIRuntime, question_vi: str, *, max_new_tokens: int = 96) -> tuple[list[str], float, dict[str, Any]]:
    """Offline R1 wrapper calling AIRuntime's base model (text-only) + canonical parser."""
    if not needs_decomposition(question_vi):
        return [question_vi], 0.0, {"triggered": False, "parse_ok": True, "used_fallback": False, "dropped_drift": 0, "dropped_invented_number": 0}
    raw, lat_ms, _ = rt.generate_auxiliary_text(
        prompt=build_decomposition_prompt(question_vi),
        images=[],
        max_new_tokens=max_new_tokens,
        use_adapter=False,
    )
    subqs, meta = parse_subqueries(raw, question_vi)
    return subqs, float(lat_ms), {"triggered": True, **meta}


def _answer_evidence_conditioned(
    rt: AIRuntime,
    *,
    question_vi: str,
    images: list[Any],
    evidence: list[EvidenceItem],
    qa_mode: str = "QA-C0",
    return_logprobs: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Offline R3 wrapper: single joint base-model extraction + AST math + FullCorpus synthesis."""
    if not images or not evidence or not needs_evidence_conditioning(question_vi, len(images)):
        resp = rt.answer_qa(question_vi=question_vi, images=images, evidence=evidence, qa_mode=qa_mode, return_logprobs=return_logprobs)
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
        resp = wrap_direct_answer_as_grounded_response(
            "",
            [],
            qa_mode=qa_mode,
            latency_ms=round(float(ext_ms), 2),
        )
        return resp, {"triggered": True, "dropped_distractors": parsed["dropped_distractors"], "calc_result": None, "all_absent": True}

    kept_set = set(parsed["relevant_ids"])
    kept_imgs = [im for im, ev in zip(images, evidence) if ev.evidence_id in kept_set]
    kept_ev = [ev for ev in evidence if ev.evidence_id in kept_set]
    notes_blob = " ".join(parsed["notes"].get(eid, "") for eid in parsed["relevant_ids"])
    calc_res = safe_eval_arithmetic(parsed["expr"], notes_blob) if parsed["expr"] else None
    cond_q = build_conditioned_qa_question(question_vi, parsed["notes"], parsed["relevant_ids"], calc_res)
    resp = rt.answer_qa(question_vi=cond_q, images=kept_imgs, evidence=kept_ev, qa_mode=qa_mode, return_logprobs=return_logprobs)
    resp.latency_ms = round(float(resp.latency_ms or 0.0) + float(ext_ms), 2)
    return resp, {"triggered": True, "dropped_distractors": parsed["dropped_distractors"], "calc_result": calc_res, "all_absent": False}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _locate_image_map(root: Path) -> dict[str, Path]:
    img_dir = root / "images"
    out: dict[str, Path] = {}
    if img_dir.is_dir():
        for p in sorted(img_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                out[p.relative_to(root).as_posix()] = p
    return out


def _extract_or_load_ocr(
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
            return texts, {"source": "cache", "path": str(cache_path), "sha256": sha256_file(cache_path), "count": len(gallery_ids)}
    t0 = time.perf_counter()
    adapter = VietnameseOCRAdapter(lang="vi", backend="easyocr")
    adapter.load()
    texts = {}
    non_empty = 0
    for gid in gallery_ids:
        spans = adapter.extract_text(img_map[gid])
        txt = format_ocr_context(spans, source_image_id=None, min_confidence=0.25, max_chars=2400)
        texts[gid] = txt
        if txt.strip():
            non_empty += 1
    if hasattr(adapter, "unload"):
        adapter.unload()
    el_s = round(time.perf_counter() - t0, 2)
    payload = {"schema_version": 1, "tag": tag, "backend": "easyocr", "count": len(gallery_ids), "non_empty": non_empty, "elapsed_s": el_s, "texts": texts}
    write_json(cache_path, payload)
    return texts, {"source": "extracted", "path": str(cache_path), "sha256": sha256_file(cache_path), "count": len(gallery_ids), "non_empty": non_empty, "elapsed_s": el_s}


def _find_verified_negative(
    item: dict[str, Any],
    gallery_ids: list[str],
    vis_ranked: list[str],
    ocr_by_id: dict[str, str],
) -> str | None:
    """Select negative image with lowest visual similarity AND zero answer-token OCR leak."""
    gt_set = set(item["image_paths"])
    ans_toks = {t for t in tokenize_vi(item["answer"]) if len(t) >= 2}
    for cand in reversed(vis_ranked):
        if cand in gt_set:
            continue
        doc_toks = set(tokenize_vi(ocr_by_id.get(cand, "")))
        if ans_toks and (ans_toks & doc_toks):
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
    avg_k = round(sum(len(r.get("supplied_images") or []) for r in rows) / max(len(rows), 1), 2)
    return {
        **s,
        "single_anls": round(sum(sing) / len(sing), 4) if sing else 0.0,
        "multi_anls": round(sum(mult) / len(mult), 4) if mult else 0.0,
        "by_answer_source": by_src,
        "avg_feed_images": avg_k,
        "latency": lats,
        "throughput_qps": round(len(rows) / max(sum(float(r.get("latency_ms") or 0.0) for r in rows) / 1000.0, 1e-6), 4),
    }


def _eval_plan(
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
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    r3_stats: Counter[str] = Counter()
    dropped_total = 0
    calc_hits = 0
    for item, sel_ids, extra_ms in zip(items, sel_ids_by_q, extra_lat_ms_by_q):
        qid = item["question_id"]
        cache_key = (qid, tuple(sel_ids), "r3" if use_r3 else "v0")
        target_cache = r3_cache if use_r3 else qa_cache
        if cache_key in target_cache:
            cached_row, cached_meta = target_cache[cache_key]
            row = {**cached_row, "suite_group": f"{split_tag}:{plan_name}", "latency_ms": round(float(cached_row["latency_ms"]) + float(extra_ms), 2)}
            r3_meta = cached_meta
        else:
            imgs = [Image.open(img_map[p]).convert("RGB") for p in sel_ids]
            ev = [EvidenceItem(evidence_id=f"ev_{i}", source_image_id=p, media_type="image") for i, p in enumerate(sel_ids)]
            if use_r3:
                resp, r3_meta = _answer_evidence_conditioned(
                    rt,
                    question_vi=item["question"],
                    images=imgs,
                    evidence=ev,
                    qa_mode="QA-C0",
                    return_logprobs=True,
                )
            else:
                resp = rt.answer_qa(
                    question_vi=item["question"],
                    images=imgs,
                    evidence=ev,
                    qa_mode="QA-C0",
                    return_logprobs=True,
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

    summary = _summarize_with_breakdown(rows)
    ranked_cands = [make_candidates_from_scores(rk, [1.0 / (i + 1) for i in range(len(rk))], "multihop") for rk in ranked_by_q]
    feed_cands = [make_candidates_from_scores(sd, [1.0 / (i + 1) for i in range(len(sd))], "multihop") for sd in sel_ids_by_q]
    ret_metrics = _evaluate_candidate_rankings(items, ranked_cands, feed_cands)
    err_tax: Counter[str] = Counter()
    for it, r, sids in zip(items, rows, sel_ids_by_q):
        err_tax[classify_rag_error(kind=it["kind"], gt_set=set(it["image_paths"]), supplied_set=set(sids), status=r["status"], anls=float(r["anls"]))] += 1
    meta = {
        "r3_triggered": int(r3_stats["triggered"]),
        "r3_all_absent_refused": int(r3_stats["all_absent_refused"]),
        "r3_dropped_distractors": dropped_total,
        "r3_calc_hits": calc_hits,
        "error_taxonomy": dict(err_tax),
    }
    return rows, {**summary, "retrieval": ret_metrics}, meta


def _build_retrieval_plans(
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
    sel_all: list[list[str]] = []
    ranked_all: list[list[str]] = []
    extra_ms_all: list[float] = []
    for it in items:
        q = it["question"]
        if use_r1:
            subqs, lat_ms, _ = subqs_by_q[q]
        else:
            subqs, lat_ms = [q], 0.0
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
            ranked_all.append([d for d, _ in out["ranked"]])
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
            ranked_all.append([d for d, _ in out["ranked"]])
            sel_all.append([d for d, _ in out["ranked"][:fixed_k]])
        extra_ms_all.append(float(lat_ms))
    return sel_all, ranked_all, extra_ms_all


def _eval_selective_on_split(
    rt: AIRuntime,
    items: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    *,
    gallery_ids: list[str],
    vis_ranked_by_q: dict[str, list[str]],
    vis_scores_by_q: dict[str, list[float]],
    bm25_idx: Any,
    ocr_by_id: dict[str, str],
    img_map: dict[str, Path],
) -> tuple[list[dict[str, Any]], list[int], list[dict[str, Any]], list[int]]:
    pos_sigs: list[dict[str, Any]] = []
    pos_lbls: list[int] = []
    neg_sigs: list[dict[str, Any]] = []
    neg_lbls: list[int] = []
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
        s_lbl, v_lbl, _ls, _lv = rt.verify_evidence_labels(
            question_vi=q,
            candidate_answer=row["pred_answer"],
            images=imgs,
            ocr_snippets=ocrs,
        )
        sig = build_selective_signal(
            question_vi=q,
            ocr_snippets=ocrs,
            retrieval_signals=rsig,
            source_count=len(sel_ids),
            mean_logprob=row.get("mean_logprob"),
            sufficiency_label=s_lbl,
            verification_label=v_lbl,
        )
        pos_sigs.append(sig)
        pos_lbls.append(1 if row["anls"] >= 0.5 else 0)

        neg_id = _find_verified_negative(it, gallery_ids, vis_ranked_by_q.get(q, []), ocr_by_id)
        if neg_id is not None and len(neg_sigs) < 20:
            neg_img = [Image.open(img_map[neg_id]).convert("RGB")]
            ns, nv, _nls, _nlv = rt.verify_evidence_labels(
                question_vi=q,
                candidate_answer="không rõ",
                images=neg_img,
                ocr_snippets=[ocr_by_id.get(neg_id, "")],
            )
            neg_sigs.append(
                build_selective_signal(
                    question_vi=q,
                    ocr_snippets=[ocr_by_id.get(neg_id, "")],
                    retrieval_signals={"top1_visual": float(vs[-1]) if vs else 0.0, "visual_margin": 0.0, "bm25_top1": 0.0},
                    source_count=1,
                    mean_logprob=-1.2,
                    sufficiency_label=ns,
                    verification_label=nv,
                )
            )
            neg_lbls.append(0)
    return pos_sigs, pos_lbls, neg_sigs, neg_lbls


def _score_selective_policy(
    pol: SelectiveAnswerPolicy,
    pos_sigs: list[dict[str, Any]],
    pos_anls: list[float],
    neg_sigs: list[dict[str, Any]],
) -> dict[str, Any]:
    p_pos = [pol.score(s) for s in pos_sigs]
    p_neg = [pol.score(s) for s in neg_sigs]
    cov = sum(1 for p in p_pos if p >= pol.threshold) / max(len(p_pos), 1)
    ref = sum(1 for p in p_neg if p < pol.threshold) / max(len(p_neg), 1)
    # Risk-coverage computed from pre-abstention errors (NEVER zeroing rejected items).
    bin_losses = [1.0 if a < 0.5 else 0.0 for a in pos_anls]
    rc = compute_risk_coverage(p_pos, bin_losses)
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


def run_multihop_ablation_suite(
    rt: AIRuntime,
    torch_mod: Any,
    out_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    """Execute full B0->B3 + LOO + selective + frozen_50 regression on 1x Tesla T4."""
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    t_suite = time.perf_counter()

    # 1. Load datasets & enforce zero leakage.
    val_p = find_input_file("val_300.jsonl", "vms-info-splits-private")
    dev_p = find_input_file("dev_60.jsonl", "vms-info-splits-private")
    elig_p = find_input_file("eligible_full.jsonl", "vms-info-splits-private")
    f50_p = find_input_file("frozen_qa.json", "vms-viinfographic-test")
    f50_ocr_p = find_input_file("ocr_cache_v3_frozen_50_easyocr.json", "vms-info-splits-private")
    f50_root = f50_p.parent

    val_items = normalize_qa_items(_load_jsonl(val_p))
    dev_items = normalize_qa_items(_load_jsonl(dev_p))
    elig_items = _load_jsonl(elig_p)
    f50_items = normalize_qa_items(json.loads(f50_p.read_text(encoding="utf-8")))

    val_imgs = {p for it in val_items for p in it["image_paths"]}
    dev_imgs = {p for it in dev_items for p in it["image_paths"]}
    elig_imgs = {p for it in elig_items for p in it.get("image_paths", [])}
    f50_imgs = {p for it in f50_items for p in it["image_paths"]}
    leakage = {
        "val_vs_elig_img_overlap": len(val_imgs & elig_imgs),
        "val_vs_dev_img_overlap": len(val_imgs & dev_imgs),
        "val_vs_frozen50_img_overlap": len(val_imgs & f50_imgs),
    }
    if leakage["val_vs_elig_img_overlap"] > 0 or leakage["val_vs_dev_img_overlap"] > 0:
        raise RuntimeError(f"Leakage detected in val_300: {leakage}")

    # Image-group-disjoint val_300 splits (seed=42).
    sel_idx, cal_idx, hold_idx = build_connected_component_splits(val_items, fractions=(0.4, 0.2, 0.4), seed=42)
    sel_items = [val_items[i] for i in sel_idx]
    cal_items = [val_items[i] for i in cal_idx]
    hold_items = [val_items[i] for i in hold_idx]
    si, ci, hi = ({p for x in grp for p in x["image_paths"]} for grp in (sel_items, cal_items, hold_items))
    assert not (si & ci) and not (si & hi) and not (ci & hi), "Split image overlap!"

    ds_hashes = {
        "val_300_jsonl": sha256_file(val_p),
        "dev_60_jsonl": sha256_file(dev_p),
        "eligible_full_jsonl": sha256_file(elig_p),
        "frozen_qa_json": sha256_file(f50_p),
        "frozen_ocr_cache": sha256_file(f50_ocr_p),
    }

    # 2. Load locked E0 SigLIP-2 + Qwen3-VL once.
    ret_enc = rt.retrieval_encoder()
    rt.qa_adapter()
    assert ret_enc.adapter_active and rt._qa is not None and rt._qa.adapter_active, "Locked adapters must be active!"

    # 3. Fetch pinned approved ViInfographicVQA val_300 images (exact 476 files only).
    from huggingface_hub import snapshot_download

    val_gallery_ids = sorted(val_imgs)
    vi_root = Path(
        snapshot_download(
            repo_id="duytranus/ViInfographicVQA",
            repo_type="dataset",
            revision=rt.lock_spec.dataset_revisions["viinfographicvqa"],
            allow_patterns=val_gallery_ids,
        )
    )
    val_img_map = {gid: vi_root / gid for gid in val_gallery_ids}
    missing_val = [gid for gid in val_gallery_ids if not val_img_map[gid].is_file()]
    if missing_val:
        raise FileNotFoundError(f"Missing {len(missing_val)} val_300 images under {vi_root}: {missing_val[:5]}")
    print(f"[multihop] fetched val_300 images={len(val_gallery_ids)} elapsed_s={time.perf_counter()-t_suite:.1f}", flush=True)
    val_ocr_cache_path = out_dir / "ocr_cache_val300_easyocr.json"
    val_ocr, val_ocr_meta = _extract_or_load_ocr(val_gallery_ids, val_img_map, val_ocr_cache_path, tag="val_300")
    print(f"[multihop] ocr_done count={len(val_ocr)} elapsed_s={time.perf_counter()-t_suite:.1f}", flush=True)
    val_bm25 = build_ocr_bm25_index(val_ocr)
    val_gal_mat = validate_and_normalize_embeddings(ret_enc.encode_images([val_img_map[g] for g in val_gallery_ids]), expected_dim=rt.embedding_dim)
    val_emb_by_id = {g: val_gal_mat[i] for i, g in enumerate(val_gallery_ids)}

    # 4. Run R1 query decomposition across all val_300 queries (text-only zero-image call).
    subqs_val: dict[str, tuple[list[str], float, dict[str, Any]]] = {}
    decomp_stats: Counter[str] = Counter()
    for it in val_items:
        q = it["question"]
        if q in subqs_val:
            continue
        sqs, lms, dm = _decompose_query(rt, q)
        subqs_val[q] = (sqs, lms, dm)
        decomp_stats["total"] += 1
        if dm.get("triggered"):
            decomp_stats["triggered"] += 1
        if dm.get("parse_ok"):
            decomp_stats["parse_ok"] += 1
        if dm.get("used_fallback"):
            decomp_stats["used_fallback"] += 1
        decomp_stats["dropped_drift"] += int(dm.get("dropped_drift", 0))
        decomp_stats["dropped_invented_number"] += int(dm.get("dropped_invented_number", 0))

    print(f"[multihop] r1_done triggered={decomp_stats['triggered']}/{decomp_stats['total']} elapsed_s={time.perf_counter()-t_suite:.1f}", flush=True)
    all_val_qs = sorted({sq for sqs, _, _ in subqs_val.values() for sq in sqs})
    val_qmat = validate_and_normalize_embeddings(ret_enc.encode_texts(all_val_qs), expected_dim=rt.embedding_dim)
    val_sim = val_qmat @ val_gal_mat.T
    val_vis_ranked: dict[str, list[str]] = {}
    val_vis_scores: dict[str, list[float]] = {}
    for qi, qtxt in enumerate(all_val_qs):
        order = np.argsort(-val_sim[qi])[:25]
        val_vis_ranked[qtxt] = [val_gallery_ids[int(j)] for j in order]
        val_vis_scores[qtxt] = [round(float(val_sim[qi, int(j)]), 6) for j in order]

    # 5. Benchmark B0, B1, B2, B3 (+ B2_no_R1) on selection (120).
    qa_cache: dict[tuple[Any, ...], tuple[dict[str, Any], dict[str, Any]]] = {}
    r3_cache: dict[tuple[Any, ...], tuple[dict[str, Any], dict[str, Any]]] = {}
    preds_out: list[dict[str, Any]] = []

    configs: dict[str, dict[str, Any]] = {
        "B0_bm25_k3": {"r1": False, "r2": False, "r3": False},
        "B1_bm25_r1_k3": {"r1": True, "r2": False, "r3": False},
        "B2_no_r1_r2": {"r1": False, "r2": True, "r3": False},
        "B2_r1_r2": {"r1": True, "r2": True, "r3": False},
        "B3_r1_r2_r3": {"r1": True, "r2": True, "r3": True},
    }

    sel_results: dict[str, Any] = {}
    sel_rows_map: dict[str, list[dict[str, Any]]] = {}
    for name, cfg in configs.items():
        sids, rks, lats = _build_retrieval_plans(
            sel_items, vis_ranked_by_q=val_vis_ranked, bm25_idx=val_bm25, emb_by_id=val_emb_by_id,
            ocr_by_id=val_ocr, subqs_by_q=subqs_val, use_r1=cfg["r1"], use_r2=cfg["r2"],
        )
        rows, summ, meta = _eval_plan(
            rt, sel_items, name, sel_ids_by_q=sids, ranked_by_q=rks, extra_lat_ms_by_q=lats,
            img_map=val_img_map, use_r3=cfg["r3"], qa_cache=qa_cache, r3_cache=r3_cache,
            preds_out=preds_out, split_tag="val300_sel",
        )
        sel_results[name] = {**summ, "meta": meta}
        sel_rows_map[name] = rows

    # Pick winning config strictly on selection (subject to P95 <= 15s).
    eligible_winners = [k for k in configs if sel_results[k]["latency"]["p95_ms"] <= THRESHOLDS["qa_c1_p95_ms_max"]]
    pool = eligible_winners or list(configs.keys())
    winner_name = max(
        pool,
        key=lambda k: (sel_results[k]["ANLS"], sel_results[k]["multi_anls"], -sel_results[k]["latency"]["p95_ms"]),
    )
    winner_cfg = configs[winner_name]
    print(f"[multihop] sel_done winner={winner_name} ANLS={sel_results[winner_name]['ANLS']} elapsed_s={time.perf_counter()-t_suite:.1f}", flush=True)

    # 6. Blind Holdout evaluation (120 items, ZERO tuning).
    hold_results: dict[str, Any] = {}
    hold_rows_map: dict[str, list[dict[str, Any]]] = {}
    hold_orc_sids = [list(it["image_paths"]) for it in hold_items]
    hold_orc_rows, hold_orc_summ, _ = _eval_plan(
        rt, hold_items, "oracle", sel_ids_by_q=hold_orc_sids, ranked_by_q=hold_orc_sids,
        extra_lat_ms_by_q=[0.0] * len(hold_items), img_map=val_img_map, use_r3=False,
        qa_cache=qa_cache, r3_cache=r3_cache, preds_out=preds_out, split_tag="val300_hold",
    )
    hold_results["oracle"] = hold_orc_summ
    for name, cfg in configs.items():
        sids, rks, lats = _build_retrieval_plans(
            hold_items, vis_ranked_by_q=val_vis_ranked, bm25_idx=val_bm25, emb_by_id=val_emb_by_id,
            ocr_by_id=val_ocr, subqs_by_q=subqs_val, use_r1=cfg["r1"], use_r2=cfg["r2"],
        )
        rows, summ, meta = _eval_plan(
            rt, hold_items, name, sel_ids_by_q=sids, ranked_by_q=rks, extra_lat_ms_by_q=lats,
            img_map=val_img_map, use_r3=cfg["r3"], qa_cache=qa_cache, r3_cache=r3_cache,
            preds_out=preds_out, split_tag="val300_hold",
        )
        hold_results[name] = {**summ, "meta": meta}
        hold_rows_map[name] = rows

    # Leave-one-out ablation on winner if winner != B0.
    loo_hold: dict[str, Any] = {}
    if winner_cfg["r3"]:
        for drop_key in ("r1", "r2", "r3"):
            loo_cfg = {**winner_cfg, drop_key: False}
            sids, rks, lats = _build_retrieval_plans(
                hold_items, vis_ranked_by_q=val_vis_ranked, bm25_idx=val_bm25, emb_by_id=val_emb_by_id,
                ocr_by_id=val_ocr, subqs_by_q=subqs_val, use_r1=loo_cfg["r1"], use_r2=loo_cfg["r2"],
            )
            _lr, lsumm, _lm = _eval_plan(
                rt, hold_items, f"winner_no_{drop_key}", sel_ids_by_q=sids, ranked_by_q=rks,
                extra_lat_ms_by_q=lats, img_map=val_img_map, use_r3=loo_cfg["r3"],
                qa_cache=qa_cache, r3_cache=r3_cache, preds_out=preds_out, split_tag="val300_hold",
            )
            loo_hold[f"without_{drop_key}"] = {
                "ANLS": lsumm["ANLS"], "multi_anls": lsumm["multi_anls"],
                "R@5": lsumm["retrieval"]["recall_at_5"], "p95_ms": lsumm["latency"]["p95_ms"],
            }

    paired_hold = {
        f"{k}_minus_B0": compute_paired_bootstrap_ci([r["anls"] for r in hold_rows_map[k]], [r["anls"] for r in hold_rows_map["B0_bm25_k3"]])
        for k in configs if k != "B0_bm25_k3"
    }
    print(f"[multihop] hold_done winner_ANLS={hold_results[winner_name]['ANLS']} elapsed_s={time.perf_counter()-t_suite:.1f}", flush=True)

    # 7. Selective answering calibration (cal=60 -> hold=120).
    cal_sids, cal_rks, cal_lats = _build_retrieval_plans(
        cal_items, vis_ranked_by_q=val_vis_ranked, bm25_idx=val_bm25, emb_by_id=val_emb_by_id,
        ocr_by_id=val_ocr, subqs_by_q=subqs_val, use_r1=winner_cfg["r1"], use_r2=winner_cfg["r2"],
    )
    cal_rows, _cs, _cm = _eval_plan(
        rt, cal_items, f"{winner_name}_cal", sel_ids_by_q=cal_sids, ranked_by_q=cal_rks,
        extra_lat_ms_by_q=cal_lats, img_map=val_img_map, use_r3=winner_cfg["r3"],
        qa_cache=qa_cache, r3_cache=r3_cache, preds_out=preds_out, split_tag="val300_cal",
    )
    cal_ps, cal_pl, cal_ns, cal_nl = _eval_selective_on_split(
        rt, cal_items, cal_rows, gallery_ids=val_gallery_ids, vis_ranked_by_q=val_vis_ranked,
        vis_scores_by_q=val_vis_scores, bm25_idx=val_bm25, ocr_by_id=val_ocr, img_map=val_img_map,
    )
    h_ps, _h_pl, h_ns, _h_nl = _eval_selective_on_split(
        rt, hold_items, hold_rows_map[winner_name], gallery_ids=val_gallery_ids, vis_ranked_by_q=val_vis_ranked,
        vis_scores_by_q=val_vis_scores, bm25_idx=val_bm25, ocr_by_id=val_ocr, img_map=val_img_map,
    )
    refit_pol = SelectiveAnswerPolicy.fit_logistic_calibrated(cal_ps + cal_ns, cal_pl + cal_nl, min_coverage=0.85, target_refusal_rate=0.90)
    hold_anls_vec = [r["anls"] for r in hold_rows_map[winner_name]]
    sel_eval = {
        "refit_a2_cal_to_holdout": _score_selective_policy(refit_pol, h_ps, hold_anls_vec, h_ns),
        "refit_policy_params": {"weights": {k: round(v, 6) for k, v in refit_pol.weights.items()}, "bias": round(refit_pol.bias, 6), "threshold": refit_pol.threshold},
    }
    if rt.selective_policy is not None:
        sel_eval["frozen_a2_to_holdout"] = _score_selective_policy(rt.selective_policy, h_ps, hold_anls_vec, h_ns)

    # 8. Frozen_50 zero-tuning regression (Oracle, B0, locked winner).
    f50_img_map = _locate_image_map(f50_root)
    f50_gallery_ids = sorted(f50_img_map.keys())
    f50_ocr, f50_ocr_meta = _extract_or_load_ocr(f50_gallery_ids, f50_img_map, f50_ocr_p, tag="frozen_50")
    f50_bm25 = build_ocr_bm25_index(f50_ocr)
    f50_gal_mat = validate_and_normalize_embeddings(ret_enc.encode_images([f50_img_map[g] for g in f50_gallery_ids]), expected_dim=rt.embedding_dim)
    f50_emb_by_id = {g: f50_gal_mat[i] for i, g in enumerate(f50_gallery_ids)}
    subqs_f50 = {it["question"]: _decompose_query(rt, it["question"]) for it in f50_items}
    all_f50_qs = sorted({sq for sqs, _, _ in subqs_f50.values() for sq in sqs})
    f50_qmat = validate_and_normalize_embeddings(ret_enc.encode_texts(all_f50_qs), expected_dim=rt.embedding_dim)
    f50_sim = f50_qmat @ f50_gal_mat.T
    f50_vis_ranked = {q: [f50_gallery_ids[int(j)] for j in np.argsort(-f50_sim[i])[:25]] for i, q in enumerate(all_f50_qs)}

    f50_orc_sids = [list(it["image_paths"]) for it in f50_items]
    _, f50_orc_summ, _ = _eval_plan(
        rt, f50_items, "oracle", sel_ids_by_q=f50_orc_sids, ranked_by_q=f50_orc_sids,
        extra_lat_ms_by_q=[0.0] * len(f50_items), img_map=f50_img_map, use_r3=False,
        qa_cache={}, r3_cache={}, preds_out=preds_out, split_tag="frozen50_reg",
    )
    f50_res: dict[str, Any] = {"oracle": f50_orc_summ}
    f50_rows_map: dict[str, list[dict[str, Any]]] = {}
    for name in dict.fromkeys(["B0_bm25_k3", winner_name]):
        cfg = configs[name]
        sids, rks, lats = _build_retrieval_plans(
            f50_items, vis_ranked_by_q=f50_vis_ranked, bm25_idx=f50_bm25, emb_by_id=f50_emb_by_id,
            ocr_by_id=f50_ocr, subqs_by_q=subqs_f50, use_r1=cfg["r1"], use_r2=cfg["r2"],
        )
        rows, summ, meta = _eval_plan(
            rt, f50_items, name, sel_ids_by_q=sids, ranked_by_q=rks, extra_lat_ms_by_q=lats,
            img_map=f50_img_map, use_r3=cfg["r3"], qa_cache={}, r3_cache={},
            preds_out=preds_out, split_tag="frozen50_reg",
        )
        f50_res[name] = {**summ, "meta": meta}
        f50_rows_map[name] = rows

    # 9. Peak VRAM & immutable strict acceptance gates.
    peak_res_bytes = torch_mod.cuda.max_memory_reserved(0) if torch_mod.cuda.is_available() else 0
    total_vram_bytes = torch_mod.cuda.get_device_properties(0).total_memory if torch_mod.cuda.is_available() else 1
    peak_vram_ratio = round(peak_res_bytes / max(total_vram_bytes, 1), 4)

    w_hold = hold_results[winner_name]
    w_sel = sel_eval["refit_a2_cal_to_holdout"]
    gates = [
        gate("val300_leakage_zero", all(v == 0 for v in leakage.values()), leakage, 0),
        gate("holdout_evidence_recall5", w_hold["retrieval"]["recall_at_5"] >= THRESHOLDS["evidence_recall5_min"], w_hold["retrieval"]["recall_at_5"], THRESHOLDS["evidence_recall5_min"]),
        gate("holdout_overall_rag_anls", w_hold["ANLS"] >= THRESHOLDS["rag_anls_min"], w_hold["ANLS"], THRESHOLDS["rag_anls_min"]),
        gate("holdout_multi_rag_anls", w_hold["multi_anls"] >= _MULTI_ANLS_MIN, w_hold["multi_anls"], _MULTI_ANLS_MIN),
        gate("holdout_answerable_coverage", w_sel["answerable_coverage"] >= THRESHOLDS["answerable_coverage_min"], w_sel["answerable_coverage"], THRESHOLDS["answerable_coverage_min"]),
        gate("holdout_verified_neg_refusal", w_sel["verified_neg_refusal"] >= THRESHOLDS["refusal_acc_min"], w_sel["verified_neg_refusal"], THRESHOLDS["refusal_acc_min"]),
        gate("holdout_citation_ref_validity", w_hold["citation_reference_validity"] >= THRESHOLDS["ref_valid_min"], w_hold["citation_reference_validity"], THRESHOLDS["ref_valid_min"]),
        gate("holdout_qa_e2e_p95_ms", w_hold["latency"]["p95_ms"] <= THRESHOLDS["qa_c1_p95_ms_max"], w_hold["latency"]["p95_ms"], THRESHOLDS["qa_c1_p95_ms_max"]),
        gate("peak_vram_ratio", peak_vram_ratio <= THRESHOLDS["peak_vram_reserved_ratio_max"], peak_vram_ratio, THRESHOLDS["peak_vram_reserved_ratio_max"]),
        gate("frozen50_oracle_no_regression", f50_orc_summ["ANLS"] >= G4_REF["oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"], f50_orc_summ["ANLS"], round(G4_REF["oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"], 4)),
    ]

    results = {
        "winner_selected_on_val300_sel": winner_name,
        "winner_config": winner_cfg,
        "leakage_audit": leakage,
        "splits": {"selection": len(sel_items), "calibration": len(cal_items), "holdout": len(hold_items), "val_gallery": len(val_gallery_ids), "frozen50_gallery": len(f50_gallery_ids)},
        "ocr_meta": {"val_300": val_ocr_meta, "frozen_50": f50_ocr_meta},
        "r1_decomp_stats": dict(decomp_stats),
        "val300_selection": sel_results,
        "val300_holdout": hold_results,
        "val300_holdout_loo": loo_hold,
        "paired_bootstrap_holdout": paired_hold,
        "selective_answering": sel_eval,
        "frozen50_regression": f50_res,
        "frozen50_oracle_holdout_gap": round(w_hold["ANLS"] - hold_orc_summ["ANLS"], 4),
    }
    perf = {
        "elapsed_s": round(time.perf_counter() - t_suite, 2),
        "peak_vram_reserved_ratio": peak_vram_ratio,
        "peak_vram_reserved_mb": round(peak_res_bytes / (1024 ** 2), 1),
        "total_vram_mb": round(total_vram_bytes / (1024 ** 2), 1),
        "winner_holdout_latency": w_hold["latency"],
        "winner_holdout_throughput_qps": w_hold["throughput_qps"],
        "qa_cache_entries": len(qa_cache),
        "r3_cache_entries": len(r3_cache),
    }
    return results, perf, gates, preds_out, ds_hashes
