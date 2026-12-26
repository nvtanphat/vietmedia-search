"""V3.1 Q0/Q1/Q2 Grounded Multimodal QA & End-to-End Image RAG benchmark."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from offline.evaluation.multimodal.common import peak_vram_mb, write_v3_report
from offline.evaluation.multimodal.qa_scoring import (
    compute_ci_block,
    load_eval_rows,
    load_media_list,
    load_ocr_texts,
    score_prediction,
    summarize_qa_rows,
    write_preds_jsonl,
)
from src.vietmedia.config import ReleaseLock
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.qa import Qwen3VLAdapter, build_ocr_bm25_index, compute_question_aware_allocation_weights

_VARIANTS = ("Q0", "Q1", "Q2")


def _infer_row(
    adapter: Qwen3VLAdapter, q: str, imgs: list[Any], evs: list[EvidenceItem], variant: str, qa_mode: str
) -> Any:
    weights = compute_question_aware_allocation_weights(q, evs, use_rank_decay=False) if variant != "Q0" else None
    return adapter.answer(
        q,
        imgs,
        evs,
        qa_mode=qa_mode,
        allocation_weights=weights,
        include_evidence_context=(variant != "Q0"),
        use_selective_citations=(variant == "Q2"),
        allow_visual_fallback=False,
    )


def _run_oracle_variant(
    adapter: Qwen3VLAdapter, rows: list[dict[str, Any]], image_root: Path, ocr_map: dict[str, str], variant: str
) -> list[dict[str, Any]]:
    return [
        score_prediction(
            row,
            _infer_row(adapter, str(row.get("question") or ""), *media, variant, "QA-S"),
            str(row.get("answer") or ""),
            media[1],
        )
        for row in rows
        if (media := load_media_list(list(row.get("image_paths") or []), image_root, ocr_map))
    ]


def _run_rag_variant(
    adapter: Qwen3VLAdapter,
    rows: list[dict[str, Any]],
    image_root: Path,
    ocr_map: dict[str, str],
    bm25_idx: Any,
    variant: str,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    preds: list[dict[str, Any]] = []
    qa_mode = "QA-C0" if variant == "Q0" else "QA-C1"
    for row in rows:
        q, gt = str(row.get("question") or ""), str(row.get("answer") or "")
        gt_srcs = {Path(str(p)).name for p in (row.get("image_paths") or [])}
        ranked = [d for d, _s in bm25_idx.search(q, top_k=max(5, top_k))]
        imgs, evs = load_media_list(ranked[:top_k], image_root, ocr_map)
        resp = _infer_row(adapter, q, imgs, evs, variant, qa_mode)
        preds.append(
            score_prediction(row, resp, gt, evs, gt_sources=gt_srcs, retrieved_ids=[Path(d).name for d in ranked])
        )
    return preds


def _execute_qa_variants(
    lock: ReleaseLock,
    base_dir: Path,
    rows: list[dict[str, Any]],
    img_dir: Path,
    ocr_map: dict[str, str],
    bm25_idx: Any,
    variants: tuple[str, ...],
    tag: str,
    out_dir: Path,
    rag_top_k: int,
    torch_mod: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, str], dict[str, Any], dict[str, float]]:
    if torch_mod.cuda.is_available():
        torch_mod.cuda.reset_peak_memory_stats()
    adapter = Qwen3VLAdapter(lock.qa)
    adapter.load(base_dir=base_dir)
    o_res, r_res, o_preds, r_preds, shas = {}, {}, {}, {}, {}
    try:
        for v in variants:
            op = _run_oracle_variant(adapter, rows, img_dir, ocr_map, v)
            o_preds[v], o_res[v] = op, summarize_qa_rows(op)
            shas[f"oracle_{v}"] = write_preds_jsonl(out_dir, f"v31_qa_{tag}_oracle_{v}.jsonl", op)
            if bm25_idx is not None:
                rp = _run_rag_variant(adapter, rows, img_dir, ocr_map, bm25_idx, v, top_k=rag_top_k)
                r_preds[v], r_res[v] = rp, summarize_qa_rows(rp, has_retrieval=True)
                shas[f"rag_{v}"] = write_preds_jsonl(out_dir, f"v31_qa_{tag}_rag_{v}.jsonl", rp)
        meta = {"adapter_active": adapter.adapter_active, "adapter_sha256": adapter.loaded_adapter_sha256}
        return o_res, r_res, compute_ci_block(o_preds, r_preds), shas, meta, peak_vram_mb(torch_mod)
    finally:
        adapter.unload()


def _build_qa_report_payload(
    tag: str,
    eval_jsonl: Path,
    ocr_cache_path: Path | None,
    meta: dict[str, Any],
    o_res: dict[str, Any],
    r_res: dict[str, Any],
    cis: dict[str, Any],
    shas: dict[str, str],
    vram: dict[str, float],
    elapsed_s: float,
) -> dict[str, Any]:
    return {
        "gate": "V3.1-QA",
        "status": "ok",
        "tag": tag,
        "eval_dataset": eval_jsonl.name,
        "ocr_cache_used": ocr_cache_path.name if ocr_cache_path and ocr_cache_path.is_file() else None,
        "adapter": meta,
        "oracle_qa": o_res,
        "end_to_end_rag": r_res,
        "paired_bootstrap_ci": cis,
        "predictions_sha256": shas,
        "peak_vram": vram,
        "elapsed_s": round(elapsed_s, 2),
    }


def _prepare_qa_context(
    lock_path: Path, base_dir: Path, out_dir: Path, eval_jsonl: Path, opts: dict[str, Any]
) -> tuple[ReleaseLock, Path, dict[str, str], Any]:
    image_root: Path | None = opts.get("image_root")
    img_dir = image_root if (image_root is not None and image_root.is_dir()) else eval_jsonl.parent
    raw_ocr, ocr_map = load_ocr_texts(opts.get("ocr_cache_path"))
    bm25_idx = build_ocr_bm25_index(raw_ocr) if (opts.get("run_rag", True) and raw_ocr) else None
    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=base_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return lock, img_dir, ocr_map, bm25_idx


def run_v3_qa_rag_ablation(
    lock_path: Path, base_dir: Path, out_dir: Path, eval_jsonl: Path | None = None, **opts: Any
) -> dict[str, Any]:
    """Run isolated Q0/Q1/Q2 Oracle QA and End-to-End OCR-BM25 RAG benchmarks on locked Qwen3-VL."""
    import torch

    t0, tag = time.perf_counter(), str(opts.get("tag", "dev60"))
    if eval_jsonl is None or not eval_jsonl.is_file():
        payload = {"gate": "V3.1-QA", "status": "blocked_missing_eval_jsonl", "elapsed_s": 0.0}
        write_v3_report(out_dir, f"v31_qa_{tag}.json", payload)
        return payload
    lock, img_dir, ocr_map, bm25_idx = _prepare_qa_context(lock_path, base_dir, out_dir, eval_jsonl, opts)
    rows = load_eval_rows(eval_jsonl, opts.get("max_samples"))
    res = _execute_qa_variants(
        lock,
        base_dir,
        rows,
        img_dir,
        ocr_map,
        bm25_idx,
        opts.get("variants", _VARIANTS),
        tag,
        out_dir,
        int(opts.get("rag_top_k", 3)),
        torch,
    )
    payload = _build_qa_report_payload(
        tag,
        eval_jsonl,
        opts.get("ocr_cache_path"),
        res[4],
        res[0],
        res[1],
        res[2],
        res[3],
        res[5],
        time.perf_counter() - t0,
    )
    write_v3_report(out_dir, f"v31_qa_{tag}.json", payload)
    return payload
