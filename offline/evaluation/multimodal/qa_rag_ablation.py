"""GATE V3-5 end-to-end Qwen3-VL inference benchmark: V2.1 baseline vs V3 candidate on dev_60."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation.multimodal.common import paired_bootstrap_ci, peak_vram_mb, sha256_file, write_v3_report
from offline.evaluation.qa_metrics import (
    compute_anls,
    compute_exact_match,
    compute_paper_anls,
    compute_token_f1,
)
from src.vietmedia.config import ReleaseLock
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.qa import Qwen3VLAdapter, compute_question_aware_allocation_weights


def _load_eval_rows(eval_jsonl: Path, limit: int | None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in eval_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit is not None else rows


def _load_row_media(row: dict[str, Any], image_root: Path) -> tuple[list[Any], list[EvidenceItem]]:
    from PIL import Image

    imgs, evs = [], []
    for idx, rel in enumerate(list(row.get("image_paths") or [])):
        fp = image_root / str(rel)
        if not fp.is_file():
            fp = image_root / "images" / Path(str(rel)).name
        if not fp.is_file():
            raise FileNotFoundError(f"Missing eval image {rel!r} under {image_root}")
        imgs.append(Image.open(fp).convert("RGB"))
        evs.append(EvidenceItem(evidence_id=f"ev_{idx}", source_image_id=Path(str(rel)).name, media_type="image"))
    return imgs, evs


def _score_prediction(row: dict[str, Any], resp: Any, gt: str, supplied_ids: set[str]) -> dict[str, Any]:
    pred = str(resp.answer_vi or "")
    cited = list(resp.cited_evidence_ids or [])
    ref_valid = 1.0 if all(c in supplied_ids for c in cited) else 0.0
    return {
        "question_id": str(row.get("question_id") or ""),
        "kind": str(row.get("kind") or "single"),
        "question": str(row.get("question") or ""),
        "ground_truth": gt,
        "prediction": pred,
        "status": resp.status,
        "anls": compute_anls(pred, gt),
        "paper_anls": compute_paper_anls(pred, gt),
        "token_f1": compute_token_f1(pred, gt),
        "em": compute_exact_match(pred, gt),
        "citation_count": len(cited),
        "supplied_count": len(supplied_ids),
        "citation_ref_valid": ref_valid,
        "citation_completeness": round(len(cited) / max(1, len(supplied_ids)), 4),
        "latency_ms": round(float(resp.latency_ms), 2),
        "cited_ids": cited,
    }


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def _mean(key: str, subset: list[dict[str, Any]]) -> float:
        return round(float(np.mean([float(r[key]) for r in subset])), 6) if subset else 0.0

    single = [r for r in rows if r["kind"] == "single"]
    multi = [r for r in rows if r["kind"] == "multi"]
    lats = [float(r["latency_ms"]) for r in rows]
    return {
        "n_total": len(rows),
        "n_single": len(single),
        "n_multi": len(multi),
        "ANLS": _mean("anls", rows),
        "paper_ANLS": _mean("paper_anls", rows),
        "Token_F1": _mean("token_f1", rows),
        "EM": _mean("em", rows),
        "single_ANLS": _mean("anls", single),
        "multi_ANLS": _mean("anls", multi),
        "citation_reference_validity": _mean("citation_ref_valid", rows),
        "avg_citations": _mean("citation_count", rows),
        "avg_citation_completeness": _mean("citation_completeness", rows),
        "source_correctness": "not_evaluated_oracle_input",
        "semantic_claim_support_status": "unannotated_not_evaluated",
        "latency_p50_ms": round(float(np.percentile(lats, 50)), 2) if lats else 0.0,
        "latency_p95_ms": round(float(np.percentile(lats, 95)), 2) if lats else 0.0,
    }


def _run_variant(
    adapter: Qwen3VLAdapter,
    rows: list[dict[str, Any]],
    image_root: Path,
    *,
    use_v3: bool,
) -> list[dict[str, Any]]:
    preds: list[dict[str, Any]] = []
    for row in rows:
        q = str(row.get("question") or "")
        gt = str(row.get("answer") or "")
        imgs, evs = _load_row_media(row, image_root)
        weights = compute_question_aware_allocation_weights(q, evs) if use_v3 else None
        resp = adapter.answer(
            q,
            imgs,
            evs,
            qa_mode="QA-S",
            allocation_weights=weights,
            use_selective_citations=use_v3,
        )
        preds.append(_score_prediction(row, resp, gt, {e.evidence_id for e in evs}))
    return preds


def _write_preds_jsonl(out_dir: Path, name: str, preds: list[dict[str, Any]]) -> str:
    p = out_dir / name
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in preds) + "\n", encoding="utf-8")
    return sha256_file(p)


def _execute_pair(
    lock: ReleaseLock, base_dir: Path, rows: list[dict[str, Any]], img_dir: Path, torch_mod: Any
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, float]]:
    if torch_mod.cuda.is_available():
        torch_mod.cuda.reset_peak_memory_stats()
    adapter = Qwen3VLAdapter(lock.qa)
    adapter.load(base_dir=base_dir)
    try:
        base_preds = _run_variant(adapter, rows, img_dir, use_v3=False)
        v3_preds = _run_variant(adapter, rows, img_dir, use_v3=True)
        meta = {"adapter_active": adapter.adapter_active, "adapter_sha256": adapter.loaded_adapter_sha256}
        return base_preds, v3_preds, meta, peak_vram_mb(torch_mod)
    finally:
        adapter.unload()


def _assemble_qa_payload(
    eval_jsonl: Path,
    out_dir: Path,
    base_preds: list[dict[str, Any]],
    v3_preds: list[dict[str, Any]],
    meta: dict[str, Any],
    vram: dict[str, float],
    elapsed_s: float,
) -> dict[str, Any]:
    return {
        "gate": "V3-5",
        "status": "ok",
        "eval_dataset": str(eval_jsonl.name),
        "adapter": meta,
        "before_v21_baseline": _summarize_rows(base_preds),
        "after_v3_candidate": _summarize_rows(v3_preds),
        "paired_ci_anls_v3_minus_v21": paired_bootstrap_ci(
            [float(r["anls"]) for r in base_preds], [float(r["anls"]) for r in v3_preds]
        ),
        "predictions_sha256": {
            "baseline": _write_preds_jsonl(out_dir, "v3_qa_baseline_preds.jsonl", base_preds),
            "v3_candidate": _write_preds_jsonl(out_dir, "v3_qa_candidate_preds.jsonl", v3_preds),
        },
        "peak_vram": vram,
        "elapsed_s": round(elapsed_s, 2),
    }


def run_v3_qa_rag_ablation(
    lock_path: Path,
    base_dir: Path,
    out_dir: Path,
    eval_jsonl: Path | None = None,
    *,
    image_root: Path | None = None,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Run real end-to-end Qwen3-VL inference comparing V2.1 baseline vs V3 candidate."""
    import torch

    t0 = time.perf_counter()
    if eval_jsonl is None or not eval_jsonl.is_file():
        payload = {"gate": "V3-5", "status": "blocked_missing_eval_jsonl", "elapsed_s": 0.0}
        write_v3_report(out_dir, "v3_qa_rag_ablation.json", payload)
        return payload
    img_dir = image_root if (image_root is not None and image_root.is_dir()) else eval_jsonl.parent
    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=base_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    b_p, v_p, meta, vram = _execute_pair(lock, base_dir, _load_eval_rows(eval_jsonl, max_samples), img_dir, torch)
    payload = _assemble_qa_payload(eval_jsonl, out_dir, b_p, v_p, meta, vram, time.perf_counter() - t0)
    write_v3_report(out_dir, "v3_qa_rag_ablation.json", payload)
    return payload
