"""GATE V3-5 Kaggle T4 QA/RAG ablation runner (temporal multi-frame + OCR/ASR + checkpoint comparison)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from offline.evaluation.v3.common import peak_vram_mb, write_v3_report
from src.vietmedia.config import ReleaseLock
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.qa import (
    Qwen3VLAdapter,
    build_multimodal_qa_context,
    compute_question_aware_allocation_weights,
    select_grounded_citations,
)


def _evaluate_grounding_hygiene(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit selective citation behavior vs default-all-images baseline on supplied items."""
    default_counts: list[int] = []
    selective_counts: list[int] = []
    for row in items:
        ev = [
            EvidenceItem(
                evidence_id=f"ev_{i}",
                source_image_id=str(s["id"]),
                media_type=str(s.get("media_type", "image")),
                ocr_text=s.get("ocr_text"),
                asr_text=s.get("asr_text"),
            )
            for i, s in enumerate(row.get("evidence") or [])
        ]
        if not ev:
            continue
        default_counts.append(len(ev))
        sel = select_grounded_citations(str(row.get("answer_vi") or ""), str(row.get("question_vi") or ""), ev)
        selective_counts.append(len(sel))
    if not default_counts:
        return {"status": "no_items"}
    return {
        "n_items": len(default_counts),
        "avg_default_citations": round(sum(default_counts) / len(default_counts), 3),
        "avg_selective_citations": round(sum(selective_counts) / len(selective_counts), 3),
        "semantic_claim_support_status": "unannotated_not_evaluated",
    }


def _check_v3_qa_adapter_integrity(lock_path: Path, base_dir: Path, torch_mod: Any) -> dict[str, Any]:
    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=base_dir)
    adapter = Qwen3VLAdapter(lock.qa)
    adapter.load(base_dir=base_dir)
    try:
        ev = [
            EvidenceItem("ev_0", "sample", "video_shot", timestamp_ms=1000, end_timestamp_ms=4000, asr_text="xin chào")
        ]
        ctx = build_multimodal_qa_context(ev)
        weights = compute_question_aware_allocation_weights("người nói gì?", ev, [0.9])
        return {
            "status": "ok",
            "adapter_active": adapter.adapter_active,
            "adapter_sha256": adapter.loaded_adapter_sha256,
            "context_sample": ctx,
            "allocation_weights": weights,
            "peak_vram": peak_vram_mb(torch_mod),
        }
    finally:
        adapter.unload()


def run_v3_qa_rag_ablation(
    lock_path: Path, base_dir: Path, out_dir: Path, eval_json: Path | None = None
) -> dict[str, Any]:
    """Run GATE V3-5 grounded QA checks and optional dataset evaluation on Kaggle T4."""
    import torch

    t0 = time.perf_counter()
    adapter_info = _check_v3_qa_adapter_integrity(lock_path, base_dir, torch)
    hygiene: dict[str, Any] = {"status": "not_evaluated_missing_eval_json"}
    if eval_json is not None and eval_json.is_file():
        hygiene = _evaluate_grounding_hygiene(list(json.loads(eval_json.read_text(encoding="utf-8"))))
    payload = {
        "gate": "V3-5",
        "adapter_check": adapter_info,
        "grounding_hygiene": hygiene,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    write_v3_report(out_dir, "v3_qa_rag_ablation.json", payload)
    return payload
