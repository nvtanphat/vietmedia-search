"""Shared QA evaluator: normalization, scoring, subgroup aggregation, and adapter-enforced runner.

Reused identically across dev/val_300/dev_60 evaluation and locked G4 frozen QA test.
Preserves exact distinction between VietMedia ANLS and Paper ANLS, and separates
structural citation validity from unannotated semantic claim support.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

from .qa_metrics import (
    compute_anls,
    compute_exact_match,
    compute_paper_anls,
    compute_token_f1,
)

logger = logging.getLogger(__name__)


def load_ocr_cache_texts(
    input_root: Path,
    *,
    allowed_ids: set[str] | None = None,
    skip_empty: bool = False,
) -> dict[str, str]:
    """Load merged EasyOCR cache JSON files, logging unreadable/malformed caches."""
    merged: dict[str, str] = {}
    for p in sorted(input_root.rglob("ocr_cache*.json")):
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("skipping unreadable ocr cache %s: %s", p, exc)
            continue
        texts = payload.get("texts")
        if not isinstance(texts, dict):
            continue
        for k, v in texts.items():
            key = str(k)
            val = str(v)
            if allowed_ids is not None and key not in allowed_ids:
                continue
            if skip_empty and not val.strip():
                continue
            merged[key] = val
    return merged


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _normalize_single_qa_item(idx: int, r: dict[str, Any]) -> dict[str, Any]:
    raw_imgs = r.get("image_paths") or ([r["image_path"]] if r.get("image_path") else [])
    imgs = [str(p).replace("\\", "/") for p in raw_imgs]
    return {
        "question_id": str(r.get("question_id") or f"qa::{idx}"),
        "kind": str(r.get("kind") or ("multi" if len(imgs) > 1 else "single")),
        "image_paths": imgs,
        "question": str(r.get("question", "")).strip(),
        "answer": str(r.get("answer", "")).strip(),
        "answer_source": str(r.get("answer_source") or "unknown"),
    }


def normalize_qa_items(raw: Any) -> list[dict[str, Any]]:
    """Normalize QA dataset JSON/list entries into a canonical schema."""
    rows = raw["items"] if isinstance(raw, dict) and "items" in raw else list(raw)
    return [_normalize_single_qa_item(idx, r) for idx, r in enumerate(rows)]


def score_qa_prediction(
    item: dict[str, Any],
    *,
    pred_answer: str,
    status: str,
    latency_ms: float,
    validation_error: str | None = None,
    citation_reference_valid: bool = False,
    citation_complete: bool = False,
    source_correct: bool | None = None,
    semantic_claim_support_status: str = "unannotated_not_evaluated",
) -> dict[str, Any]:
    """Score a single QA prediction using canonical VietMedia + Paper ANLS metrics."""
    gt = str(item["answer"]).strip()
    return {
        "question_id": str(item["question_id"]),
        "kind": str(item["kind"]),
        "answer_source": str(item.get("answer_source") or "unknown"),
        "status": status,
        "ground_truth": gt,
        "pred_answer": pred_answer,
        "anls": compute_anls(pred_answer, gt),
        "paper_anls": compute_paper_anls(pred_answer, gt),
        "token_f1": compute_token_f1(pred_answer, gt),
        "exact_match": compute_exact_match(pred_answer, gt),
        "schema_valid": validation_error is None,
        "citation_reference_valid": bool(citation_reference_valid),
        "citation_complete": bool(citation_complete),
        "source_correct": source_correct,
        "semantic_claim_support_status": semantic_claim_support_status,
        "validation_error": validation_error,
        "latency_ms": round(float(latency_ms), 2),
    }


def _extract_qa_flags(sub: list[dict[str, Any]], key: str, legacy_key: str) -> list[bool]:
    return [bool(r.get(key, r.get(legacy_key, False))) for r in sub]


def aggregate_qa_rows(sub: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate scored QA rows identically to locked G4 reports (empty-safe)."""
    if not sub:
        return {
            "count": 0,
            "ANLS": 0.0,
            "paper_ANLS": 0.0,
            "Token_F1": 0.0,
            "Exact_Match": 0.0,
            "schema_valid_rate": 0.0,
            "citation_reference_validity": 0.0,
            "invalid_output_count": 0,
            "semantic_claim_support_status": "unannotated_not_evaluated",
            "avg_latency_ms": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
        }
    n = len(sub)
    lats = sorted(float(r.get("latency_ms", 0.0)) for r in sub)
    schema_vals = _extract_qa_flags(sub, "schema_valid", "option_c_schema_valid")
    ref_vals = _extract_qa_flags(sub, "citation_reference_valid", "option_c_ref_valid")
    return {
        "count": n,
        "ANLS": round(sum(float(r["anls"]) for r in sub) / n, 4),
        "paper_ANLS": round(sum(float(r["paper_anls"]) for r in sub) / n, 4),
        "Token_F1": round(sum(float(r["token_f1"]) for r in sub) / n, 4),
        "Exact_Match": round(sum(float(r["exact_match"]) for r in sub) / n, 4),
        "schema_valid_rate": round(sum(schema_vals) / n, 4),
        "citation_reference_validity": round(sum(ref_vals) / n, 4),
        "invalid_output_count": sum(r.get("status") == "invalid_output" for r in sub),
        "semantic_claim_support_status": "unannotated_not_evaluated",
        "avg_latency_ms": round(sum(lats) / n, 1),
        "p50_latency_ms": round(lats[n // 2], 1),
        "p95_latency_ms": round(lats[min(n - 1, int(0.95 * n))], 1),
    }


def summarize_qa_predictions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute overall, single, multi, and per-answer_source breakdowns from prediction rows."""
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_src[str(r.get("answer_source") or "unknown")].append(r)
    return {
        "overall": aggregate_qa_rows(rows),
        "single": aggregate_qa_rows([r for r in rows if r.get("kind") == "single"]),
        "multi": aggregate_qa_rows([r for r in rows if r.get("kind") == "multi"]),
        "by_answer_source": {s: aggregate_qa_rows(rs) for s, rs in sorted(by_src.items())},
    }


def evaluate_qa_with_adapter(
    adapter: Any,
    items: list[dict[str, Any]],
    image_root: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate normalized QA items strictly through the canonical Qwen3VLAdapter contract."""
    from PIL import Image

    from src.vietmedia.qa import run_qa_s

    preds: list[dict[str, Any]] = []
    for item in items:
        img_refs = list(item["image_paths"])
        imgs = [Image.open(image_root / p).convert("RGB") for p in img_refs]
        resp = run_qa_s(
            adapter,
            question_vi=item["question"],
            images=imgs,
            image_ids=img_refs,
            annotated_relevant_sources=set(img_refs),
        )
        audit = resp.grounding_audit
        preds.append(
            score_qa_prediction(
                item,
                pred_answer=resp.answer_vi,
                status=resp.status,
                latency_ms=resp.latency_ms,
                validation_error=resp.validation_error,
                citation_reference_valid=bool(audit.citation_reference_valid) if audit else False,
                citation_complete=bool(audit.citation_complete) if audit else False,
                source_correct=audit.source_correct if audit else None,
                semantic_claim_support_status=audit.semantic_claim_support_status
                if audit
                else "unannotated_not_evaluated",
            )
        )
    return summarize_qa_predictions(preds), preds
