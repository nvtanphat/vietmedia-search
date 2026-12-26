"""Scoring, media loading, and OCR cache helpers for V3.1 QA/RAG evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation.multimodal.common import paired_bootstrap_ci, sha256_file
from offline.evaluation.qa_metrics import (
    compute_anls,
    compute_exact_match,
    compute_paper_anls,
    compute_token_f1,
)
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.qa import verify_citation_support


def load_eval_rows(eval_jsonl: Path, limit: int | None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in eval_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit is not None else rows


def load_ocr_texts(ocr_cache_path: Path | None) -> tuple[dict[str, str], dict[str, str]]:
    if ocr_cache_path is None or not ocr_cache_path.is_file():
        return {}, {}
    raw = json.loads(ocr_cache_path.read_text(encoding="utf-8"))
    texts = dict(raw.get("texts") or raw.get("ocr_by_id") or {})
    lookup: dict[str, str] = {}
    for k, v in texts.items():
        clean = str(v or "").strip()
        lookup[str(k)] = clean
        lookup.setdefault(Path(str(k)).name, clean)
    return texts, lookup


def resolve_img_path(rel: str, image_root: Path) -> Path:
    for cand in (image_root / rel, image_root / "images" / Path(rel).name):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Missing eval image {rel!r} under {image_root}")


def load_media_list(
    paths: list[str], image_root: Path, ocr_map: dict[str, str]
) -> tuple[list[Any], list[EvidenceItem]]:
    from PIL import Image

    imgs, evs = [], []
    for idx, rel in enumerate(paths):
        s_rel, name = str(rel), Path(str(rel)).name
        imgs.append(Image.open(resolve_img_path(s_rel, image_root)).convert("RGB"))
        evs.append(
            EvidenceItem(
                evidence_id=f"ev_{idx}",
                source_image_id=name,
                media_type="image",
                ocr_text=ocr_map.get(s_rel) or ocr_map.get(name),
            )
        )
    return imgs, evs


def _recall_at_5(gt_sources: set[str] | None, retrieved_ids: list[str] | None) -> float:
    if not gt_sources or retrieved_ids is None:
        return 0.0
    return round(sum(1 for g in gt_sources if g in retrieved_ids[:5]) / len(gt_sources), 6)


def score_prediction(
    row: dict[str, Any],
    resp: Any,
    gt: str,
    supplied_evs: list[EvidenceItem],
    *,
    gt_sources: set[str] | None = None,
    retrieved_ids: list[str] | None = None,
) -> dict[str, Any]:
    pred, cited = str(resp.answer_vi or ""), list(resp.cited_evidence_ids or [])
    supplied_ids = {e.evidence_id for e in supplied_evs}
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
        "citation_ref_valid": 1.0 if (cited and all(c in supplied_ids for c in cited)) else 0.0,
        "citation_support_status": verify_citation_support(pred, cited, supplied_evs)["support_status"],
        "evidence_recall_5": _recall_at_5(gt_sources, retrieved_ids),
        "latency_ms": round(float(resp.latency_ms), 2),
        "cited_ids": cited,
    }


def _mean_key(key: str, rows: list[dict[str, Any]]) -> float:
    return round(float(np.mean([float(r[key]) for r in rows])), 6) if rows else 0.0


def _pct_key(rows: list[dict[str, Any]], q: float) -> float:
    return round(float(np.percentile([float(r["latency_ms"]) for r in rows], q)), 2) if rows else 0.0


def summarize_qa_rows(rows: list[dict[str, Any]], *, has_retrieval: bool = False) -> dict[str, Any]:
    single = [r for r in rows if r["kind"] == "single"]
    multi = [r for r in rows if r["kind"] == "multi"]
    sup = round(float(np.mean([r["citation_support_status"] == "lexical_supported" for r in rows])), 4) if rows else 0.0
    out: dict[str, Any] = {
        "n_total": len(rows),
        "n_single": len(single),
        "n_multi": len(multi),
        "ANLS": _mean_key("anls", rows),
        "paper_ANLS": _mean_key("paper_anls", rows),
        "Token_F1": _mean_key("token_f1", rows),
        "EM": _mean_key("em", rows),
        "single_ANLS": _mean_key("anls", single),
        "multi_ANLS": _mean_key("anls", multi),
        "citation_reference_validity": _mean_key("citation_ref_valid", rows),
        "avg_citations": _mean_key("citation_count", rows),
        "lexical_supported_rate": sup,
        "semantic_claim_support_status": "unannotated_not_evaluated",
        "latency_p50_ms": _pct_key(rows, 50),
        "latency_p95_ms": _pct_key(rows, 95),
    }
    if has_retrieval:
        out["evidence_recall_5"] = _mean_key("evidence_recall_5", rows)
    return out


def write_preds_jsonl(out_dir: Path, name: str, preds: list[dict[str, Any]]) -> str:
    p = out_dir / name
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in preds) + "\n", encoding="utf-8")
    return sha256_file(p)


def compute_ci_block(
    oracle_p: dict[str, list[dict[str, Any]]], rag_p: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, store, v_cmp in (
        ("oracle_Q1_vs_Q0", oracle_p, "Q1"),
        ("oracle_Q2_vs_Q0", oracle_p, "Q2"),
        ("rag_Q1_vs_Q0", rag_p, "Q1"),
        ("rag_Q2_vs_Q0", rag_p, "Q2"),
    ):
        if "Q0" in store and v_cmp in store:
            out[label] = paired_bootstrap_ci([r["anls"] for r in store["Q0"]], [r["anls"] for r in store[v_cmp]])
    return out
