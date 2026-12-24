"""Helper routines for the offline multi-hop Multimodal RAG ablation suite."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from offline.evaluation import write_json
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context
from src.vietmedia.qa import (
    wrap_direct_answer_as_grounded_response,
)
from src.vietmedia.serving.runtime import AIRuntime

from ..common import sha256_file
from .reasoning import (
    build_conditioned_qa_question,
    build_evidence_extract_prompt,
    needs_evidence_conditioning,
    parse_evidence_extraction,
    safe_eval_arithmetic,
)
from .retrieval import (
    build_decomposition_prompt,
    needs_decomposition,
    parse_subqueries,
)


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


def _run_ocr_extraction(gallery_ids: list[str], img_map: dict[str, Path]) -> tuple[dict[str, str], int]:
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
    return texts, non_empty


def extract_or_load_ocr(
    gallery_ids: list[str], img_map: dict[str, Path], cache_path: Path, *, tag: str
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
    texts, non_empty = _run_ocr_extraction(gallery_ids, img_map)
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


def _synthesize_conditioned_answer(
    rt: AIRuntime,
    question_vi: str,
    images: list[Any],
    evidence: list[EvidenceItem],
    parsed: dict[str, Any],
    ext_ms: float,
    qa_mode: str,
    return_logprobs: bool,
) -> tuple[Any, dict[str, Any]]:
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
        prompt=build_evidence_extract_prompt(question_vi, ev_ids), images=images, max_new_tokens=160, use_adapter=False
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
    return _synthesize_conditioned_answer(rt, question_vi, images, evidence, parsed, ext_ms, qa_mode, return_logprobs)
