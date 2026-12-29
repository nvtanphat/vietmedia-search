"""Grounded Visual QA service reusing Qwen3VLAdapter and strict no-fabrication citation rules."""

from __future__ import annotations

import logging
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import Asset
from apps.api.services.qa_evidence import (
    QATimings,
    _resolve_exact_segment_and_version,
    build_insufficient_qa_payload,
    finalize_qa_payload,
    load_evidence_entries,
)
from apps.api.services.qa_pipeline.media_loaders import validate_entry_bounds_before_gpu
from apps.api.services.qa_pipeline.payloads import apply_selective_gate, resolve_qa_policy_and_model
from apps.api.services.qa_pipeline.retrieval import retrieve_workspace_entries_with_meta, score_selected_for_selective
from apps.api.storage import ObjectStore, QdrantStore
from src.vietmedia.config import RetrievalPolicyConfig, SelectivePolicyConfig
from src.vietmedia.serving.endpoints.timing import collect_timings
from src.vietmedia.serving.runtime import RuntimeProtocol

logger = logging.getLogger(__name__)

_MSG_NO_MEDIA = "Không tìm thấy tài nguyên media phù hợp trong không gian làm việc để trả lời câu hỏi này."
_MSG_NO_VALID_IMAGES = "Không có bằng chứng hợp lệ (hình ảnh, văn bản hoặc âm thanh) để trả lời câu hỏi này."
_MSG_LOW_CONFIDENCE = "Không đủ bằng chứng đáng tin cậy trong tài nguyên đã truy xuất để trả lời câu hỏi này."


def _resolve_explicit_assets(db: Session, workspace_id: str, asset_ids: list[str]) -> list[Asset]:
    assets: list[Asset] = []
    seen: set[str] = set()
    for aid in asset_ids[:4]:
        if aid in seen:
            continue
        asset = db.scalar(
            select(Asset).where(Asset.id == aid, Asset.workspace_id == workspace_id, Asset.deleted_at.is_(None))
        )
        if asset is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"asset_not_found:{aid}")
        assets.append(asset)
        seen.add(aid)
    return assets


def _log_qa_done(out: dict[str, Any], gen: str) -> None:
    bd = out.get("latency_breakdown_ms") or {}
    logger.info(
        "qa_done id=%s mode=%s status=%s cites=%d gen=%s ret=%.1f load=%.1f q=%.1f qa=%.1f sel=%.1f tot=%.1f",
        out["request_id"],
        out["qa_mode"],
        out["status"],
        len(out["citations"]),
        gen,
        bd.get("retrieval_ms", 0.0),
        bd.get("model_load_ms", 0.0),
        bd.get("queue_wait_ms", 0.0),
        bd.get("qa_inference_ms", 0.0),
        bd.get("selective_verify_ms", 0.0),
        bd.get("total_ms", 0.0),
    )


def _record_qa_timings(runtime: RuntimeProtocol, resp: Any, timings: QATimings, t_qa0: float) -> None:
    call = runtime.last_call_timing() if hasattr(runtime, "last_call_timing") else {}
    timings.queue_wait_ms += float(call.get("queue_wait_ms") or 0.0)
    load_ms = float(call.get("model_load_ms") or 0.0)
    timings.model_load_ms += load_ms
    if "exec_ms" in call:
        timings.qa_inference_ms = max(0.0, float(call["exec_ms"]) - load_ms)
    else:
        timings.qa_inference_ms = float(resp.latency_ms or (time.perf_counter() - t_qa0) * 1000.0)


def _infer_and_finalize(
    runtime: RuntimeProtocol,
    images: list[Any],
    evidence: list[Any],
    citation_meta: dict[str, dict[str, Any]],
    **kw: Any,
) -> dict[str, Any]:
    timings, need_sel, t_qa0 = kw["timings"], kw["need_selective"], time.perf_counter()
    resp = runtime.answer_qa(
        question_vi=kw["question_vi"],
        images=images,
        evidence=evidence,
        qa_mode=kw["qa_mode"],
        annotated_relevant_sources=None,
        return_logprobs=need_sel,
        include_evidence_context=True,
        use_selective_citations=True,
        allow_visual_fallback=False,
    )
    _record_qa_timings(runtime, resp, timings, t_qa0)
    out_status, out_answer = resp.status, resp.answer_vi
    if resp.status == "answered" and need_sel:
        out_status, out_answer = apply_selective_gate(
            runtime, kw["question_vi"], resp, images, evidence, kw["retrieval_signals"], timings, _MSG_LOW_CONFIDENCE
        )
    out = finalize_qa_payload(
        kw["request_id"],
        kw["qa_mode"],
        resp,
        citation_meta,
        out_status,
        out_answer,
        kw["model_version"],
        kw["adapter_sha"],
        timings,
    )
    _log_qa_done(out, runtime.active_generation)
    return out


def _has_usable_evidence(images: list[Any], evidence: list[Any]) -> bool:
    if not evidence:
        return False
    return bool(images) or any(
        bool((e.ocr_text or "").strip() or (e.asr_text or "").strip() or e.audio_events) for e in evidence
    )


def _run_qa_inference_stage(
    db: Session,
    store: ObjectStore,
    runtime: RuntimeProtocol,
    entries: list[tuple[Asset, dict[str, Any] | None]],
    ctx: dict[str, Any],
    timings: QATimings,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="vms_qa_") as td:
        t_media0 = time.perf_counter()
        ret_obj = getattr(runtime, "effective_retrieval_config", None) or getattr(runtime.lock_spec, "retrieval", None)
        n_vframes = int(getattr(ret_obj, "num_video_frames", 4))
        images, evidence, citation_meta = load_evidence_entries(
            db, store, entries, runtime.active_generation, Path(td), num_video_frames=n_vframes
        )
        timings.media_load_ms = (time.perf_counter() - t_media0) * 1000.0
        if not _has_usable_evidence(images, evidence):
            return build_insufficient_qa_payload(
                ctx["request_id"],
                ctx["qa_mode"],
                _MSG_NO_VALID_IMAGES,
                ctx["model_version"],
                ctx["adapter_sha"],
                timings,
            )
        return _infer_and_finalize(runtime, images, evidence, citation_meta, timings=timings, **ctx)


def _score_if_selective(
    db: Session,
    store: ObjectStore,
    runtime: RuntimeProtocol,
    kw: dict[str, Any],
    entries: list[tuple[Asset, dict[str, Any] | None]],
) -> dict[str, float]:
    if not kw.get("need_selective_cfg"):
        return {}
    return score_selected_for_selective(db, store, runtime, kw["workspace_id"], kw["question_vi"], entries)


def _resolve_qa_candidates(
    db: Session, store: ObjectStore, qdrant: QdrantStore, runtime: RuntimeProtocol, **kw: Any
) -> tuple[list[tuple[Asset, dict[str, Any] | None]], str, dict[str, float], dict[str, Any]]:
    ws = kw["workspace_id"]
    if refs := kw.get("evidence_refs"):
        a_map = {
            a.id: a for a in _resolve_explicit_assets(db, ws, [str(r["asset_id"]) for r in refs if r.get("asset_id")])
        }
        entries: list[tuple[Asset, dict[str, Any] | None]] = [
            (a_map[str(r["asset_id"])], dict(r)) for r in refs if str(r.get("asset_id") or "") in a_map
        ]
        validate_entry_bounds_before_gpu(db, runtime.active_generation, entries, _resolve_exact_segment_and_version)
        return entries, "QA-S", _score_if_selective(db, store, runtime, kw, entries), {}
    if asset_ids := kw.get("asset_ids"):
        sel_entries: list[tuple[Asset, dict[str, Any] | None]] = [
            (a, None) for a in _resolve_explicit_assets(db, ws, asset_ids)
        ]
        return sel_entries, "QA-S", _score_if_selective(db, store, runtime, kw, sel_entries), {}
    ret_entries, signals, rag_meta = retrieve_workspace_entries_with_meta(db, store, qdrant, runtime, **kw)
    return ret_entries, "QA-C0", signals, rag_meta


def _make_qa_ctx(
    request_id: str,
    qa_mode: str,
    question_vi: str,
    need_selective: bool,
    signals: dict[str, float],
    model_ver: str,
    adapter_sha: str | None,
) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "qa_mode": qa_mode,
        "question_vi": question_vi,
        "need_selective": need_selective,
        "retrieval_signals": signals,
        "model_version": model_ver,
        "adapter_sha": adapter_sha,
    }


def _resolve_and_run_qa(
    db: Session,
    store: ObjectStore,
    qdrant: QdrantStore,
    runtime: RuntimeProtocol,
    request_id: str,
    timings: QATimings,
    top_k: int | None,
    cand_kw: dict[str, Any],
) -> dict[str, Any]:
    ret_cfg, sel_cfg, eff_top_k, model_ver, adapter_sha = resolve_qa_policy_and_model(
        runtime, top_k, RetrievalPolicyConfig, SelectivePolicyConfig
    )
    cand_kw.update(
        {"ret_cfg": ret_cfg, "eff_top_k": eff_top_k, "need_selective_cfg": sel_cfg.enabled, "timings": timings}
    )
    started = time.perf_counter()
    with collect_timings() as measured:
        entries, qa_mode, signals, rag_meta = _resolve_qa_candidates(db, store, qdrant, runtime, **cand_kw)
    timings.record_retrieval(started, measured)
    if not entries:
        return build_insufficient_qa_payload(request_id, qa_mode, _MSG_NO_MEDIA, model_ver, adapter_sha, timings)
    suff_status = str(rag_meta.get("sufficiency_status") or "")
    suff_reason = str(rag_meta.get("sufficiency_reason") or "")
    blocking_reasons = {"low_rerank_confidence", "missing_required_sources", "missing_required_source_facet"}
    if suff_status == "insufficient" or (suff_status == "missing_evidence" and suff_reason in blocking_reasons):
        return build_insufficient_qa_payload(request_id, qa_mode, _MSG_LOW_CONFIDENCE, model_ver, adapter_sha, timings)
    ctx = _make_qa_ctx(
        request_id, qa_mode, cand_kw["question_vi"], bool(sel_cfg.enabled), signals, model_ver, adapter_sha
    )
    return _run_qa_inference_stage(db, store, runtime, entries, ctx, timings)


def execute_grounded_qa(
    db: Session,
    store: ObjectStore,
    qdrant: QdrantStore,
    runtime: RuntimeProtocol,
    *,
    workspace_id: str,
    question_vi: str,
    asset_ids: list[str] | None = None,
    evidence_refs: list[dict[str, Any]] | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Answer a Vietnamese visual question strictly from ACL-verified workspace media."""
    timings, request_id = QATimings(started_at=time.perf_counter()), str(uuid.uuid4())
    cand_kw: dict[str, Any] = {
        "workspace_id": workspace_id,
        "question_vi": question_vi,
        "asset_ids": asset_ids,
        "evidence_refs": evidence_refs,
    }
    return _resolve_and_run_qa(db, store, qdrant, runtime, request_id, timings, top_k, cand_kw)
