"""Grounded Visual QA service reusing Qwen3VLAdapter and strict no-fabrication citation rules."""

from __future__ import annotations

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
    apply_selective_gate,
    build_insufficient_qa_payload,
    finalize_qa_payload,
    load_evidence_items,
    resolve_qa_policy_and_model,
)
from apps.api.services.qa_pipeline.rag_orchestrator import rerank_and_select_hits
from apps.api.services.search import compute_visual_retrieval_signals, execute_search
from apps.api.storage import ObjectStore, QdrantStore
from src.vietmedia.config import RetrievalPolicyConfig, SelectivePolicyConfig
from src.vietmedia.qa import plan_vietnamese_query, select_evidence_adaptive
from src.vietmedia.serving.runtime import RuntimeProtocol

_MSG_NO_MEDIA = "Không tìm thấy tài nguyên media phù hợp trong không gian làm việc để trả lời câu hỏi này."
_MSG_NO_VALID_IMAGES = "Không có hình ảnh hợp lệ để trả lời câu hỏi này."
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


def _resolve_live_assets(db: Session, workspace_id: str, hits: list[dict[str, Any]]) -> list[Asset]:
    resolved: list[Asset] = []
    seen: set[str] = set()
    for hit in hits:
        aid = hit["asset_id"]
        if aid in seen:
            continue
        asset = db.get(Asset, aid)
        if asset is not None and asset.workspace_id == workspace_id and asset.deleted_at is None:
            resolved.append(asset)
            seen.add(aid)
    return resolved


def _select_candidate_assets(
    db: Session,
    workspace_id: str,
    hits: list[dict[str, Any]],
    ret_cfg: RetrievalPolicyConfig,
    question_vi: str,
    eff_top_k: int,
) -> list[Asset]:
    if ret_cfg.selection_policy == "adaptive_score_ratio" and hits:
        sel = select_evidence_adaptive(
            [h["asset_id"] for h in hits],
            [float(h["ranking_score"]) for h in hits],
            query_vi=question_vi,
            min_images=ret_cfg.min_images,
            max_images=eff_top_k,
            score_ratio_threshold=ret_cfg.score_ratio_threshold,
        )
        chosen = set(sel["selected_ids"])
        hits = [h for h in hits if h["asset_id"] in chosen]
    else:
        hits = hits[:eff_top_k]
    return _resolve_live_assets(db, workspace_id, hits)


def _resolve_rag_plan_and_pool(runtime: RuntimeProtocol, question_vi: str, eff_top_k: int) -> tuple[bool, int, bool]:
    rk_cfg = runtime.runtime_policy.reranker if runtime.runtime_policy is not None else None
    use_rk = bool(rk_cfg is not None and rk_cfg.enabled)
    pool_size = max(eff_top_k, rk_cfg.candidate_pool_size) if (use_rk and rk_cfg is not None) else max(eff_top_k, 4)
    plan = plan_vietnamese_query(question_vi)
    lex_ocr_only = plan.intent not in {"speech_question", "acoustic_event", "temporal_event", "cross_modal_multihop"}
    return use_rk, pool_size, lex_ocr_only


def _index_first_hits_by_asset(hits: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_asset: dict[str, dict[str, Any]] = {}
    for h in hits:
        if aid := str(h.get("asset_id") or ""):
            by_asset.setdefault(aid, h)
    return by_asset


def _retrieve_workspace_assets(
    db: Session,
    store: ObjectStore,
    qdrant: QdrantStore,
    runtime: RuntimeProtocol,
    **kw: Any,
) -> tuple[list[Asset], dict[str, float], dict[str, dict[str, Any]]]:
    ws, q_vi, ret_cfg, eff_top_k = kw["workspace_id"], kw["question_vi"], kw["ret_cfg"], kw["eff_top_k"]
    use_rk, pool_size, lex_ocr_only = _resolve_rag_plan_and_pool(runtime, q_vi, eff_top_k)
    search_opts = {
        "workspace_id": ws,
        "query_vi": q_vi,
        "top_k": pool_size,
        "mode": ret_cfg.mode,
        "lexical_only_ocr": lex_ocr_only,
    }
    search_res = execute_search(db, store, qdrant, runtime, **search_opts)
    signals = {k: float(v) for k, v in (search_res.get("retrieval_signals") or {}).items()}
    if kw["need_selective_cfg"] and ret_cfg.mode == "bm25":
        vs = compute_visual_retrieval_signals(db, qdrant, runtime, workspace_id=ws, query_vi=q_vi)
        signals["top1_visual"], signals["visual_margin"] = float(vs["top1_visual"]), float(vs["visual_margin"])
    hits = list(search_res["results"])
    hit_meta = _index_first_hits_by_asset(hits)
    if use_rk and hits:
        rk_opts = {"workspace_id": ws, "question_vi": q_vi, "hits": hits, "max_images": eff_top_k, "store": store}
        chosen, _meta = rerank_and_select_hits(db, runtime, **rk_opts)
        return _resolve_live_assets(db, ws, chosen), signals, _index_first_hits_by_asset(chosen) or hit_meta
    return _select_candidate_assets(db, ws, hits, ret_cfg, q_vi, eff_top_k), signals, hit_meta


def _infer_and_finalize(
    runtime: RuntimeProtocol,
    images: list[Any],
    evidence: list[Any],
    citation_meta: dict[str, dict[str, Any]],
    **kw: Any,
) -> dict[str, Any]:
    timings, need_sel = kw["timings"], kw["need_selective"]
    t_qa0 = time.perf_counter()
    resp = runtime.answer_qa(
        question_vi=kw["question_vi"],
        images=images,
        evidence=evidence,
        qa_mode=kw["qa_mode"],
        annotated_relevant_sources=None,
        return_logprobs=need_sel,
    )
    timings.qa_inference_ms = max((time.perf_counter() - t_qa0) * 1000.0, float(resp.latency_ms or 0.0))
    out_status, out_answer = resp.status, resp.answer_vi
    if resp.status == "answered" and need_sel:
        out_status, out_answer = apply_selective_gate(
            runtime, kw["question_vi"], resp, images, evidence, kw["retrieval_signals"], timings, _MSG_LOW_CONFIDENCE
        )
    return finalize_qa_payload(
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


def _run_qa_inference_stage(
    db: Session,
    store: ObjectStore,
    runtime: RuntimeProtocol,
    resolved_assets: list[Asset],
    ctx: dict[str, Any],
    timings: QATimings,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="vms_qa_") as td:
        t_media0 = time.perf_counter()
        images, evidence, citation_meta = load_evidence_items(
            db, store, resolved_assets, runtime.active_generation, Path(td), hit_meta_by_asset=ctx["hit_meta"]
        )
        timings.media_load_ms = (time.perf_counter() - t_media0) * 1000.0
        has_text_ev = any(
            bool((e.ocr_text or "").strip() or (e.asr_text or "").strip() or e.audio_events) for e in evidence
        )
        if not evidence or (not images and not has_text_ev):
            return build_insufficient_qa_payload(
                ctx["request_id"],
                ctx["qa_mode"],
                _MSG_NO_VALID_IMAGES,
                ctx["model_version"],
                ctx["adapter_sha"],
                timings,
            )
        return _infer_and_finalize(runtime, images, evidence, citation_meta, timings=timings, **ctx)


def _resolve_qa_candidates(
    db: Session, store: ObjectStore, qdrant: QdrantStore, runtime: RuntimeProtocol, **kw: Any
) -> tuple[list[Asset], str, dict[str, float], dict[str, dict[str, Any]]]:
    ws = kw["workspace_id"]
    if refs := kw.get("evidence_refs"):
        assets = _resolve_explicit_assets(db, ws, [str(r["asset_id"]) for r in refs if r.get("asset_id")])
        hit_meta: dict[str, dict[str, Any]] = {}
        for ref in refs:
            if (aid := str(ref.get("asset_id") or "")) and aid not in hit_meta:
                hit_meta[aid] = dict(ref)
        return assets, "QA-S", {}, hit_meta
    if asset_ids := kw.get("asset_ids"):
        return _resolve_explicit_assets(db, ws, asset_ids), "QA-S", {}, {}
    t_ret0 = time.perf_counter()
    resolved_assets, signals, hit_meta = _retrieve_workspace_assets(db, store, qdrant, runtime, **kw)
    kw["timings"].retrieval_ms = (time.perf_counter() - t_ret0) * 1000.0
    return resolved_assets, "QA-C0", signals, hit_meta


def _make_qa_ctx(
    request_id: str,
    qa_mode: str,
    question_vi: str,
    need_selective: bool,
    signals: dict[str, float],
    hit_meta: dict[str, dict[str, Any]],
    model_ver: str,
    adapter_sha: str | None,
) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "qa_mode": qa_mode,
        "question_vi": question_vi,
        "need_selective": need_selective,
        "retrieval_signals": signals,
        "hit_meta": hit_meta,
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
    resolved_assets, qa_mode, signals, hit_meta = _resolve_qa_candidates(db, store, qdrant, runtime, **cand_kw)
    if not resolved_assets:
        return build_insufficient_qa_payload(request_id, qa_mode, _MSG_NO_MEDIA, model_ver, adapter_sha, timings)
    need_sel = sel_cfg.enabled and qa_mode == "QA-C0"
    ctx = _make_qa_ctx(request_id, qa_mode, cand_kw["question_vi"], need_sel, signals, hit_meta, model_ver, adapter_sha)
    return _run_qa_inference_stage(db, store, runtime, resolved_assets, ctx, timings)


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
