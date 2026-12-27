"""Hybrid retrieval orchestrator reusing VietnameseBM25Index, RRF, and winning-segment dedup."""

from __future__ import annotations

import base64
import io
import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from apps.api.services.search_lexical import build_search_response, fuse_rankings
from apps.api.services.search_pipeline.hydration import hydrate_search_results, record_search_run
from apps.api.services.search_pipeline.multimodal import (
    filter_authorized_hits_by_vector,
    localize_video_moments,
    run_asr_lexical_branch,
    run_clap_audio_branch,
)
from apps.api.services.search_pipeline.query_branches import run_search_branches, run_union_candidate_branches
from apps.api.storage import ObjectStore, QdrantStore
from src.vietmedia.config import RetrievalPolicyConfig
from src.vietmedia.perception import crop_normalized_bbox
from src.vietmedia.retrieval import compose_multimodal_query_vector, route_multimodal_query
from src.vietmedia.serving.runtime import RuntimeProtocol

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _SearchQuery:
    workspace_id: str
    query_vi: str
    target_kind: str | None
    top_k: int
    mode: str
    lexical_only_ocr: bool
    query_image_b64: str | None = None
    query_bbox: list[float] | None = None
    image_weight: float = 0.65


def _filter_authorized_dense_hits(db: Session, dense_hits: list[dict[str, Any]], gen: str) -> list[dict[str, Any]]:
    return filter_authorized_hits_by_vector(db, dense_hits, gen, QdrantStore.VECTOR_NAME)


def _decode_and_crop_query_image(sq: _SearchQuery) -> Any:
    from PIL import Image

    try:
        raw = base64.b64decode((sq.query_image_b64 or "").encode("ascii"), validate=True)
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise ValueError("invalid_query_image") from exc
    bbox = sq.query_bbox
    if bbox is not None and len(bbox) == 4:
        if any(v < 0.0 or v > 1.0 for v in bbox) or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            raise ValueError("invalid_query_bbox")
        pil_img = crop_normalized_bbox(pil_img, bbox)
    return pil_img


def _encode_query_vector(rt: RuntimeProtocol, sq: _SearchQuery) -> tuple[np.ndarray, bool]:
    if not sq.query_image_b64:
        return rt.encode_query_text(sq.query_vi)
    pil_img = _decode_and_crop_query_image(sq)
    img_vec = np.asarray(rt.encode_pil_images([pil_img])[0], dtype=np.float32)  # type: ignore[attr-defined]
    if not sq.query_vi.strip():
        return compose_multimodal_query_vector(img_vec, None), False
    txt_vec, cache_hit = rt.encode_query_text(sq.query_vi)
    return compose_multimodal_query_vector(
        img_vec, txt_vec, image_weight=sq.image_weight, text_weight=1.0 - sq.image_weight
    ), cache_hit


def _search_dense_authorized(
    db: Session, qdrant: QdrantStore, rt: RuntimeProtocol, sq: _SearchQuery, limit: int
) -> tuple[list[dict[str, Any]], bool, bool, str | None]:
    gen = rt.active_generation
    qvec, cache_hit = _encode_query_vector(rt, sq)
    try:
        hits = qdrant.search_vectors(
            generation=gen,
            workspace_id=sq.workspace_id,
            query_vector=qvec,
            embedding_dim=rt.embedding_dim,
            limit=limit,
            target_kind=sq.target_kind,
        )
    except Exception as exc:
        logger.warning("qdrant_search_failed workspace=%s gen=%s err=%s", sq.workspace_id, gen, exc)
        return [], cache_hit, True, "qdrant_unavailable"
    return _filter_authorized_dense_hits(db, hits, gen), cache_hit, False, None


def compute_visual_retrieval_signals(
    db: Session,
    qdrant: QdrantStore,
    runtime: RuntimeProtocol,
    *,
    workspace_id: str,
    query_vi: str,
    target_kind: str | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    """Compute real SigLIP-2 top1_visual and visual_margin for selective answering when mode='bm25'."""
    sq = _SearchQuery(workspace_id, query_vi, target_kind, limit, "dense", False)
    hits, _cache, degraded, reason = _search_dense_authorized(db, qdrant, runtime, sq, limit=limit)
    top1 = round(float(hits[0]["score"]), 4) if hits else 0.0
    margin = round(float(hits[0]["score"]) - float(hits[1]["score"]), 4) if len(hits) > 1 else 0.0
    return {
        "top1_visual": top1,
        "visual_margin": margin,
        "visual_signal_available": not degraded and bool(hits),
        "degraded_reason": reason,
    }


def _run_multimodal_extras(
    db: Session, qdrant: QdrantStore, rt: RuntimeProtocol, sq: _SearchQuery, plan: Any, gen: str
) -> tuple[list[dict[str, Any]], bool, str | None, list[tuple[str, float]], dict[str, str], dict[str, dict[str, str]]]:
    clap_h, clap_deg, clap_r, _qe = (
        run_clap_audio_branch(
            db,
            qdrant,
            rt,
            workspace_id=sq.workspace_id,
            query_vi=sq.query_vi,
            target_kind=sq.target_kind,
            limit=min(100, sq.top_k * 5),
        )
        if ("audio_clap" in plan.branches and sq.mode in ("dense", "hybrid"))
        else ([], False, None, "")
    )
    asr_r, asr_s2a, asr_m = (
        run_asr_lexical_branch(
            db,
            workspace_id=sq.workspace_id,
            generation=gen,
            query_vi=sq.query_vi,
            target_kind=sq.target_kind,
            top_k=sq.top_k,
        )
        if ("asr_bm25" in plan.branches and sq.mode in ("bm25", "hybrid"))
        else ([], {}, {})
    )
    return clap_h, clap_deg, clap_r, asr_r, asr_s2a, asr_m


def _maybe_localize_moments(
    db: Session,
    gen: str,
    plan: Any,
    sq: _SearchQuery,
    dense_hits: list[dict[str, Any]],
    bm25_ranked: list[tuple[str, float]],
    asr_r: list[tuple[str, float]],
    clap_h: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if plan.intent != "video_moment" and sq.target_kind != "video":
        return []
    clap_ids = [str(h["payload"].get("segment_id")) for h in clap_h if h.get("payload", {}).get("segment_id")] or None
    return localize_video_moments(
        db,
        generation=gen,
        dense_hits=dense_hits,
        ocr_ranked_ids=[s for s, _ in bm25_ranked] or None,
        asr_ranked_ids=[s for s, _ in asr_r] or None,
        clap_ranked_ids=clap_ids,
        top_k=min(5, sq.top_k),
    )


def _resolve_search_cfg_and_plan(rt: RuntimeProtocol, sq: _SearchQuery) -> tuple[RetrievalPolicyConfig, int, Any]:
    ret_cfg = rt.runtime_policy.retrieval if rt.runtime_policy is not None else RetrievalPolicyConfig()
    bm25_cap = max(ret_cfg.bm25_top_k, sq.top_k * 5) if rt.runtime_policy is None else ret_cfg.bm25_top_k
    plan = route_multimodal_query(sq.query_vi, has_query_image=bool(sq.query_image_b64), target_kind=sq.target_kind)
    return ret_cfg, bm25_cap, plan


def _run_fusion_and_moments(
    db: Session,
    gen: str,
    plan: Any,
    sq: _SearchQuery,
    ret_cfg: RetrievalPolicyConfig,
    b: Any,
    clap_h: list[dict[str, Any]],
    asr_r: list[tuple[str, float]],
    asr_s2a: dict[str, str],
    asr_m: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fused = fuse_rankings(
        b.dense_hits,
        b.bm25_ranked,
        {**b.seg_to_asset, **asr_s2a},
        {**b.lex_meta, **asr_m},
        rrf_k=ret_cfg.rrf_k,
        top_k=sq.top_k,
        clap_hits=clap_h,
        asr_ranked=asr_r,
        branch_weights=plan.branch_weights,
    )
    return fused, _maybe_localize_moments(db, gen, plan, sq, b.dense_hits, b.bm25_ranked, asr_r, clap_h)


def _execute_query_obj(
    db: Session, store: ObjectStore, qdrant: QdrantStore, rt: RuntimeProtocol, sq: _SearchQuery
) -> dict[str, Any]:
    t0, gen = time.perf_counter(), rt.active_generation
    ret_cfg, bm25_cap, plan = _resolve_search_cfg_and_plan(rt, sq)
    t_ret0 = time.perf_counter()
    b = run_search_branches(db, qdrant, rt, sq, gen, bm25_cap, _search_dense_authorized)
    clap_h, clap_deg, clap_r, asr_r, asr_s2a, asr_m = _run_multimodal_extras(db, qdrant, rt, sq, plan, gen)
    fused, moments = _run_fusion_and_moments(db, gen, plan, sq, ret_cfg, b, clap_h, asr_r, asr_s2a, asr_m)
    merged_src = set(b.lexical_sources) | ({"asr"} if asr_r else set())
    res = hydrate_search_results(db, store, fused, workspace_id=sq.workspace_id, generation=gen)
    ret_ms, tot_ms = (time.perf_counter() - t_ret0) * 1000.0, (time.perf_counter() - t0) * 1000.0
    run = record_search_run(
        db, sq.workspace_id, gen, sq.query_vi or "image_query", rt.lock_spec.config_hash(), res, tot_ms, b.cache_hit
    )
    out = build_search_response(
        run.id,
        gen,
        plan.intent,
        b.degraded or clap_deg,
        b.degraded_reason or clap_r,
        merged_src,
        res,
        b.dense_hits,
        b.bm25_ranked,
        tot_ms,
        ret_ms,
    )
    out["moments"] = moments
    return out


def execute_union_search(
    db: Session,
    store: ObjectStore,
    qdrant: QdrantStore,
    runtime: RuntimeProtocol,
    *,
    workspace_id: str,
    query_vi: str,
    bm25_top_k: int = 15,
    siglip_top_k: int = 5,
    lexical_only_ocr: bool = False,
) -> dict[str, Any]:
    """Build exact BM25(bm25_top_k) union SigLIP-2(siglip_top_k) pool for unified RAG parity."""
    t0, gen = time.perf_counter(), runtime.active_generation
    sq = _SearchQuery(workspace_id, query_vi, None, bm25_top_k + siglip_top_k, "hybrid", lexical_only_ocr)
    pool, b = run_union_candidate_branches(
        db, qdrant, runtime, sq, gen, bm25_top_k, siglip_top_k, _search_dense_authorized
    )
    res = hydrate_search_results(db, store, pool, workspace_id=workspace_id, generation=gen)
    ms = (time.perf_counter() - t0) * 1000.0
    run = record_search_run(db, workspace_id, gen, query_vi, runtime.lock_spec.config_hash(), res, ms, b.cache_hit)
    return build_search_response(
        run.id,
        gen,
        route_multimodal_query(query_vi).intent,
        b.degraded,
        b.degraded_reason,
        b.lexical_sources,
        res,
        b.dense_hits,
        b.bm25_ranked,
        ms,
        ms,
    )


def execute_search(
    db: Session,
    store: ObjectStore,
    qdrant: QdrantStore,
    runtime: RuntimeProtocol,
    *,
    workspace_id: str,
    query_vi: str,
    query_image_b64: str | None = None,
    query_bbox: list[float] | None = None,
    image_weight: float = 0.65,
    target_kind: str | None = None,
    top_k: int = 10,
    mode: str = "hybrid",
    lexical_only_ocr: bool = False,
) -> dict[str, Any]:
    """Run tenant-isolated hybrid (dense Qdrant + Vietnamese BM25 + optional I2I/region) search."""
    sq = _SearchQuery(
        workspace_id, query_vi, target_kind, top_k, mode, lexical_only_ocr, query_image_b64, query_bbox, image_weight
    )
    return _execute_query_obj(db, store, qdrant, runtime, sq)
