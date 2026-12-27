"""Hybrid retrieval orchestrator reusing VietnameseBM25Index, RRF, and winning-segment dedup."""

from __future__ import annotations

import base64
import io
import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import EmbeddingRef
from apps.api.services.search_lexical import build_search_response, fuse_rankings
from apps.api.services.search_pipeline.hydration import hydrate_search_results, record_search_run
from apps.api.services.search_pipeline.query_branches import run_search_branches, run_union_candidate_branches
from apps.api.storage import ObjectStore, QdrantStore
from src.vietmedia.config import RetrievalPolicyConfig
from src.vietmedia.perception import crop_normalized_bbox
from src.vietmedia.retrieval import compose_multimodal_query_vector, route_query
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
    hit_seg_ids = {h["payload"]["segment_id"] for h in dense_hits if h.get("payload", {}).get("segment_id")}
    if not hit_seg_ids:
        return []
    rows = db.execute(
        select(EmbeddingRef.segment_id, EmbeddingRef.point_id).where(
            EmbeddingRef.segment_id.in_(hit_seg_ids),
            EmbeddingRef.generation == gen,
            EmbeddingRef.vector_name == QdrantStore.VECTOR_NAME,
        )
    ).all()
    auth = {sid: pid for sid, pid in rows}
    return [
        h
        for h in dense_hits
        if (sid := h.get("payload", {}).get("segment_id")) in auth and h.get("point_id") == auth[sid]
    ]


def _encode_query_vector(rt: RuntimeProtocol, sq: _SearchQuery) -> tuple[np.ndarray, bool]:
    if not sq.query_image_b64:
        return rt.encode_query_text(sq.query_vi)
    from PIL import Image

    pil_img = Image.open(io.BytesIO(base64.b64decode(sq.query_image_b64.encode("ascii")))).convert("RGB")
    if sq.query_bbox is not None and len(sq.query_bbox) == 4:
        pil_img = crop_normalized_bbox(pil_img, sq.query_bbox)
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


def _execute_query_obj(
    db: Session, store: ObjectStore, qdrant: QdrantStore, rt: RuntimeProtocol, sq: _SearchQuery
) -> dict[str, Any]:
    t0, gen = time.perf_counter(), rt.active_generation
    ret_cfg = rt.runtime_policy.retrieval if rt.runtime_policy is not None else RetrievalPolicyConfig()
    bm25_cap = max(ret_cfg.bm25_top_k, sq.top_k * 5) if rt.runtime_policy is None else ret_cfg.bm25_top_k
    routed, t_ret0 = route_query(sq.query_vi, has_query_image=bool(sq.query_image_b64)), time.perf_counter()
    b = run_search_branches(db, qdrant, rt, sq, gen, bm25_cap, _search_dense_authorized)
    fused = fuse_rankings(b.dense_hits, b.bm25_ranked, b.seg_to_asset, b.lex_meta, rrf_k=ret_cfg.rrf_k, top_k=sq.top_k)
    res = hydrate_search_results(db, store, fused, workspace_id=sq.workspace_id, generation=gen)
    ret_ms, tot_ms = (time.perf_counter() - t_ret0) * 1000.0, (time.perf_counter() - t0) * 1000.0
    run = record_search_run(
        db, sq.workspace_id, gen, sq.query_vi or "image_query", rt.lock_spec.config_hash(), res, tot_ms, b.cache_hit
    )
    return build_search_response(
        run.id,
        gen,
        routed,
        b.degraded,
        b.degraded_reason,
        b.lexical_sources,
        res,
        b.dense_hits,
        b.bm25_ranked,
        tot_ms,
        ret_ms,
    )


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
        route_query(query_vi),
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
