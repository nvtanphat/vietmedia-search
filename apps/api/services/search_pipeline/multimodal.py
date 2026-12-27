"""Canonical CLAP (512-d), ASR-BM25, and multi-scale video moment branches for search."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import Artifact, Asset, AssetVersion, EmbeddingRef, Segment
from apps.api.services.search_pipeline.moment_localization import (
    fetch_candidate_video_frames,
    format_canonical_moment,
    maybe_rerank_moments,
)
from apps.api.storage import ObjectStore, QdrantStore
from src.vietmedia.perception.audio_clap import CLAP_EMBEDDING_DIM, translate_acoustic_query_vi_to_en
from src.vietmedia.retrieval import (
    CANONICAL_MOMENT_CONFIG,
    VietnameseBM25Index,
    retrieve_multiscale_moments,
)
from src.vietmedia.serving.runtime import RuntimeProtocol

logger = logging.getLogger(__name__)
MAX_CANDIDATE_VIDEOS = 5


def filter_authorized_hits_by_vector(
    db: Session, hits: list[dict[str, Any]], gen: str, vector_name: str
) -> list[dict[str, Any]]:
    """Keep only Qdrant hits matching PostgreSQL EmbeddingRef for the exact vector space and generation."""
    hit_seg_ids = {h["payload"]["segment_id"] for h in hits if h.get("payload", {}).get("segment_id")}
    if not hit_seg_ids:
        return []
    rows = db.execute(
        select(EmbeddingRef.segment_id, EmbeddingRef.point_id).where(
            EmbeddingRef.segment_id.in_(hit_seg_ids),
            EmbeddingRef.generation == gen,
            EmbeddingRef.vector_name == vector_name,
        )
    ).all()
    auth = {sid: pid for sid, pid in rows}
    return [
        h for h in hits if (sid := h.get("payload", {}).get("segment_id")) in auth and h.get("point_id") == auth[sid]
    ]


def _clap_enabled(runtime: Any) -> bool:
    rp = getattr(runtime, "runtime_policy", None)
    fe = getattr(rp, "feature_extraction", None) if rp is not None else None
    return bool(fe is not None and getattr(fe, "audio_clap_enabled", False))


def run_clap_audio_branch(
    db: Session,
    qdrant: QdrantStore,
    runtime: RuntimeProtocol,
    *,
    workspace_id: str,
    query_vi: str,
    target_kind: str | None,
    limit: int,
) -> tuple[list[dict[str, Any]], bool, str | None, str]:
    """Query separate 512-d LAION-CLAP collection using offline VI->EN acoustic mapping."""
    if not query_vi.strip() or not _clap_enabled(runtime) or not hasattr(runtime, "encode_audio_query_text"):
        return [], False, None, ""
    gen = runtime.active_generation
    query_en = translate_acoustic_query_vi_to_en(query_vi)
    try:
        qvec = np.asarray(runtime.encode_audio_query_text(query_en), dtype=np.float32)
        hits = qdrant.search_vectors(
            generation=gen,
            workspace_id=workspace_id,
            query_vector=qvec,
            embedding_dim=CLAP_EMBEDDING_DIM,
            limit=limit,
            target_kind=target_kind,
            vector_name=QdrantStore.VECTOR_NAME_AUDIO,
        )
    except Exception as exc:
        logger.warning("clap_search_failed workspace=%s gen=%s err=%s", workspace_id, gen, exc)
        return [], True, "clap_unavailable", query_en
    auth_hits = filter_authorized_hits_by_vector(db, hits, gen, QdrantStore.VECTOR_NAME_AUDIO)
    return auth_hits, False, None, query_en


def _query_asr_rows(db: Session, workspace_id: str, generation: str, target_kind: str | None) -> list[Any]:
    stmt = (
        select(Asset, Segment, Artifact.text_content)
        .join(AssetVersion, AssetVersion.asset_id == Asset.id)
        .join(Segment, Segment.asset_version_id == AssetVersion.id)
        .join(Artifact, Artifact.segment_id == Segment.id)
        .where(
            Asset.workspace_id == workspace_id,
            Asset.deleted_at.is_(None),
            Asset.status == "READY",
            Segment.generation == generation,
            Artifact.modality.in_(("asr", "transcript")),
            Artifact.text_content.is_not(None),
        )
    )
    if target_kind in ("image", "video", "audio"):
        stmt = stmt.where(Asset.kind == target_kind)
    return list(db.execute(stmt).all())


def run_asr_lexical_branch(
    db: Session, *, workspace_id: str, generation: str, query_vi: str, target_kind: str | None, top_k: int
) -> tuple[list[tuple[str, float]], dict[str, str], dict[str, dict[str, str]]]:
    """Run Vietnamese BM25 strictly over ASR/transcript artifacts in the active generation."""
    if not query_vi.strip():
        return [], {}, {}
    doc_ids, texts, seg_to_asset, meta = [], [], {}, {}
    for asset, seg, txt in _query_asr_rows(db, workspace_id, generation, target_kind):
        if clean := str(txt or "").strip():
            doc_ids.append(seg.id)
            texts.append(clean)
            seg_to_asset[seg.id] = asset.id
            meta[seg.id] = {"matched_modality": "asr", "snippet": clean[:240]}
    ranked = VietnameseBM25Index(doc_ids, texts).search(query_vi, top_k=min(100, max(top_k * 5, 20))) if doc_ids else []
    return ranked, seg_to_asset, meta


def _temporal_segs_by_id(db: Session, seg_ids: list[str], generation: str) -> dict[str, Segment]:
    rows = db.scalars(select(Segment).where(Segment.id.in_(seg_ids), Segment.generation == generation))
    return {s.id: s for s in rows if s.kind in ("keyframe", "shot") and s.start_ms is not None}


def _collect_video_keyframe_scores(
    db: Session, dense_hits: list[dict[str, Any]], generation: str
) -> dict[str, list[tuple[int, float, str]]]:
    by_vid: dict[str, list[tuple[int, float, str]]] = defaultdict(list)
    vid_hits = [
        (h["payload"], float(h["score"]))
        for h in dense_hits
        if (pl := h.get("payload")) and pl.get("kind") == "video" and pl.get("segment_id")
    ]
    if not vid_hits:
        return by_vid
    segs = _temporal_segs_by_id(db, [str(pl["segment_id"]) for pl, _ in vid_hits], generation)
    for pl, sc in vid_hits:
        seg = segs.get(str(pl["segment_id"]))
        if seg is not None and seg.start_ms is not None:
            by_vid[str(pl["asset_id"])].append((int(seg.start_ms), sc, seg.id))
    return by_vid


def _candidate_video_ids(dense_hits: list[dict[str, Any]], cap: int = MAX_CANDIDATE_VIDEOS) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for h in dense_hits:
        pl = h.get("payload") or {}
        aid = str(pl.get("asset_id") or "")
        if pl.get("kind") == "video" and aid and aid not in seen:
            ordered.append(aid)
            seen.add(aid)
            if len(ordered) >= cap:
                break
    return ordered


def _moments_for_video(
    db: Session,
    asset_id: str,
    rows: list[tuple[int, float, str]],
    meta: tuple[str | None, str | None, int, str],
    aux: tuple[list[str] | None, list[str] | None, list[str] | None],
    per_video_k: int,
    rk_ctx: tuple[ObjectStore | None, Any, str, bool] = (None, None, "", False),
) -> list[dict[str, Any]]:
    ver_id, glob_seg_id, dur_ms, gen = meta
    rows.sort(key=lambda r: r[0])
    pts, sc_arr = [r[0] for r in rows], np.array([r[1] for r in rows], dtype=np.float32)
    real_dur, cfg = max(dur_ms, pts[-1] + 1), CANONICAL_MOMENT_CONFIG
    props, _raw, _h = retrieve_multiscale_moments(
        video_id=asset_id,
        duration_ms=real_dur,
        global_score=float(sc_arr.mean()),
        frame_scores=sc_arr,
        frame_pts_ms=pts,
        mode="V2",
        top_k=max(per_video_k, cfg.rerank_top_n if rk_ctx[3] else per_video_k),
        scales_ms=cfg.scales_ms,
        pool_method=cfg.pool_method,
        contrast_beta=cfg.contrast_beta,
        smooth_kernel=cfg.smooth_kernel,
        shot_spans_ms=None,
        shot_scores=None,
        ocr_ranked_ids=aux[0],
        asr_ranked_ids=aux[1],
        clap_ranked_ids=aux[2],
    )
    props, reranked = (
        maybe_rerank_moments(db, rk_ctx[0], rk_ctx[1], rk_ctx[2], asset_id, ver_id, props)
        if rk_ctx[3]
        else (props, False)
    )
    return [
        format_canonical_moment(asset_id, ver_id, glob_seg_id, rows, gen, real_dur, p, reranked=reranked)
        for p in props[:per_video_k]
    ]


def localize_video_moments(
    db: Session,
    *,
    generation: str,
    dense_hits: list[dict[str, Any]],
    qdrant: QdrantStore | None = None,
    workspace_id: str | None = None,
    query_vector: np.ndarray | None = None,
    ocr_ranked_ids: list[str] | None = None,
    asr_ranked_ids: list[str] | None = None,
    clap_ranked_ids: list[str] | None = None,
    top_k: int = 5,
    store: ObjectStore | None = None,
    runtime: Any = None,
    query_vi: str = "",
    rerank_moments: bool = False,
) -> list[dict[str, Any]]:
    """Canonical coarse-to-fine temporal moment retrieval (full PTS, noshot 16/32/48s, max, b=0.5, sm=5)."""
    fallback = _collect_video_keyframe_scores(db, dense_hits, generation)
    cand_vids = _candidate_video_ids(dense_hits) or list(fallback.keys())[:MAX_CANDIDATE_VIDEOS]
    aux, rk_ctx = (ocr_ranked_ids, asr_ranked_ids, clap_ranked_ids), (store, runtime, query_vi, rerank_moments)
    moments: list[dict[str, Any]] = []
    for aid in cand_vids:
        rows, ver_id, glob_id, dur_ms = fetch_candidate_video_frames(
            db, qdrant, workspace_id=workspace_id, generation=generation, asset_id=aid, query_vector=query_vector
        )
        if use_rows := (rows or fallback.get(aid, [])):
            moments.extend(
                _moments_for_video(db, aid, use_rows, (ver_id, glob_id, dur_ms, generation), aux, min(3, top_k), rk_ctx)
            )
    moments.sort(key=lambda m: -float(m["score"]))
    return moments[:top_k]
