"""Canonical CLAP (512-d), ASR-BM25, and multi-scale video moment branches for search."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from apps.api.db import Artifact, Asset, Segment
from apps.api.services.search_pipeline.moment_localization import (
    MomentUnavailable,
    VideoTimeline,
    fetch_candidate_video_frames,
    format_canonical_moment,
    maybe_rerank_moments,
)
from apps.api.services.search_pipeline.provenance import filter_authorized_hits_by_vector, live_segments
from apps.api.storage import ObjectStore, QdrantStore
from src.vietmedia.perception.audio_clap import CLAP_EMBEDDING_DIM, translate_acoustic_query_vi_to_en
from src.vietmedia.retrieval import (
    CANONICAL_MOMENT_CONFIG,
    TemporalProposal,
    VietnameseBM25Index,
    retrieve_multiscale_moments,
)
from src.vietmedia.serving.runtime import RuntimeProtocol

logger = logging.getLogger(__name__)
MAX_CANDIDATE_VIDEOS = 5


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
    auth_hits = filter_authorized_hits_by_vector(db, hits, workspace_id, gen, QdrantStore.VECTOR_NAME_AUDIO)
    return auth_hits, False, None, query_en


def _query_asr_rows(db: Session, workspace_id: str, generation: str, target_kind: str | None) -> list[Any]:
    stmt = (
        live_segments(workspace_id, generation)
        .add_columns(Artifact.text_content)
        .join(Artifact, Artifact.segment_id == Segment.id)
        .where(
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


@dataclass
class MomentResult:
    moments: list[dict[str, Any]] = field(default_factory=list)
    reason: str | None = None
    rerank_ms: float = 0.0


def _moments_for_video(
    video: VideoTimeline,
    aux: tuple[list[str] | None, list[str] | None, list[str] | None],
    per_video_k: int,
    rk_ctx: tuple[ObjectStore | None, Any, str, bool],
    result: MomentResult,
) -> list[dict[str, Any]]:
    pts, sc_arr = [r[0] for r in video.rows], np.array([r[1] for r in video.rows], dtype=np.float32)
    cfg = CANONICAL_MOMENT_CONFIG
    props, _raw, _h = retrieve_multiscale_moments(
        video_id=video.version.asset_id,
        duration_ms=video.duration_ms,
        global_score=float(sc_arr.mean()),
        frame_scores=sc_arr,
        frame_pts_ms=pts,
        mode="V2",
        top_k=cfg.rerank_top_n if rk_ctx[3] else per_video_k,
        scales_ms=cfg.scales_ms,
        pool_method=cfg.pool_method,
        contrast_beta=cfg.contrast_beta,
        smooth_kernel=cfg.smooth_kernel,
        ocr_ranked_ids=aux[0],
        asr_ranked_ids=aux[1],
        clap_ranked_ids=aux[2],
    )
    reranked = False
    if rk_ctx[3]:
        started = time.perf_counter()
        try:
            props, reranked = maybe_rerank_moments(rk_ctx[0], rk_ctx[1], rk_ctx[2], video, props)
        finally:
            result.rerank_ms += (time.perf_counter() - started) * 1000
    # Refinement can map different windows to the same evidence interval.
    unique: dict[tuple[int, int], TemporalProposal] = {}
    for proposal in props:
        unique.setdefault((proposal.start_ms, proposal.end_ms), proposal)
    return [format_canonical_moment(video, p, reranked=reranked) for p in list(unique.values())[:per_video_k]]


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
) -> MomentResult:
    """Only complete, version-pinned timelines participate in the global ranking."""
    aux, rk_ctx = (ocr_ranked_ids, asr_ranked_ids, clap_ranked_ids), (store, runtime, query_vi, rerank_moments)
    result = MomentResult()
    for aid in _candidate_video_ids(dense_hits):
        try:
            video = fetch_candidate_video_frames(
                db, qdrant, workspace_id=workspace_id, generation=generation, asset_id=aid, query_vector=query_vector
            )
            result.moments.extend(_moments_for_video(video, aux, min(3, top_k), rk_ctx, result))
        except MomentUnavailable as exc:
            result.reason = result.reason or str(exc)
    result.moments.sort(key=lambda m: -float(m["score"]))
    result.moments = result.moments[:top_k]
    return result
