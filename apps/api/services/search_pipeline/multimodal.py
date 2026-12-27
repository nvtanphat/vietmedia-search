"""Canonical CLAP (512-d), ASR-BM25, and multi-scale video moment branches for search."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import Artifact, Asset, AssetVersion, EmbeddingRef, Segment
from apps.api.storage import QdrantStore
from src.vietmedia.perception.audio_clap import CLAP_EMBEDDING_DIM, translate_acoustic_query_vi_to_en
from src.vietmedia.retrieval import (
    VietnameseBM25Index,
    retrieve_multiscale_moments,
)
from src.vietmedia.serving.runtime import RuntimeProtocol

logger = logging.getLogger(__name__)
WINNING_MOMENT_SCALES_MS: tuple[int, ...] = (16000, 32000, 48000)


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


def _pick_closest_seg_id(pts_rows: list[tuple[int, float, str]], center_ms: int) -> str:
    return min(pts_rows, key=lambda r: abs(r[0] - center_ms))[2]


def _video_shot_rows(db: Session, asset_id: str, generation: str) -> tuple[int, list[tuple[int, int]], dict[str, int]]:
    ver = db.scalar(
        select(AssetVersion).where(AssetVersion.asset_id == asset_id).order_by(AssetVersion.created_at.desc())
    )
    dur_ms = int(ver.duration_ms or 0) if ver is not None else 0
    if ver is None:
        return dur_ms, [], {}
    shots = list(
        db.scalars(
            select(Segment)
            .where(Segment.asset_version_id == ver.id, Segment.generation == generation, Segment.kind == "shot")
            .order_by(Segment.start_ms.asc().nulls_first())
        )
    )
    spans = [(int(s.start_ms or 0), int(s.end_ms or dur_ms or 1)) for s in shots]
    id_map = {s.id: i for i, s in enumerate(shots)}
    return dur_ms, spans, id_map


def _format_moment(asset_id: str, rows: list[tuple[int, float, str]], prop: Any) -> dict[str, Any]:
    return {
        "asset_id": asset_id,
        "segment_id": _pick_closest_seg_id(rows, (prop.start_ms + prop.end_ms) // 2),
        "start_ms": int(prop.start_ms),
        "end_ms": int(prop.end_ms),
        "score": round(float(prop.score), 6),
        "modality": prop.modality,
    }


def _moments_for_video(
    db: Session,
    asset_id: str,
    rows: list[tuple[int, float, str]],
    gen: str,
    aux: tuple[list[str] | None, list[str] | None, list[str] | None],
    per_video_k: int,
) -> list[dict[str, Any]]:
    rows.sort(key=lambda r: r[0])
    pts, sc_arr = [r[0] for r in rows], np.array([r[1] for r in rows], dtype=np.float32)
    dur_ms, shot_spans, _id_map = _video_shot_rows(db, asset_id, gen)
    props, _raw, _h = retrieve_multiscale_moments(
        video_id=asset_id,
        duration_ms=max(dur_ms, pts[-1] + 1000),
        global_score=float(sc_arr.mean()),
        frame_scores=sc_arr,
        frame_pts_ms=pts,
        mode="V2",
        top_k=per_video_k,
        scales_ms=WINNING_MOMENT_SCALES_MS,
        pool_method="max",
        contrast_beta=0.5,
        shot_spans_ms=shot_spans or None,
        shot_scores=None,
        ocr_ranked_ids=aux[0],
        asr_ranked_ids=aux[1],
        clap_ranked_ids=aux[2],
    )
    return [_format_moment(asset_id, rows, p) for p in props]


def localize_video_moments(
    db: Session,
    *,
    generation: str,
    dense_hits: list[dict[str, Any]],
    ocr_ranked_ids: list[str] | None = None,
    asr_ranked_ids: list[str] | None = None,
    clap_ranked_ids: list[str] | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Run canonical multi-scale temporal moment retrieval (16/32/48s, max, beta=0.5, Soft-NMS)."""
    grouped = _collect_video_keyframe_scores(db, dense_hits, generation)
    aux = (ocr_ranked_ids, asr_ranked_ids, clap_ranked_ids)
    moments = [
        m for aid, rows in grouped.items() for m in _moments_for_video(db, aid, rows, generation, aux, min(3, top_k))
    ]
    moments.sort(key=lambda m: -float(m["score"]))
    return moments[:top_k]
