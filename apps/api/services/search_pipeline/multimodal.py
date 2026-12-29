"""Canonical CLAP (512-d), ASR-BM25, and multi-scale video moment branches for search."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sqlalchemy import select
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
    TemporalEvidenceSpan,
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


def _add_video_id(aid: str, seen: set[str], ordered: list[str], cap: int) -> None:
    if aid and aid not in seen and len(ordered) < cap:
        seen.add(aid)
        ordered.append(aid)


def _video_ids_from_hits(hits: list[dict[str, Any]] | None) -> list[str]:
    out: list[str] = []
    for h in hits or ():
        pl = h.get("payload") or {}
        if pl.get("kind") == "video" and (aid := str(pl.get("asset_id") or "")):
            out.append(aid)
    return out


def _candidate_video_ids(
    dense_hits: list[dict[str, Any]],
    clap_hits: list[dict[str, Any]] | None = None,
    aux_asset_ids: list[str] | None = None,
    cap: int = MAX_CANDIDATE_VIDEOS,
) -> list[str]:
    """Interleave visual, audio, and lexical video candidates so audio-only hits are not starved."""
    sources = [_video_ids_from_hits(dense_hits), _video_ids_from_hits(clap_hits), list(aux_asset_ids or ())]
    ordered: list[str] = []
    seen: set[str] = set()
    max_len = max((len(src) for src in sources), default=0)
    for idx in range(max_len):
        for src in sources:
            if idx < len(src):
                _add_video_id(src[idx], seen, ordered, cap)
        if len(ordered) >= cap:
            break
    return ordered


def _valid_span(
    sid: str, s: Any, e: Any, score: float, modality: str, video_id: str, text: str = ""
) -> TemporalEvidenceSpan | None:
    if s is None or e is None:
        return None
    return TemporalEvidenceSpan(sid, int(s), max(int(s) + 1, int(e)), score, modality, video_id, text)


def _query_span_texts(db: Session, seg_ids: set[str], modality: str) -> dict[str, str]:
    mods = ("ocr",) if modality == "ocr" else ("asr", "transcript")
    q = select(Artifact.segment_id, Artifact.text_content).where(
        Artifact.segment_id.in_(seg_ids), Artifact.modality.in_(mods), Artifact.text_content.is_not(None)
    )
    return {sid: str(txt).strip()[:400] for sid, txt in db.execute(q).all() if str(txt or "").strip()}


def _query_span_rows(db: Session, ws: str, gen: str, vid: str, seg_ids: set[str], mod: str) -> list[Any]:
    stmt = (
        live_segments(ws, gen)
        .with_only_columns(Segment.id, Segment.start_ms, Segment.end_ms)
        .where(Asset.id == vid, Segment.id.in_(seg_ids))
    )
    if mod == "ocr":
        stmt = stmt.where(~((Segment.kind == "clip") & (Segment.unit_key == "global")))
    return list(db.execute(stmt).all())


def _build_spans(
    db: Session, rows: list[Any], score_map: dict[str, float], mod: str, vid: str
) -> list[TemporalEvidenceSpan]:
    texts = _query_span_texts(db, {r[0] for r in rows}, mod)
    return [
        sp
        for sid, s, e in rows
        if (sp := _valid_span(sid, s, e, score_map[sid], mod, vid, texts.get(sid, ""))) is not None
    ]


def _spans_for_video(
    db: Session, ws: str, gen: str, vid: str, ranked: list[tuple[str, float]] | None, mod: str
) -> list[TemporalEvidenceSpan]:
    score_map = {sid: float(sc) for sid, sc in (ranked or ()) if sid}
    if not (score_map and ws and gen):
        return []
    rows = _query_span_rows(db, ws, gen, vid, set(score_map), mod)
    return _build_spans(db, rows, score_map, mod, vid) if rows else []


def _clap_spans_for_video(clap_hits: list[dict[str, Any]] | None, video_id: str) -> list[TemporalEvidenceSpan]:
    out: list[TemporalEvidenceSpan] = []
    for h in clap_hits or ():
        pl = h.get("payload") or {}
        if str(pl.get("asset_id") or "") != video_id:
            continue
        s, e, sid = pl.get("start_ms"), pl.get("end_ms"), str(pl.get("segment_id") or "")
        if sid and s is not None and e is not None:
            out.append(TemporalEvidenceSpan(sid, int(s), max(int(s) + 1, int(e)), float(h["score"]), "clap", video_id))
    return out


def _video_aux_spans(
    db: Session,
    workspace_id: str,
    generation: str,
    video_id: str,
    ocr_ranked: list[tuple[str, float]] | None,
    asr_ranked: list[tuple[str, float]] | None,
    clap_hits: list[dict[str, Any]] | None,
) -> tuple[list[TemporalEvidenceSpan], list[TemporalEvidenceSpan], list[TemporalEvidenceSpan]]:
    return (
        _spans_for_video(db, workspace_id, generation, video_id, ocr_ranked, "ocr"),
        _spans_for_video(db, workspace_id, generation, video_id, asr_ranked, "asr"),
        _clap_spans_for_video(clap_hits, video_id),
    )


@dataclass
class MomentResult:
    moments: list[dict[str, Any]] = field(default_factory=list)
    reason: str | None = None
    rerank_ms: float = 0.0


def _moments_for_video(
    video: VideoTimeline,
    aux_spans: tuple[list[TemporalEvidenceSpan], list[TemporalEvidenceSpan], list[TemporalEvidenceSpan]],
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
        ocr_spans=aux_spans[0] or None,
        asr_spans=aux_spans[1] or None,
        clap_spans=aux_spans[2] or None,
    )
    reranked = False
    if rk_ctx[3]:
        started = time.perf_counter()
        try:
            props, reranked = maybe_rerank_moments(rk_ctx[0], rk_ctx[1], rk_ctx[2], video, props, aux_spans=aux_spans)
        finally:
            result.rerank_ms += (time.perf_counter() - started) * 1000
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
    ocr_ranked: list[tuple[str, float]] | None = None,
    asr_ranked: list[tuple[str, float]] | None = None,
    clap_hits: list[dict[str, Any]] | None = None,
    aux_video_ids: list[str] | None = None,
    top_k: int = 5,
    store: ObjectStore | None = None,
    runtime: Any = None,
    query_vi: str = "",
    rerank_moments: bool = False,
) -> MomentResult:
    """Only complete, version-pinned timelines participate; audio/OCR video hits are included."""
    rk_ctx = (store, runtime, query_vi, rerank_moments)
    result = MomentResult()
    for aid in _candidate_video_ids(dense_hits, clap_hits, aux_video_ids):
        try:
            video = fetch_candidate_video_frames(
                db, qdrant, workspace_id=workspace_id, generation=generation, asset_id=aid, query_vector=query_vector
            )
            aux_spans = _video_aux_spans(db, workspace_id or "", generation, aid, ocr_ranked, asr_ranked, clap_hits)
            result.moments.extend(_moments_for_video(video, aux_spans, min(3, top_k), rk_ctx, result))
        except MomentUnavailable as exc:
            result.reason = result.reason or str(exc)
    result.moments.sort(key=lambda m: -float(m["score"]))
    result.moments = result.moments[:top_k]
    return result
