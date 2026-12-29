"""Coarse-to-fine Qdrant frame fetch, canonical moment clamping, and optional 2B moment reranking."""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import Asset, AssetVersion, EmbeddingRef, Segment
from apps.api.services.qa_pipeline.media_loaders import sample_video_segment_frames
from apps.api.services.search_pipeline.provenance import live_segments, matches_point
from apps.api.storage import ObjectStore, QdrantStore
from src.vietmedia.retrieval import CANONICAL_MOMENT_CONFIG, RerankerCandidate, TemporalProposal
from src.vietmedia.retrieval.temporal_fusion import apply_moment_ranking

logger = logging.getLogger(__name__)


class MomentUnavailable(Exception):
    """A candidate cannot support full-timeline scoring."""


@dataclass(frozen=True)
class VideoTimeline:
    version: AssetVersion
    clip: Segment
    duration_ms: int
    rows: list[tuple[int, float, str]]


def _video_clip(
    db: Session, workspace_id: str, generation: str, asset_id: str
) -> tuple[Asset, AssetVersion, Segment, int]:
    stmt = live_segments(workspace_id, generation).where(
        Asset.id == asset_id, Asset.kind == "video", Segment.unit_key == "global", Segment.kind == "clip"
    )
    row = db.execute(stmt).one_or_none()
    if row is None:
        raise MomentUnavailable("moment_clip_missing")
    asset, clip = row
    ver = db.get(AssetVersion, clip.asset_version_id)
    if ver is None or clip.start_ms != 0 or not clip.end_ms or clip.end_ms <= 0:
        raise MomentUnavailable("moment_invalid_duration")
    if ver.duration_ms is not None and ver.duration_ms != clip.end_ms:
        raise MomentUnavailable("moment_invalid_duration")
    return asset, ver, clip, clip.end_ms


def _frame_refs(db: Session, clip: Segment, duration: int) -> dict[str, tuple[Segment, str]]:
    stmt = (
        select(Segment, EmbeddingRef.point_id)
        .outerjoin(
            EmbeddingRef,
            (EmbeddingRef.segment_id == Segment.id)
            & (EmbeddingRef.generation == clip.generation)
            & (EmbeddingRef.vector_name == QdrantStore.VECTOR_NAME_VISUAL),
        )
        .where(
            Segment.asset_version_id == clip.asset_version_id,
            Segment.generation == clip.generation,
            Segment.kind == "keyframe",
        )
        .order_by(Segment.start_ms)
    )
    refs = {}
    previous = -1
    for seg, pid in db.execute(stmt):
        if (
            not pid
            or seg.start_ms is None
            or seg.end_ms is None
            or not previous < seg.start_ms < seg.end_ms <= duration
        ):
            raise MomentUnavailable("moment_invalid_frame_index")
        refs[seg.id] = (seg, pid)
        previous = seg.start_ms
    if not refs:
        raise MomentUnavailable("moment_frames_missing")
    return refs


def _frame_matrix(asset: Asset, refs: dict[str, tuple[Segment, str]], points: list[dict[str, Any]]) -> np.ndarray:
    vectors = {}
    for point in points:
        sid = (point.get("payload") or {}).get("segment_id")
        if sid in refs and matches_point(point, asset, *refs[sid]):
            if sid in vectors:
                raise MomentUnavailable("moment_duplicate_frame")
            vectors[sid] = point.get("vector")
    if vectors.keys() != refs.keys():
        raise MomentUnavailable("moment_frames_incomplete")
    try:
        matrix: np.ndarray = np.asarray([vectors[sid] for sid in refs], dtype=np.float32)
        return matrix
    except (TypeError, ValueError) as exc:
        raise MomentUnavailable("moment_invalid_vector") from exc


def _score_frames(
    asset: Asset, refs: dict[str, tuple[Segment, str]], points: list[dict[str, Any]], query: np.ndarray
) -> list[tuple[int, float, str]]:
    matrix = _frame_matrix(asset, refs, points)
    q = np.asarray(query, dtype=np.float32).reshape(-1)
    if matrix.shape != (len(refs), q.size) or not np.isfinite(matrix).all() or not np.isfinite(q).all():
        raise MomentUnavailable("moment_invalid_vector")
    scores = matrix @ q
    return [
        (int(seg.start_ms), float(sc), seg.id)
        for (seg, _), sc in zip(refs.values(), scores, strict=True)
        if seg.start_ms is not None
    ]


def fetch_candidate_video_frames(
    db: Session,
    qdrant: QdrantStore | None,
    *,
    workspace_id: str | None,
    generation: str,
    asset_id: str,
    query_vector: np.ndarray | None,
) -> VideoTimeline:
    """A sparse ANN shortlist is never a substitute for the indexed sequence."""
    if not workspace_id or query_vector is None or qdrant is None:
        raise MomentUnavailable("moment_frames_unavailable")
    asset, ver, clip, duration = _video_clip(db, workspace_id, generation, asset_id)
    refs = _frame_refs(db, clip, duration)
    try:
        points = qdrant.fetch_segment_vectors(
            generation=generation,
            workspace_id=workspace_id,
            asset_id=asset_id,
            asset_version_id=ver.id,
            segment_kind="keyframe",
            vector_name=QdrantStore.VECTOR_NAME_VISUAL,
            limit=len(refs) + 1,
        )
    except Exception as exc:
        logger.warning("moment_fetch_failed asset=%s gen=%s error=%s", asset_id, generation, type(exc).__name__)
        raise MomentUnavailable("moment_fetch_failed") from exc
    return VideoTimeline(ver, clip, duration, _score_frames(asset, refs, points, query_vector))


def format_canonical_moment(video: VideoTimeline, prop: TemporalProposal, *, reranked: bool) -> dict[str, Any]:
    """Bind the requested interval to its covering clip and a real frame inside the interval."""
    center_ms = (prop.start_ms + prop.end_ms) // 2
    anchors = [r for r in video.rows if prop.start_ms <= r[0] < prop.end_ms]
    if not anchors or not 0 <= prop.start_ms < prop.end_ms <= video.duration_ms:
        raise MomentUnavailable("moment_invalid_anchor")
    return {
        "asset_id": video.version.asset_id,
        "asset_version_id": video.version.id,
        "generation": video.clip.generation,
        "segment_id": video.clip.id,
        "anchor_segment_id": min(anchors, key=lambda r: abs(r[0] - center_ms))[2],
        "start_ms": prop.start_ms,
        "end_ms": prop.end_ms,
        "score": float(prop.score),
        "modality": prop.modality,
        "reranked": reranked,
    }


def _timed_text_in_window(timed: tuple[tuple[int, int, str], ...], start_ms: int, end_ms: int) -> str:
    return " ".join(txt for cs, ce, txt in timed if cs < end_ms and ce > start_ms).strip()


def _span_text_in_window(sp: Any, start_ms: int, end_ms: int, *, require_timed_for_wider: bool) -> str:
    timed = tuple(getattr(sp, "timed_spans", ()) or ())
    if getattr(sp, "timed_spans_present", False) or timed:
        return _timed_text_in_window(timed, start_ms, end_ms)
    if require_timed_for_wider and (sp.start_ms < start_ms or sp.end_ms > end_ms):
        return ""
    overlaps = sp.start_ms < end_ms and sp.end_ms > start_ms
    return str(getattr(sp, "text", "") or "").strip() if overlaps else ""


def _overlapping_texts(
    spans: list[Any],
    asset_id: str,
    start_ms: int,
    end_ms: int,
    *,
    max_chars: int = 400,
    require_timed_for_wider: bool = False,
) -> str:
    kept: list[str] = []
    for sp in spans:
        if sp.video_id and sp.video_id != asset_id:
            continue
        txt = _span_text_in_window(sp, start_ms, end_ms, require_timed_for_wider=require_timed_for_wider)
        if txt and txt not in kept:
            kept.append(txt)
    return " | ".join(kept)[:max_chars]


def _build_proposal_candidates(
    local_path: Path,
    asset_id: str,
    props: list[TemporalProposal],
    n_frames: int,
    aux_spans: tuple[list[Any], list[Any], list[Any]] | None = None,
) -> list[RerankerCandidate]:
    ocr_sp, asr_sp, _clap_sp = aux_spans or ([], [], [])
    cands: list[RerankerCandidate] = []
    for rank, prop in enumerate(props, start=1):
        ps, pe = int(prop.start_ms), int(prop.end_ms)
        sampled = sample_video_segment_frames(local_path, ps, pe, num_frames=n_frames)
        ocr_txt = _overlapping_texts(ocr_sp, asset_id, ps, pe)
        asr_txt = _overlapping_texts(asr_sp, asset_id, ps, pe, require_timed_for_wider=True)
        cands.append(
            RerankerCandidate(
                evidence_id=prop.segment_id,
                asset_id=asset_id,
                modality="video_shot",
                timestamp_ms=ps,
                end_timestamp_ms=pe,
                ocr_text=ocr_txt,
                asr_text=asr_txt,
                base_score=float(prop.score),
                base_rank=rank,
                video_frames=tuple(f for f, _ts in sampled),
                frame_timestamps_ms=tuple(ts for _f, ts in sampled),
            )
        )
    return cands


def _rerank_shortlist(
    store: ObjectStore,
    runtime: Any,
    query_vi: str,
    asset_id: str,
    ver: AssetVersion,
    shortlist: list[TemporalProposal],
    aux_spans: tuple[list[Any], list[Any], list[Any]] | None = None,
) -> list[TemporalProposal] | None:
    cfg = CANONICAL_MOMENT_CONFIG
    with tempfile.TemporaryDirectory(prefix="vms_mrr_") as td:
        lp = Path(td) / f"vid{Path(ver.blob_key).suffix or '.mp4'}"
        if store.download_to_file(ver.blob_key, lp) != ver.sha256:
            raise MomentUnavailable("moment_media_mismatch")
        cands = _build_proposal_candidates(lp, asset_id, shortlist, cfg.rerank_frames, aux_spans=aux_spans)
    if any(not c.video_frames for c in cands):
        raise MomentUnavailable("moment_frames_undecodable")
    ranked, fallback, meta = runtime.rerank_candidates(
        query_vi=query_vi,
        candidates=cands,
        rerank_weight=cfg.rerank_weight,
        base_weight=round(1.0 - cfg.rerank_weight, 4),
    )
    if fallback or not meta.get("rerank_used"):
        return None
    return apply_moment_ranking(shortlist, ranked)


def maybe_rerank_moments(
    store: ObjectStore | None,
    runtime: Any,
    query_vi: str,
    video: VideoTimeline,
    props: list[TemporalProposal],
    *,
    aux_spans: tuple[list[Any], list[Any], list[Any]] | None = None,
) -> tuple[list[TemporalProposal], bool]:
    if not props or not query_vi.strip():
        return props, False
    policy = getattr(runtime, "runtime_policy", None)
    if store is None or policy is None or not policy.reranker.enabled:
        raise MomentUnavailable("moment_reranker_disabled")
    ranked = _rerank_shortlist(
        store,
        runtime,
        query_vi,
        video.version.asset_id,
        video.version,
        props[: CANONICAL_MOMENT_CONFIG.rerank_top_n],
        aux_spans=aux_spans,
    )
    if not ranked:
        raise MomentUnavailable("moment_reranker_unavailable")
    return ranked, True
