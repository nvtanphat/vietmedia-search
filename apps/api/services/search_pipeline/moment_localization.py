"""Coarse-to-fine Qdrant frame fetch, canonical moment clamping, and optional 2B moment reranking."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import AssetVersion, EmbeddingRef, Segment
from apps.api.services.qa_pipeline.media_loaders import sample_video_segment_frames
from apps.api.storage import ObjectStore, QdrantStore
from src.vietmedia.retrieval import CANONICAL_MOMENT_CONFIG, RerankerCandidate

logger = logging.getLogger(__name__)


def _latest_video_global_meta(db: Session, asset_id: str, generation: str) -> tuple[str | None, str | None, int]:
    ver = db.scalar(
        select(AssetVersion).where(AssetVersion.asset_id == asset_id).order_by(AssetVersion.created_at.desc())
    )
    if ver is None:
        return None, None, 0
    glob = db.scalar(
        select(Segment).where(
            Segment.asset_version_id == ver.id, Segment.generation == generation, Segment.unit_key == "global"
        )
    )
    dur = int(ver.duration_ms or (glob.end_ms if glob is not None and glob.end_ms else 0) or 0)
    return ver.id, (glob.id if glob is not None else None), dur


def _filter_auth_kf_points(db: Session, raw_pts: list[dict[str, Any]], generation: str) -> list[dict[str, Any]]:
    seg_ids = {str(p["payload"].get("segment_id") or "") for p in raw_pts if p.get("payload", {}).get("segment_id")}
    if not seg_ids:
        return []
    rows = db.execute(
        select(EmbeddingRef.segment_id, EmbeddingRef.point_id).where(
            EmbeddingRef.segment_id.in_(seg_ids),
            EmbeddingRef.generation == generation,
            EmbeddingRef.vector_name == QdrantStore.VECTOR_NAME_VISUAL,
        )
    ).all()
    auth = {sid: pid for sid, pid in rows}
    return [p for p in raw_pts if auth.get(str(p["payload"].get("segment_id") or "")) == p.get("point_id")]


def _kf_rows_from_scores(
    auth_pts: list[dict[str, Any]], scores: list[float], segs: dict[str, Segment]
) -> list[tuple[int, float, str]]:
    out: list[tuple[int, float, str]] = []
    for p, sc in zip(auth_pts, scores, strict=True):
        seg = segs.get(str(p["payload"]["segment_id"]))
        if seg is not None and seg.start_ms is not None:
            out.append((int(seg.start_ms), float(sc), seg.id))
    out.sort(key=lambda r: r[0])
    return out


def _score_authorized_keyframes(
    db: Session, auth_pts: list[dict[str, Any]], generation: str, qvec: np.ndarray
) -> list[tuple[int, float, str]]:
    if not auth_pts:
        return []
    vecs = np.asarray([p["vector"] for p in auth_pts], dtype=np.float32)
    q = np.asarray(qvec, dtype=np.float32).reshape(-1)
    if vecs.ndim != 2 or vecs.shape[1] != q.shape[0]:
        return []
    seg_ids = [str(p["payload"]["segment_id"]) for p in auth_pts]
    segs = {
        s.id: s
        for s in db.scalars(select(Segment).where(Segment.id.in_(seg_ids), Segment.generation == generation))
        if s.kind == "keyframe" and s.start_ms is not None
    }
    return _kf_rows_from_scores(auth_pts, (vecs @ q).tolist(), segs)


def fetch_candidate_video_frames(
    db: Session,
    qdrant: QdrantStore | None,
    *,
    workspace_id: str | None,
    generation: str,
    asset_id: str,
    query_vector: np.ndarray | None,
) -> tuple[list[tuple[int, float, str]], str | None, str | None, int]:
    """Fetch ALL indexed keyframes for a candidate video and score full PTS sequence."""
    ver_id, glob_seg_id, dur_ms = _latest_video_global_meta(db, asset_id, generation)
    if qdrant is None or query_vector is None or not workspace_id or not hasattr(qdrant, "fetch_segment_vectors"):
        return [], ver_id, glob_seg_id, dur_ms
    try:
        raw_pts = qdrant.fetch_segment_vectors(
            generation=generation,
            workspace_id=workspace_id,
            asset_id=asset_id,
            segment_kind="keyframe",
            vector_name=QdrantStore.VECTOR_NAME_VISUAL,
        )
    except Exception as exc:
        logger.warning("moment_fetch_keyframes_failed asset=%s gen=%s err=%s", asset_id, generation, exc)
        return [], ver_id, glob_seg_id, dur_ms
    auth_pts = _filter_auth_kf_points(db, raw_pts, generation)
    return _score_authorized_keyframes(db, auth_pts, generation, query_vector), ver_id, glob_seg_id, dur_ms


def format_canonical_moment(
    asset_id: str,
    ver_id: str | None,
    glob_seg_id: str | None,
    rows: list[tuple[int, float, str]],
    generation: str,
    real_dur_ms: int,
    prop: Any,
    *,
    reranked: bool = False,
) -> dict[str, Any]:
    """Clamp proposal to real video duration and bind segment_id to covering global clip segment."""
    hi = max(1, real_dur_ms)
    s_ms = max(0, min(hi - 1, int(prop.start_ms)))
    e_ms = max(s_ms + 1, min(hi, int(prop.end_ms)))
    center_ms = (s_ms + e_ms) // 2
    anchor_id = min(rows, key=lambda r: abs(r[0] - center_ms))[2]
    return {
        "asset_id": asset_id,
        "asset_version_id": ver_id,
        "generation": generation,
        "segment_id": glob_seg_id or anchor_id,
        "anchor_segment_id": anchor_id,
        "start_ms": s_ms,
        "end_ms": e_ms,
        "score": round(float(prop.score), 6),
        "modality": prop.modality,
        "reranked": reranked,
    }


def _can_rerank(props: list[Any], store: ObjectStore | None, ver_id: str | None, query_vi: str, runtime: Any) -> bool:
    rp = getattr(runtime, "runtime_policy", None)
    rk_on = bool(rp is not None and rp.reranker.enabled and hasattr(runtime, "rerank_candidates"))
    return bool(props and store is not None and ver_id is not None and query_vi.strip() and rk_on)


def _build_proposal_candidates(
    local_path: Path, asset_id: str, props: list[Any], n_frames: int
) -> list[RerankerCandidate]:
    cands: list[RerankerCandidate] = []
    for rank, prop in enumerate(props, start=1):
        sampled = sample_video_segment_frames(local_path, int(prop.start_ms), int(prop.end_ms), num_frames=n_frames)
        cands.append(
            RerankerCandidate(
                evidence_id=prop.segment_id,
                asset_id=asset_id,
                modality="video_shot",
                timestamp_ms=int(prop.start_ms),
                end_timestamp_ms=int(prop.end_ms),
                base_score=float(prop.score),
                base_rank=rank,
                video_frames=tuple(f for f, _ts in sampled),
                frame_timestamps_ms=tuple(ts for _f, ts in sampled),
            )
        )
    return cands


def _rerank_shortlist(
    store: ObjectStore, runtime: Any, query_vi: str, asset_id: str, ver: AssetVersion, shortlist: list[Any]
) -> list[Any] | None:
    cfg = CANONICAL_MOMENT_CONFIG
    with tempfile.TemporaryDirectory(prefix="vms_mrr_") as td:
        lp = Path(td) / f"vid{Path(ver.blob_key).suffix or '.mp4'}"
        store.download_to_file(ver.blob_key, lp)
        cands = _build_proposal_candidates(lp, asset_id, shortlist, cfg.rerank_frames)
    ranked, _fb, meta = runtime.rerank_candidates(
        query_vi=query_vi,
        candidates=cands,
        rerank_weight=cfg.rerank_weight,
        base_weight=round(1.0 - cfg.rerank_weight, 4),
    )
    if not meta.get("rerank_used"):
        return None
    by_id = {p.segment_id: p for p in shortlist}
    return [by_id[rc.evidence_id] for rc, _f, _r in ranked if rc.evidence_id in by_id]


def maybe_rerank_moments(
    db: Session,
    store: ObjectStore | None,
    runtime: Any,
    query_vi: str,
    asset_id: str,
    ver_id: str | None,
    props: list[Any],
) -> tuple[list[Any], bool]:
    """Optionally rerank bounded top-N moment proposals with Qwen3-VL-Reranker-2B (w=0.80, 3f)."""
    if not _can_rerank(props, store, ver_id, query_vi, runtime) or store is None or ver_id is None:
        return props, False
    ver = db.get(AssetVersion, ver_id)
    if ver is None:
        return props, False
    shortlist = props[: CANONICAL_MOMENT_CONFIG.rerank_top_n]
    reordered = _rerank_shortlist(store, runtime, query_vi, asset_id, ver, shortlist)
    if reordered is None:
        return props, False
    return reordered + props[CANONICAL_MOMENT_CONFIG.rerank_top_n :], True


def clap_segment_ids(clap_hits: list[dict[str, Any]]) -> list[str] | None:
    """Extract authorized segment IDs from CLAP hits for temporal modality fusion."""
    ids = [str(h["payload"].get("segment_id")) for h in clap_hits if h.get("payload", {}).get("segment_id")]
    return ids or None
