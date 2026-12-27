"""Shared media preprocessing and atomic multi-segment fenced indexing reusing src/vietmedia."""

from __future__ import annotations

import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import update
from sqlalchemy.orm import Session

from apps.api.config import Settings
from apps.api.db import Asset, AssetVersion, Job, Segment
from apps.api.services.indexing_batch import (
    IndexedBatchCommit,
    PreparedSegmentUnit,
    build_indexed_batch_commit,
    compensate_qdrant_points,
    delete_qdrant_points,
    format_batch_result,
    upsert_qdrant_batch_from_units,
)
from apps.api.services.indexing_pipeline.unit_builders import (
    build_hierarchical_video_units,
    build_region_image_units,
)
from apps.api.services.indexing_store import commit_indexed_batch, sha256_bytes, upsert_segment
from apps.api.services.jobs import (
    ACTIVE_JOB_STATES,
    JobSupersededError,
    assert_job_fence_and_asset_live,
    make_owner_token,
)
from apps.api.storage import ObjectStore, QdrantStore, build_object_key
from src.vietmedia.perception import probe_media_metadata
from src.vietmedia.retrieval import aggregate_frame_embeddings, sample_uniform_frames_with_timestamps


def _feature_flags(runtime: Any) -> Any:
    rp = getattr(runtime, "runtime_policy", None)
    return getattr(rp, "feature_extraction", None) if rp is not None else None


def _prepare_image_units(runtime: Any, version: AssetVersion, raw_path: Path) -> list[PreparedSegmentUnit]:
    flags = _feature_flags(runtime)
    if flags is not None and bool(getattr(flags, "region_tiling_enabled", False)):
        return build_region_image_units(runtime, version, raw_path)
    vec = np.asarray(runtime.encode_images([raw_path])[0], dtype=np.float32)
    return [
        PreparedSegmentUnit(
            unit_key="global",
            kind="image",
            thumbnail_key=version.blob_key,
            vectors={QdrantStore.VECTOR_NAME_VISUAL: vec},
            ocr_source_path=raw_path,
        )
    ]


def _prepare_video_units(
    store: ObjectStore,
    runtime: Any,
    asset: Asset,
    version: AssetVersion,
    meta: dict[str, Any],
    raw_path: Path,
    tmp_dir: Path,
) -> list[PreparedSegmentUnit]:
    version.has_audio = bool(meta.get("has_audio_stream"))
    dur_ms = int(meta.get("duration_ms") or 0)
    version.duration_ms = dur_ms if dur_ms > 0 else None
    frames, pts_ms = sample_uniform_frames_with_timestamps(
        raw_path, num_frames=runtime.lock_spec.retrieval.num_video_frames
    )
    thumb_path = tmp_dir / "thumb.jpg"
    frames[0].save(thumb_path, format="JPEG", quality=88)
    thumb_key = build_object_key(
        asset.workspace_id, asset.id, version.sha256, "thumb", sha256_bytes(thumb_path.read_bytes()), "jpg"
    )
    store.upload_file(thumb_path, thumb_key, "image/jpeg")
    vec = np.asarray(
        aggregate_frame_embeddings(runtime.encode_pil_images(frames), method=runtime.lock_spec.retrieval.video_pooling),
        dtype=np.float32,
    )
    flags = _feature_flags(runtime)
    if flags is not None and bool(getattr(flags, "video_hierarchical_enabled", False)):
        return build_hierarchical_video_units(runtime, asset.id, raw_path, thumb_key, vec, pts_ms, dur_ms)
    return [
        PreparedSegmentUnit(
            unit_key="global",
            kind="clip",
            start_ms=0,
            end_ms=max(1, dur_ms or (pts_ms[-1] + 1000 if pts_ms else 1000)),
            thumbnail_key=thumb_key,
            metadata={"frame_pts_ms": pts_ms},
            vectors={QdrantStore.VECTOR_NAME_VISUAL: vec},
            ocr_source_path=thumb_path,
        )
    ]


def _prepare_media_units(
    store: ObjectStore,
    runtime: Any,
    asset: Asset,
    version: AssetVersion,
    meta: dict[str, Any],
    raw_path: Path,
    tmp_dir: Path,
) -> tuple[list[PreparedSegmentUnit], str]:
    if asset.kind == "video":
        return _prepare_video_units(store, runtime, asset, version, meta, raw_path, tmp_dir), "whole_clip"
    if asset.kind == "audio":
        version.has_audio = bool(meta.get("has_audio_stream", True))
        dur_ms = int(meta.get("duration_ms") or 0)
        version.duration_ms = dur_ms if dur_ms > 0 else None
        raise ValueError("audio_indexing_requires_asr_or_clap_enabled")
    version.has_audio = False
    return _prepare_image_units(runtime, version, raw_path), "image"


def _persist_segment_hierarchy(db: Session, ver_id: str, gen: str, units: list[PreparedSegmentUnit]) -> list[Segment]:
    by_key: dict[str, Segment] = {}
    for u in sorted(units, key=lambda x: 0 if x.parent_unit_key is None else 1):
        parent = by_key.get(u.parent_unit_key) if u.parent_unit_key else None
        pid = parent.id if parent is not None else None
        by_key[u.unit_key] = upsert_segment(
            db,
            asset_version_id=ver_id,
            generation=gen,
            kind=u.kind,
            unit_key=u.unit_key,
            start_ms=u.start_ms,
            end_ms=u.end_ms,
            bbox_json=u.bbox,
            parent_segment_id=pid,
            thumbnail_key=u.thumbnail_key,
            metadata_json=u.metadata,
        )
    return [by_key[u.unit_key] for u in units]


def _mark_job_and_asset_ready(
    db: Session, asset_id: str, generation: str, job_id: str | None, fence_attempt: int | None
) -> None:
    if job_id is not None and fence_attempt is not None:
        job_upd = db.execute(
            update(Job)
            .where(Job.id == job_id, Job.attempt == fence_attempt, Job.state.in_(ACTIVE_JOB_STATES))
            .values(
                state="READY",
                stage="READY",
                progress_pct=100,
                lease_until=None,
                last_error=None,
                updated_at=datetime.now(UTC),
            )
            .execution_options(synchronize_session=False)
        )
        if (job_upd.rowcount or 0) != 1:
            raise JobSupersededError(f"Job {job_id} lost fence before READY commit")
    asset_upd = db.execute(
        update(Asset)
        .where(Asset.id == asset_id, Asset.deleted_at.is_(None))
        .values(active_generation=generation, status="READY")
        .execution_options(synchronize_session=False)
    )
    if (asset_upd.rowcount or 0) != 1:
        raise JobSupersededError(f"Asset {asset_id} deleted before READY transition")


def _commit_batch_with_compensation(
    db: Session, qdrant: QdrantStore, runtime: Any, cfg: Settings | None, payload: IndexedBatchCommit
) -> None:
    all_pids = list(payload.point_ids.values())
    try:
        prev_pids = commit_indexed_batch(db, runtime, cfg, payload, _mark_job_and_asset_ready)
    except Exception:
        db.rollback()
        compensate_qdrant_points(
            qdrant, payload.generation, payload.workspace_id, payload.asset_id, all_pids, payload.owner_token
        )
        raise
    stale_pids = [pid for pid in prev_pids if pid not in all_pids]
    delete_qdrant_points(qdrant, payload.generation, stale_pids)


def _run_batch_upsert_and_commit(
    db: Session,
    qdrant: QdrantStore,
    rt: Any,
    cfg: Settings | None,
    asset: Asset,
    ver: AssetVersion,
    units: list[PreparedSegmentUnit],
    segs: list[Segment],
    gen: str,
    mode: str,
    job_id: str | None,
    fence: int | None,
) -> dict[str, str]:
    tok = make_owner_token(job_id, fence)
    pm = upsert_qdrant_batch_from_units(
        qdrant,
        rt,
        asset=asset,
        version=ver,
        units=units,
        segments=segs,
        generation=gen,
        indexing_mode=mode,
        owner_token=tok,
    )
    payload = build_indexed_batch_commit(asset, ver, units, segs, pm, gen, mode, job_id, fence, tok)
    _commit_batch_with_compensation(db, qdrant, rt, cfg, payload)
    return pm


def index_prepared_segment_batch(
    db: Session,
    qdrant: QdrantStore,
    runtime: Any,
    cfg: Settings | None,
    *,
    asset: Asset,
    version: AssetVersion,
    units: list[PreparedSegmentUnit],
    generation: str,
    indexing_mode: str,
    job_id: str | None = None,
    fence_attempt: int | None = None,
) -> dict[str, Any]:
    """Persist segments, batch-upsert Qdrant vectors, and atomically mark READY once."""
    if not units:
        raise ValueError("Cannot commit an empty segment batch")
    segments = _persist_segment_hierarchy(db, version.id, generation, units)
    db.commit()
    pm = _run_batch_upsert_and_commit(
        db, qdrant, runtime, cfg, asset, version, units, segments, generation, indexing_mode, job_id, fence_attempt
    )
    return format_batch_result(segments, pm, generation, indexing_mode, version.has_audio)


def preprocess_and_index_asset(
    db: Session,
    store: ObjectStore,
    qdrant: QdrantStore,
    runtime: Any,
    *,
    asset: Asset,
    version: AssetVersion,
    generation: str,
    settings: Settings | None = None,
    job_id: str | None = None,
    fence_attempt: int | None = None,
) -> dict[str, Any]:
    """Download raw media, probe/encode units, and atomically commit under job fencing."""
    cfg = settings or getattr(runtime, "settings", None)
    with tempfile.TemporaryDirectory(prefix="vms_ingest_") as td:
        tmp_dir = Path(td)
        raw_path = tmp_dir / f"raw{Path(version.blob_key).suffix or '.bin'}"
        if (actual_sha := store.download_to_file(version.blob_key, raw_path)) != version.sha256:
            raise ValueError(f"Raw blob SHA-256 mismatch: expected {version.sha256}, got {actual_sha}")
        meta = probe_media_metadata(raw_path)
        assert_job_fence_and_asset_live(db, asset_id=asset.id, job_id=job_id, fence_attempt=fence_attempt)
        units, indexing_mode = _prepare_media_units(store, runtime, asset, version, meta, raw_path, tmp_dir)
        version.metadata_json = {**dict(version.metadata_json or {}), "probe": meta, "indexing_mode": indexing_mode}
        assert_job_fence_and_asset_live(db, asset_id=asset.id, job_id=job_id, fence_attempt=fence_attempt)
        return index_prepared_segment_batch(
            db,
            qdrant,
            runtime,
            cfg,
            asset=asset,
            version=version,
            units=units,
            generation=generation,
            indexing_mode=indexing_mode,
            job_id=job_id,
            fence_attempt=fence_attempt,
        )
