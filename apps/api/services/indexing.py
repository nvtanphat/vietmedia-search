"""Shared media preprocessing and fenced whole-clip / image indexing reusing src/vietmedia."""

from __future__ import annotations

import logging
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import update
from sqlalchemy.orm import Session

from apps.api.config import Settings
from apps.api.db import Asset, AssetVersion, Job, Segment
from apps.api.services.indexing_store import (
    IndexedSegmentCommit,
    commit_indexed_state,
    sha256_bytes,
    upsert_qdrant_segment_from_commit,
    upsert_segment,
)
from apps.api.services.jobs import (
    ACTIVE_JOB_STATES,
    JobSupersededError,
    assert_job_fence_and_asset_live,
    make_owner_token,
)
from apps.api.storage import ObjectStore, QdrantStore, build_object_key
from src.vietmedia.perception import probe_media_metadata
from src.vietmedia.retrieval import aggregate_frame_embeddings, sample_uniform_frames_with_timestamps

logger = logging.getLogger(__name__)


def _encode_video_asset(
    db: Session,
    store: ObjectStore,
    runtime: Any,
    asset: Asset,
    version: AssetVersion,
    meta: dict[str, Any],
    raw_path: Path,
    tmp_dir: Path,
    generation: str,
) -> tuple[Segment, np.ndarray, Path]:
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
    seg = upsert_segment(
        db,
        asset_version_id=version.id,
        generation=generation,
        kind="clip",
        start_ms=0,
        end_ms=max(1, dur_ms or (pts_ms[-1] + 1000 if pts_ms else 1000)),
        thumbnail_key=thumb_key,
    )
    vec = np.asarray(
        aggregate_frame_embeddings(runtime.encode_pil_images(frames), method=runtime.lock_spec.retrieval.video_pooling),
        dtype=np.float32,
    )
    return seg, vec, thumb_path


def _encode_media(
    db: Session,
    store: ObjectStore,
    runtime: Any,
    asset: Asset,
    version: AssetVersion,
    meta: dict[str, Any],
    raw_path: Path,
    tmp_dir: Path,
    generation: str,
) -> tuple[Segment, np.ndarray, Path]:
    if asset.kind == "video":
        return _encode_video_asset(db, store, runtime, asset, version, meta, raw_path, tmp_dir, generation)
    version.has_audio = False
    seg = upsert_segment(
        db,
        asset_version_id=version.id,
        generation=generation,
        kind="image",
        start_ms=None,
        end_ms=None,
        thumbnail_key=version.blob_key,
    )
    return seg, runtime.encode_images([raw_path])[0], raw_path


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


def _compensate_qdrant_point(
    qdrant: QdrantStore,
    generation: str,
    workspace_id: str,
    asset_id: str,
    seg_id: str,
    point_id: str,
    owner_token: str | None,
) -> None:
    logger.warning(
        "compensating_qdrant_delete asset=%s seg=%s pt=%s gen=%s owner=%s",
        asset_id,
        seg_id,
        point_id,
        generation,
        owner_token,
    )
    if owner_token is not None and hasattr(qdrant, "delete_point_by_id"):
        qdrant.delete_point_by_id(generation=generation, point_id=point_id)
    else:
        qdrant.delete_asset_points(generation=generation, workspace_id=workspace_id, asset_id=asset_id)


def _commit_with_compensation(
    db: Session, qdrant: QdrantStore, runtime: Any, cfg: Settings | None, p: IndexedSegmentCommit
) -> None:
    try:
        prev_point_id = commit_indexed_state(db, runtime, cfg, p, _mark_job_and_asset_ready)
    except Exception:
        db.rollback()
        _compensate_qdrant_point(qdrant, p.generation, p.workspace_id, p.asset_id, p.seg_id, p.point_id, p.owner_token)
        raise
    if prev_point_id and prev_point_id != p.point_id and hasattr(qdrant, "delete_point_by_id"):
        qdrant.delete_point_by_id(generation=p.generation, point_id=prev_point_id)


def _download_and_encode(
    db: Session,
    store: ObjectStore,
    runtime: Any,
    asset: Asset,
    version: AssetVersion,
    generation: str,
    tmp_dir: Path,
    job_id: str | None,
    fence_attempt: int | None,
) -> tuple[Segment, np.ndarray, Path, str]:
    raw_path = tmp_dir / f"raw{Path(version.blob_key).suffix or '.bin'}"
    if (actual_sha := store.download_to_file(version.blob_key, raw_path)) != version.sha256:
        raise ValueError(f"Raw blob SHA-256 mismatch: expected {version.sha256}, got {actual_sha}")
    meta = probe_media_metadata(raw_path)
    indexing_mode = "whole_clip" if asset.kind == "video" else "image"
    assert_job_fence_and_asset_live(db, asset_id=asset.id, job_id=job_id, fence_attempt=fence_attempt)
    version.metadata_json = {**dict(version.metadata_json or {}), "probe": meta, "indexing_mode": indexing_mode}
    seg, vec, ocr_source_path = _encode_media(db, store, runtime, asset, version, meta, raw_path, tmp_dir, generation)
    assert_job_fence_and_asset_live(db, asset_id=asset.id, job_id=job_id, fence_attempt=fence_attempt)
    return seg, vec, ocr_source_path, indexing_mode


def _build_commit_payload(
    asset: Asset,
    version: AssetVersion,
    seg: Segment,
    vec: np.ndarray,
    ocr_source_path: Path,
    generation: str,
    point_id: str,
    job_id: str | None,
    fence_attempt: int | None,
    owner_token: str | None,
) -> IndexedSegmentCommit:
    return IndexedSegmentCommit(
        workspace_id=asset.workspace_id,
        asset_id=asset.id,
        seg_id=seg.id,
        seg_thumb=seg.thumbnail_key,
        expected_sha=version.sha256,
        generation=generation,
        point_id=point_id,
        vec=vec,
        ocr_source_path=ocr_source_path,
        job_id=job_id,
        fence_attempt=fence_attempt,
        owner_token=owner_token,
        qdrant_vector_name=QdrantStore.VECTOR_NAME,
    )


def _upsert_and_commit_segment(
    db: Session,
    qdrant: QdrantStore,
    runtime: Any,
    cfg: Settings | None,
    *,
    asset: Asset,
    version: AssetVersion,
    seg: Segment,
    vec: np.ndarray,
    ocr_source_path: Path,
    generation: str,
    indexing_mode: str,
    job_id: str | None,
    fence_attempt: int | None,
) -> dict[str, Any]:
    db.commit()
    owner_token = make_owner_token(job_id, fence_attempt)
    point_id = upsert_qdrant_segment_from_commit(
        qdrant,
        runtime,
        asset=asset,
        version=version,
        seg=seg,
        vec=vec,
        generation=generation,
        indexing_mode=indexing_mode,
        owner_token=owner_token,
    )
    payload = _build_commit_payload(
        asset, version, seg, vec, ocr_source_path, generation, point_id, job_id, fence_attempt, owner_token
    )
    _commit_with_compensation(db, qdrant, runtime, cfg, payload)
    return {
        "segment_id": seg.id,
        "point_id": point_id,
        "generation": generation,
        "indexing_mode": indexing_mode,
        "has_audio": version.has_audio,
    }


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
    """Download raw media, decode video once, embed, and upsert Qdrant with fencing/tombstone safety."""
    cfg = settings or getattr(runtime, "settings", None)
    with tempfile.TemporaryDirectory(prefix="vms_ingest_") as td:
        seg, vec, ocr_source_path, indexing_mode = _download_and_encode(
            db, store, runtime, asset, version, generation, Path(td), job_id, fence_attempt
        )
        return _upsert_and_commit_segment(
            db,
            qdrant,
            runtime,
            cfg,
            asset=asset,
            version=version,
            seg=seg,
            vec=vec,
            ocr_source_path=ocr_source_path,
            generation=generation,
            indexing_mode=indexing_mode,
            job_id=job_id,
            fence_attempt=fence_attempt,
        )
