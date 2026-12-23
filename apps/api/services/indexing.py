"""Shared media preprocessing and fenced whole-clip / image indexing reusing src/vietmedia."""

from __future__ import annotations

import logging
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from apps.api.config import Settings
from apps.api.db import Asset, AssetVersion, EmbeddingRef, Job, Segment
from apps.api.services.indexing_store import (
    extract_optional_ocr,
    sha256_bytes,
    upsert_artifact,
    upsert_embedding_ref,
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
        version.has_audio = bool(meta.get("has_audio_stream"))
        dur_ms = int(meta.get("duration_ms") or 0)
        version.duration_ms = dur_ms if dur_ms > 0 else None
        frames, pts_ms = sample_uniform_frames_with_timestamps(
            raw_path, num_frames=runtime.lock_spec.retrieval.num_video_frames
        )
        thumb_path = tmp_dir / "thumb.jpg"
        frames[0].save(thumb_path, format="JPEG", quality=88)
        thumb_sha = sha256_bytes(thumb_path.read_bytes())
        thumb_key = build_object_key(asset.workspace_id, asset.id, version.sha256, "thumb", thumb_sha, "jpg")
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
            aggregate_frame_embeddings(
                runtime.encode_pil_images(frames), method=runtime.lock_spec.retrieval.video_pooling
            ),
            dtype=np.float32,
        )
        return seg, vec, thumb_path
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


def _commit_indexed_state(
    db: Session,
    runtime: Any,
    cfg: Settings | None,
    *,
    asset_id: str,
    seg_id: str,
    seg_thumb: str | None,
    expected_sha: str,
    generation: str,
    point_id: str,
    vec: np.ndarray,
    ocr_source_path: Path,
    job_id: str | None,
    fence_attempt: int | None,
) -> str | None:
    assert_job_fence_and_asset_live(db, asset_id=asset_id, job_id=job_id, fence_attempt=fence_attempt)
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
    existing_ref = db.scalar(
        select(EmbeddingRef).where(
            EmbeddingRef.segment_id == seg_id,
            EmbeddingRef.generation == generation,
            EmbeddingRef.vector_name == QdrantStore.VECTOR_NAME,
        )
    )
    prev_point_id = existing_ref.point_id if existing_ref is not None else None
    emb_hash = sha256_bytes(vec.astype(np.float32).tobytes())
    upsert_embedding_ref(db, seg_id, generation, QdrantStore.VECTOR_NAME, point_id, emb_hash)
    producer = f"{runtime.lock_spec.retrieval.model_id}@{runtime.lock_spec.retrieval.model_revision[:8]}"
    upsert_artifact(
        db,
        segment_id=seg_id,
        modality="visual",
        object_key=seg_thumb,
        text_content=None,
        confidence=None,
        producer_version=producer,
        source_hash=expected_sha,
    )
    if (
        cfg is not None
        and (ocr_res := extract_optional_ocr(ocr_source_path, asset_id, cfg, runtime=runtime)) is not None
    ):
        ocr_text, ocr_conf, ocr_producer = ocr_res
        upsert_artifact(
            db,
            segment_id=seg_id,
            modality="ocr",
            object_key=None,
            text_content=ocr_text,
            confidence=ocr_conf,
            producer_version=ocr_producer,
            source_hash=expected_sha,
        )
    db.execute(
        update(Segment)
        .where(Segment.id == seg_id)
        .values(feature_state="ready")
        .execution_options(synchronize_session=False)
    )
    db.commit()
    return prev_point_id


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
    workspace_id, asset_id, version_id = asset.workspace_id, asset.id, version.id
    blob_key, expected_sha = version.blob_key, version.sha256

    with tempfile.TemporaryDirectory(prefix="vms_ingest_") as td:
        tmp_dir = Path(td)
        raw_path = tmp_dir / f"raw{Path(blob_key).suffix or '.bin'}"
        actual_sha = store.download_to_file(blob_key, raw_path)
        if actual_sha != expected_sha:
            raise ValueError(f"Raw blob SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")
        meta = probe_media_metadata(raw_path)
        indexing_mode = "whole_clip" if asset.kind == "video" else "image"
        assert_job_fence_and_asset_live(db, asset_id=asset_id, job_id=job_id, fence_attempt=fence_attempt)
        version.metadata_json = {**dict(version.metadata_json or {}), "probe": meta, "indexing_mode": indexing_mode}
        seg, vec, ocr_source_path = _encode_media(
            db, store, runtime, asset, version, meta, raw_path, tmp_dir, generation
        )
        assert_job_fence_and_asset_live(db, asset_id=asset_id, job_id=job_id, fence_attempt=fence_attempt)
        seg_id, seg_thumb, seg_start, seg_end, has_audio = (
            seg.id,
            seg.thumbnail_key,
            seg.start_ms,
            seg.end_ms,
            version.has_audio,
        )
        db.commit()

        owner_token = make_owner_token(job_id, fence_attempt)
        payload: dict[str, Any] = {
            "workspace_id": workspace_id,
            "asset_id": asset_id,
            "asset_version_id": version_id,
            "kind": asset.kind,
            "indexing_mode": indexing_mode,
            "start_ms": seg_start,
            "end_ms": seg_end,
        }
        if owner_token is not None:
            payload["owner_token"] = owner_token
        point_id = qdrant.upsert_segment_vector(
            generation=generation,
            embedding_dim=runtime.embedding_dim,
            segment_id=seg_id,
            vector=vec,
            payload=payload,
            owner_token=owner_token,
        )
        try:
            prev_point_id = _commit_indexed_state(
                db,
                runtime,
                cfg,
                asset_id=asset_id,
                seg_id=seg_id,
                seg_thumb=seg_thumb,
                expected_sha=expected_sha,
                generation=generation,
                point_id=point_id,
                vec=vec,
                ocr_source_path=ocr_source_path,
                job_id=job_id,
                fence_attempt=fence_attempt,
            )
        except Exception:
            db.rollback()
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
            raise

        if prev_point_id and prev_point_id != point_id and hasattr(qdrant, "delete_point_by_id"):
            try:
                qdrant.delete_point_by_id(generation=generation, point_id=prev_point_id)
            except Exception as exc:
                logger.warning("stale_point_gc_failed prev_pt=%s gen=%s err=%s", prev_point_id, generation, exc)
        return {
            "segment_id": seg_id,
            "point_id": point_id,
            "generation": generation,
            "indexing_mode": indexing_mode,
            "has_audio": has_audio,
        }
