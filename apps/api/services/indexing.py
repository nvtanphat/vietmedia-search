"""Shared media preprocessing and fenced whole-clip / image indexing reusing src/vietmedia."""
from __future__ import annotations

import hashlib
import logging
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from apps.api.config import Settings
from apps.api.db import Artifact, Asset, AssetVersion, EmbeddingRef, Job, Segment
from apps.api.services.jobs import (
    ACTIVE_JOB_STATES,
    JobSupersededError,
    assert_job_fence_and_asset_live,
    make_owner_token,
)
from apps.api.storage import ObjectStore, QdrantStore, build_object_key
from src.vietmedia.perception import (
    VietnameseOCRAdapter,
    format_ocr_context,
    probe_media_metadata,
)
from src.vietmedia.retrieval import aggregate_frame_embeddings, sample_uniform_frames_with_timestamps

logger = logging.getLogger(__name__)
_OCR_ADAPTER: VietnameseOCRAdapter | None = None


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _extract_optional_ocr(image_path: Path, source_id: str, settings: Settings, runtime: Any = None) -> tuple[str, float, str] | None:
    """Optional canonical Vietnamese OCR extraction governed by RuntimePolicy / VMS_ENABLE_OCR."""
    global _OCR_ADAPTER
    del source_id  # Keep stored OCR text clean (no [asset_id] UUID prefix) for eval/prod BM25 parity.
    rp = getattr(runtime, "runtime_policy", None)
    ocr_cfg = (rp.ocr if rp is not None else {}) or {}
    enabled = bool(getattr(settings, "enable_ocr", False) or ocr_cfg.get("enabled", False))
    if not enabled:
        return None
    backend = str(ocr_cfg.get("backend", "easyocr"))
    min_conf = float(ocr_cfg.get("min_confidence", 0.25 if backend == "easyocr" else 0.35))
    max_chars = int(ocr_cfg.get("max_chars", 2400))
    if _OCR_ADAPTER is None or getattr(_OCR_ADAPTER, "backend", None) != backend:
        adapter = VietnameseOCRAdapter(lang="vi", backend=backend)
        adapter.load()
        _OCR_ADAPTER = adapter
    spans = _OCR_ADAPTER.extract_text(image_path)
    text = format_ocr_context(spans, source_image_id=None, min_confidence=min_conf, max_chars=max_chars)
    if not text:
        return None
    confs = [float(s.get("confidence", 0.0)) for s in spans if float(s.get("confidence", 0.0)) >= min_conf]
    return text, round(sum(confs) / len(confs), 4) if confs else 0.0, f"{backend}-vi"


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
    """Download raw media, decode video ONCE, embed, and upsert Qdrant with fencing/tombstone safety.

    If the asset is deleted or the job lease is superseded mid-flight:
    - Aborts before Qdrant upsert whenever possible.
    - Runs compensating Qdrant delete if deleted/superseded during the upsert window.
    - Never resurrects a deleted asset back to READY.
    """
    cfg = settings or getattr(runtime, "settings", None)
    workspace_id = asset.workspace_id
    asset_id = asset.id
    version_id = version.id
    blob_key = version.blob_key
    expected_sha = version.sha256

    with tempfile.TemporaryDirectory(prefix="vms_ingest_") as td:
        tmp_dir = Path(td)
        ext = Path(blob_key).suffix or ".bin"
        raw_path = tmp_dir / f"raw{ext}"
        actual_sha = store.download_to_file(blob_key, raw_path)
        if actual_sha != expected_sha:
            raise ValueError(f"Raw blob SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")

        meta = probe_media_metadata(raw_path)
        indexing_mode = "whole_clip" if asset.kind == "video" else "image"

        assert_job_fence_and_asset_live(db, asset_id=asset_id, job_id=job_id, fence_attempt=fence_attempt)

        version.metadata_json = {
            **dict(version.metadata_json or {}),
            "probe": meta,
            "indexing_mode": indexing_mode,
        }

        ocr_source_path: Path | None = None
        if asset.kind == "video":
            version.has_audio = bool(meta.get("has_audio_stream"))
            dur_ms = int(meta.get("duration_ms") or 0)
            version.duration_ms = dur_ms if dur_ms > 0 else None
            # Single video decode: reuse exact sampled PIL frames for both thumbnail and embedding.
            frames, pts_ms = sample_uniform_frames_with_timestamps(
                raw_path, num_frames=runtime.lock_spec.retrieval.num_video_frames
            )
            thumb_path = tmp_dir / "thumb.jpg"
            frames[0].save(thumb_path, format="JPEG", quality=88)
            thumb_sha = _sha256_bytes(thumb_path.read_bytes())
            thumb_key = build_object_key(workspace_id, asset_id, expected_sha, "thumb", thumb_sha, "jpg")
            store.upload_file(thumb_path, thumb_key, "image/jpeg")

            seg = _upsert_segment(
                db,
                asset_version_id=version_id,
                generation=generation,
                kind="clip",
                start_ms=0,
                end_ms=max(1, dur_ms or (pts_ms[-1] + 1000 if pts_ms else 1000)),
                thumbnail_key=thumb_key,
            )
            frame_embs = runtime.encode_pil_images(frames)  # (F, D)
            vec = aggregate_frame_embeddings(frame_embs, method=runtime.lock_spec.retrieval.video_pooling)
            vec = np.asarray(vec, dtype=np.float32)
            ocr_source_path = thumb_path
        else:
            version.has_audio = False
            seg = _upsert_segment(
                db,
                asset_version_id=version_id,
                generation=generation,
                kind="image",
                start_ms=None,
                end_ms=None,
                thumbnail_key=blob_key,
            )
            vec = runtime.encode_images([raw_path])[0]
            ocr_source_path = raw_path

        # Guard again right before making segment durable and touching Qdrant.
        assert_job_fence_and_asset_live(db, asset_id=asset_id, job_id=job_id, fence_attempt=fence_attempt)
        seg_id = seg.id
        seg_thumb = seg.thumbnail_key
        seg_start = seg.start_ms
        seg_end = seg.end_ms
        has_audio = version.has_audio
        # Persist segment ID BEFORE Qdrant upsert so retries reuse the exact UUIDv5 point ID.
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

        def _compensate_vector() -> None:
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

        # Single atomic completion transaction for Asset, Job, Segment, EmbeddingRef, and Artifact.
        # If either the Job fence or live-Asset check fails, rollback EVERYTHING and delete only our isolated point_id.
        prev_point_id: str | None = None
        try:
            assert_job_fence_and_asset_live(db, asset_id=asset_id, job_id=job_id, fence_attempt=fence_attempt)

            if job_id is not None and fence_attempt is not None:
                job_upd = db.execute(
                    update(Job)
                    .where(
                        Job.id == job_id,
                        Job.attempt == fence_attempt,
                        Job.state.in_(ACTIVE_JOB_STATES),
                    )
                    .values(
                        state="READY",
                        stage="READY",
                        progress_pct=100,
                        lease_until=None,
                        last_error=None,
                        updated_at=datetime.now(timezone.utc),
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
            if existing_ref is not None:
                prev_point_id = existing_ref.point_id
            emb_hash = _sha256_bytes(vec.astype(np.float32).tobytes())
            _upsert_embedding_ref(db, seg_id, generation, QdrantStore.VECTOR_NAME, point_id, emb_hash)
            _upsert_artifact(
                db,
                segment_id=seg_id,
                modality="visual",
                object_key=seg_thumb,
                text_content=None,
                confidence=None,
                producer_version=f"{runtime.lock_spec.retrieval.model_id}@{runtime.lock_spec.retrieval.model_revision[:8]}",
                source_hash=expected_sha,
            )
            if cfg is not None and ocr_source_path is not None:
                ocr_res = _extract_optional_ocr(ocr_source_path, asset_id, cfg, runtime=runtime)
                if ocr_res is not None:
                    ocr_text, ocr_conf, ocr_producer = ocr_res
                    _upsert_artifact(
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
        except Exception:
            db.rollback()
            _compensate_vector()
            raise

        # Best-effort garbage collection of superseded point_id after atomic DB win.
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


def _upsert_segment(
    db: Session,
    *,
    asset_version_id: str,
    generation: str,
    kind: str,
    start_ms: int | None,
    end_ms: int | None,
    thumbnail_key: str | None,
) -> Segment:
    existing = db.scalar(
        select(Segment).where(
            Segment.asset_version_id == asset_version_id,
            Segment.generation == generation,
            Segment.kind == kind,
            Segment.start_ms == start_ms,
        )
    )
    if existing is not None:
        existing.thumbnail_key = thumbnail_key
        existing.end_ms = end_ms
        return existing
    seg = Segment(
        asset_version_id=asset_version_id,
        generation=generation,
        kind=kind,
        start_ms=start_ms,
        end_ms=end_ms,
        thumbnail_key=thumbnail_key,
        feature_state="pending",
    )
    db.add(seg)
    db.flush()
    return seg


def _upsert_embedding_ref(
    db: Session, segment_id: str, generation: str, vector_name: str, point_id: str, embedding_hash: str
) -> None:
    existing = db.scalar(
        select(EmbeddingRef).where(
            EmbeddingRef.segment_id == segment_id,
            EmbeddingRef.generation == generation,
            EmbeddingRef.vector_name == vector_name,
        )
    )
    if existing is not None:
        existing.point_id = point_id
        existing.embedding_hash = embedding_hash
    else:
        db.add(
            EmbeddingRef(
                segment_id=segment_id,
                generation=generation,
                vector_name=vector_name,
                point_id=point_id,
                embedding_hash=embedding_hash,
            )
        )


def _upsert_artifact(
    db: Session,
    *,
    segment_id: str,
    modality: str,
    object_key: str | None,
    text_content: str | None,
    confidence: float | None,
    producer_version: str,
    source_hash: str,
) -> None:
    existing = db.scalar(
        select(Artifact).where(
            Artifact.segment_id == segment_id,
            Artifact.modality == modality,
            Artifact.source_hash == source_hash,
        )
    )
    if existing is None:
        db.add(
            Artifact(
                segment_id=segment_id,
                modality=modality,
                object_key=object_key,
                text_content=text_content,
                confidence=confidence,
                producer_version=producer_version,
                source_hash=source_hash,
            )
        )
    else:
        existing.object_key = object_key
        existing.text_content = text_content
        existing.confidence = confidence
        existing.producer_version = producer_version
