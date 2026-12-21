"""Shared media preprocessing and honest whole-clip / image indexing reusing src/vietmedia."""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import Settings
from backend.db import Artifact, Asset, AssetVersion, EmbeddingRef, Segment
from backend.storage import ObjectStore, QdrantStore, build_object_key
from src.vietmedia.eval import aggregate_frame_embeddings
from src.vietmedia.perception.derived import (
    VietnameseOCRAdapter,
    format_ocr_context,
    probe_media_metadata,
)
from src.vietmedia.retrieval import sample_uniform_frames_with_timestamps

_OCR_ADAPTER: VietnameseOCRAdapter | None = None


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _extract_optional_ocr(image_path: Path, source_id: str, settings: Settings) -> tuple[str, float] | None:
    """Optional PaddleOCR extraction (disabled by default until Vietnamese OCR quality is benchmarked)."""
    global _OCR_ADAPTER
    if not settings.enable_ocr:
        return None
    if _OCR_ADAPTER is None:
        adapter = VietnameseOCRAdapter(lang="vi")
        adapter.load()
        _OCR_ADAPTER = adapter
    spans = _OCR_ADAPTER.extract_text(image_path)
    text = format_ocr_context(spans, source_image_id=source_id, min_confidence=0.5, max_chars=1200)
    if not text:
        return None
    confs = [float(s.get("confidence", 0.0)) for s in spans if float(s.get("confidence", 0.0)) >= 0.5]
    return text, round(sum(confs) / len(confs), 4) if confs else 0.0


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
) -> dict[str, Any]:
    """Download raw media, probe metadata, decode video ONCE, embed via runtime, and upsert Qdrant.

    Uses the locked G4 retrieval contract: whole-clip uniform 4-frame mean pooling for videos
    (`indexing_mode="whole_clip"`). Shot-level segmentation is intentionally NOT claimed here.
    """
    cfg = settings or getattr(runtime, "settings", None)
    with tempfile.TemporaryDirectory(prefix="vms_ingest_") as td:
        tmp_dir = Path(td)
        ext = Path(version.blob_key).suffix or ".bin"
        raw_path = tmp_dir / f"raw{ext}"
        actual_sha = store.download_to_file(version.blob_key, raw_path)
        if actual_sha != version.sha256:
            raise ValueError(f"Raw blob SHA-256 mismatch: expected {version.sha256}, got {actual_sha}")

        meta = probe_media_metadata(raw_path)
        indexing_mode = "whole_clip" if asset.kind == "video" else "image"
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
            thumb_key = build_object_key(asset.workspace_id, asset.id, version.sha256, "thumb", thumb_sha, "jpg")
            store.upload_file(thumb_path, thumb_key, "image/jpeg")

            seg = _upsert_segment(
                db,
                asset_version_id=version.id,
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
                asset_version_id=version.id,
                generation=generation,
                kind="image",
                start_ms=None,
                end_ms=None,
                thumbnail_key=version.blob_key,
            )
            vec = runtime.encode_images([raw_path])[0]
            ocr_source_path = raw_path

        # Persist segment ID BEFORE Qdrant upsert so retries reuse the exact UUIDv5 point ID.
        db.commit()
        point_id = qdrant.upsert_segment_vector(
            generation=generation,
            embedding_dim=runtime.embedding_dim,
            segment_id=seg.id,
            vector=vec,
            payload={
                "workspace_id": asset.workspace_id,
                "asset_id": asset.id,
                "asset_version_id": version.id,
                "kind": asset.kind,
                "indexing_mode": indexing_mode,
                "start_ms": seg.start_ms,
                "end_ms": seg.end_ms,
            },
        )
        emb_hash = _sha256_bytes(vec.astype(np.float32).tobytes())
        _upsert_embedding_ref(db, seg.id, generation, QdrantStore.VECTOR_NAME, point_id, emb_hash)
        _upsert_artifact(
            db,
            segment_id=seg.id,
            modality="visual",
            object_key=seg.thumbnail_key,
            text_content=None,
            confidence=None,
            producer_version=f"{runtime.lock_spec.retrieval.model_id}@{runtime.lock_spec.retrieval.model_revision[:8]}",
            source_hash=version.sha256,
        )
        if cfg is not None and ocr_source_path is not None:
            ocr_res = _extract_optional_ocr(ocr_source_path, asset.id, cfg)
            if ocr_res is not None:
                ocr_text, ocr_conf = ocr_res
                _upsert_artifact(
                    db,
                    segment_id=seg.id,
                    modality="ocr",
                    object_key=None,
                    text_content=ocr_text,
                    confidence=ocr_conf,
                    producer_version="paddleocr-vi",
                    source_hash=version.sha256,
                )
        seg.feature_state = "ready"
        asset.active_generation = generation
        asset.status = "READY"
        db.commit()
        return {
            "segment_id": seg.id,
            "point_id": point_id,
            "generation": generation,
            "indexing_mode": indexing_mode,
            "has_audio": version.has_audio,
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
