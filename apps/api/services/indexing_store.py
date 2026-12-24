"""Persistence and optional OCR helpers for fenced asset indexing."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from apps.api.config import Settings
from apps.api.db import Artifact, EmbeddingRef, Segment
from apps.api.services.jobs import assert_job_fence_and_asset_live
from src.vietmedia.config import OCRPolicyConfig
from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context

_OCR_ADAPTER: VietnameseOCRAdapter | None = None


def sha256_bytes(data: bytes) -> str:
    """Return lowercase SHA-256 hex digest for bytes."""
    return hashlib.sha256(data).hexdigest()


def extract_optional_ocr(
    image_path: Path, source_id: str, settings: Settings, runtime: Any = None
) -> tuple[str, float, str] | None:
    """Optional canonical Vietnamese OCR extraction governed by RuntimePolicy / VMS_ENABLE_OCR."""
    global _OCR_ADAPTER
    del source_id  # Keep stored OCR text clean (no [asset_id] UUID prefix) for eval/prod BM25 parity.
    rp = getattr(runtime, "runtime_policy", None)
    ocr_cfg = rp.ocr if rp is not None else OCRPolicyConfig(enabled=False)
    if not (bool(getattr(settings, "enable_ocr", False)) and ocr_cfg.enabled):
        return None
    backend = ocr_cfg.backend
    min_conf = ocr_cfg.min_confidence
    max_chars = ocr_cfg.max_chars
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


def upsert_segment(
    db: Session,
    *,
    asset_version_id: str,
    generation: str,
    kind: str,
    start_ms: int | None,
    end_ms: int | None,
    thumbnail_key: str | None,
) -> Segment:
    """Create or update a Segment row scoped to (version, generation, kind, start_ms)."""
    existing: Segment | None = db.scalar(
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


def upsert_embedding_ref(
    db: Session, segment_id: str, generation: str, vector_name: str, point_id: str, embedding_hash: str
) -> None:
    """Create or update the authoritative EmbeddingRef row pointing to Qdrant."""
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


def upsert_artifact(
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
    """Create or update a derived Artifact row (visual thumbnail, OCR, etc.)."""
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


@dataclass(frozen=True)
class IndexedSegmentCommit:
    """Typed payload for fenced segment artifact/embedding commit and compensation."""

    workspace_id: str
    asset_id: str
    seg_id: str
    seg_thumb: str | None
    expected_sha: str
    generation: str
    point_id: str
    vec: np.ndarray
    ocr_source_path: Path
    job_id: str | None
    fence_attempt: int | None
    owner_token: str | None
    qdrant_vector_name: str


def _persist_segment_artifacts(db: Session, runtime: Any, cfg: Settings | None, p: IndexedSegmentCommit) -> None:
    producer = f"{runtime.lock_spec.retrieval.model_id}@{runtime.lock_spec.retrieval.model_revision[:8]}"
    upsert_artifact(
        db,
        segment_id=p.seg_id,
        modality="visual",
        object_key=p.seg_thumb,
        text_content=None,
        confidence=None,
        producer_version=producer,
        source_hash=p.expected_sha,
    )
    if (
        cfg is not None
        and (ocr_res := extract_optional_ocr(p.ocr_source_path, p.asset_id, cfg, runtime=runtime)) is not None
    ):
        upsert_artifact(
            db,
            segment_id=p.seg_id,
            modality="ocr",
            object_key=None,
            text_content=ocr_res[0],
            confidence=ocr_res[1],
            producer_version=ocr_res[2],
            source_hash=p.expected_sha,
        )
    db.execute(
        update(Segment)
        .where(Segment.id == p.seg_id)
        .values(feature_state="ready")
        .execution_options(synchronize_session=False)
    )


def commit_indexed_state(
    db: Session, runtime: Any, cfg: Settings | None, p: IndexedSegmentCommit, mark_ready_fn: Any
) -> str | None:
    """Commit EmbeddingRef, visual/OCR artifacts, and ready state under fencing."""
    assert_job_fence_and_asset_live(db, asset_id=p.asset_id, job_id=p.job_id, fence_attempt=p.fence_attempt)
    mark_ready_fn(db, p.asset_id, p.generation, p.job_id, p.fence_attempt)
    existing_ref = db.scalar(
        select(EmbeddingRef).where(
            EmbeddingRef.segment_id == p.seg_id,
            EmbeddingRef.generation == p.generation,
            EmbeddingRef.vector_name == p.qdrant_vector_name,
        )
    )
    prev_point_id = existing_ref.point_id if existing_ref is not None else None
    upsert_embedding_ref(
        db, p.seg_id, p.generation, p.qdrant_vector_name, p.point_id, sha256_bytes(p.vec.astype(np.float32).tobytes())
    )
    _persist_segment_artifacts(db, runtime, cfg, p)
    db.commit()
    return prev_point_id


def upsert_qdrant_segment_from_commit(
    qdrant: Any,
    runtime: Any,
    *,
    asset: Any,
    version: Any,
    seg: Any,
    vec: np.ndarray,
    generation: str,
    indexing_mode: str,
    owner_token: str | None,
) -> str:
    """Upsert normalized segment vector to Qdrant with owner fencing token."""
    payload: dict[str, Any] = {
        "workspace_id": asset.workspace_id,
        "asset_id": asset.id,
        "asset_version_id": version.id,
        "kind": asset.kind,
        "indexing_mode": indexing_mode,
        "start_ms": seg.start_ms,
        "end_ms": seg.end_ms,
    }
    if owner_token is not None:
        payload["owner_token"] = owner_token
    point_id: str = qdrant.upsert_segment_vector(
        generation=generation,
        embedding_dim=runtime.embedding_dim,
        segment_id=seg.id,
        vector=vec,
        payload=payload,
        owner_token=owner_token,
    )
    return point_id
