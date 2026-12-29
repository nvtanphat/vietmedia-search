"""Persistence, batch atomic commit, and OCR span helpers for fenced asset indexing."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from apps.api.config import Settings
from apps.api.db import Artifact, EmbeddingRef, Segment
from apps.api.services.indexing_batch import (
    IndexedBatchCommit,
    PreparedArtifactUnit,
    PreparedSegmentUnit,
    upsert_qdrant_batch_from_units,
)
from apps.api.services.indexing_pipeline.segment_commit import cleanup_stale_segments
from apps.api.services.jobs import assert_job_fence_and_asset_live
from src.vietmedia.config import OCRPolicyConfig
from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context

__all__ = [
    "IndexedBatchCommit",
    "PreparedArtifactUnit",
    "PreparedSegmentUnit",
    "commit_indexed_batch",
    "extract_optional_ocr",
    "sha256_bytes",
    "upsert_artifact",
    "upsert_embedding_ref",
    "upsert_qdrant_batch_from_units",
    "upsert_segment",
]

_OCR_ADAPTER: VietnameseOCRAdapter | None = None


def sha256_bytes(data: bytes) -> str:
    """Return lowercase SHA-256 hex digest for bytes."""
    return hashlib.sha256(data).hexdigest()


def _get_ocr_adapter(backend: str) -> VietnameseOCRAdapter:
    global _OCR_ADAPTER
    if _OCR_ADAPTER is None or getattr(_OCR_ADAPTER, "backend", None) != backend:
        adapter = VietnameseOCRAdapter(lang="vi", backend=backend)
        adapter.load()
        _OCR_ADAPTER = adapter
    return _OCR_ADAPTER


def extract_optional_ocr(
    image_path: Path, source_id: str, settings: Settings, runtime: Any = None
) -> tuple[str, float, str, list[dict[str, Any]]] | None:
    """Canonical Vietnamese OCR extraction preserving full polygon/confidence span provenance."""
    del source_id
    rp = getattr(runtime, "runtime_policy", None)
    ocr_cfg = rp.ocr if rp is not None else OCRPolicyConfig(enabled=False)
    if not (bool(getattr(settings, "enable_ocr", False)) and ocr_cfg.enabled):
        return None
    spans = _get_ocr_adapter(ocr_cfg.backend).extract_text(image_path)
    text = format_ocr_context(
        spans, source_image_id=None, min_confidence=ocr_cfg.min_confidence, max_chars=ocr_cfg.max_chars
    )
    if not text:
        return None
    kept = [s for s in spans if float(s.get("confidence", 0.0)) >= ocr_cfg.min_confidence]
    avg_conf = round(sum(float(s.get("confidence", 0.0)) for s in kept) / len(kept), 4) if kept else 0.0
    return text, avg_conf, f"{ocr_cfg.backend}-vi", kept


def _apply_segment_updates(
    seg: Segment,
    start_ms: int | None,
    end_ms: int | None,
    bbox_json: list[float] | None,
    parent_segment_id: str | None,
    thumbnail_key: str | None,
    metadata_json: dict[str, Any] | None,
) -> Segment:
    seg.start_ms, seg.end_ms, seg.bbox_json = start_ms, end_ms, bbox_json
    seg.parent_segment_id, seg.thumbnail_key = parent_segment_id, thumbnail_key
    if metadata_json is not None:
        seg.metadata_json = metadata_json
    return seg


def _insert_new_segment(db: Session, **kw: Any) -> Segment:
    seg = Segment(**kw, feature_state="pending")
    db.add(seg)
    db.flush()
    return seg


def upsert_segment(
    db: Session,
    *,
    asset_version_id: str,
    generation: str,
    kind: str,
    unit_key: str = "global",
    start_ms: int | None = None,
    end_ms: int | None = None,
    bbox_json: list[float] | None = None,
    parent_segment_id: str | None = None,
    thumbnail_key: str | None = None,
    metadata_json: dict[str, Any] | None = None,
) -> Segment:
    """Create or update a Segment row scoped to (version, generation, kind, unit_key)."""
    stmt = select(Segment).where(
        Segment.asset_version_id == asset_version_id,
        Segment.generation == generation,
        Segment.kind == kind,
        Segment.unit_key == unit_key,
    )
    existing: Segment | None = db.scalar(stmt)
    if existing is not None:
        return _apply_segment_updates(
            existing, start_ms, end_ms, bbox_json, parent_segment_id, thumbnail_key, metadata_json
        )
    return _insert_new_segment(
        db,
        asset_version_id=asset_version_id,
        generation=generation,
        kind=kind,
        unit_key=unit_key,
        parent_segment_id=parent_segment_id,
        start_ms=start_ms,
        end_ms=end_ms,
        bbox_json=bbox_json,
        thumbnail_key=thumbnail_key,
        metadata_json=metadata_json,
    )


def upsert_embedding_ref(
    db: Session, segment_id: str, generation: str, vector_name: str, point_id: str, embedding_hash: str
) -> str | None:
    """Create or update EmbeddingRef pointing to Qdrant, returning any replaced point_id."""
    existing = db.scalar(
        select(EmbeddingRef).where(
            EmbeddingRef.segment_id == segment_id,
            EmbeddingRef.generation == generation,
            EmbeddingRef.vector_name == vector_name,
        )
    )
    if existing is not None:
        prev = str(existing.point_id)
        existing.point_id, existing.embedding_hash = point_id, embedding_hash
        return prev
    db.add(
        EmbeddingRef(
            segment_id=segment_id,
            generation=generation,
            vector_name=vector_name,
            point_id=point_id,
            embedding_hash=embedding_hash,
        )
    )
    return None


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
    spans_json: list[dict[str, Any]] | None = None,
    metadata_json: dict[str, Any] | None = None,
) -> None:
    """Create or update a derived Artifact row preserving spans and metadata."""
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
                spans_json=spans_json,
                metadata_json=metadata_json,
                confidence=confidence,
                producer_version=producer_version,
                source_hash=source_hash,
            )
        )
    else:
        existing.object_key, existing.text_content = object_key, text_content
        existing.confidence, existing.producer_version = confidence, producer_version
        existing.spans_json, existing.metadata_json = spans_json, metadata_json


def _persist_ocr_if_present(
    db: Session, runtime: Any, cfg: Settings | None, unit: PreparedSegmentUnit, seg: Segment, p: IndexedBatchCommit
) -> None:
    if cfg is None or unit.ocr_source_path is None:
        return
    ocr_res = extract_optional_ocr(unit.ocr_source_path, p.asset_id, cfg, runtime=runtime)
    if ocr_res is None:
        return
    upsert_artifact(
        db,
        segment_id=seg.id,
        modality="ocr",
        object_key=None,
        text_content=ocr_res[0],
        confidence=ocr_res[1],
        producer_version=ocr_res[2],
        source_hash=p.expected_sha,
        spans_json=ocr_res[3],
    )


def _persist_unit_artifacts(
    db: Session, runtime: Any, cfg: Settings | None, unit: PreparedSegmentUnit, seg: Segment, p: IndexedBatchCommit
) -> None:
    prod = f"{runtime.lock_spec.retrieval.model_id}@{runtime.lock_spec.retrieval.model_revision[:8]}"
    upsert_artifact(
        db,
        segment_id=seg.id,
        modality="visual",
        object_key=unit.thumbnail_key,
        text_content=None,
        confidence=None,
        producer_version=prod,
        source_hash=p.expected_sha,
    )
    for a in unit.artifacts:
        upsert_artifact(
            db,
            segment_id=seg.id,
            modality=a.modality,
            object_key=a.object_key,
            text_content=a.text_content,
            confidence=a.confidence,
            producer_version=a.producer_version,
            source_hash=a.source_hash,
            spans_json=a.spans,
            metadata_json=a.metadata,
        )
    _persist_ocr_if_present(db, runtime, cfg, unit, seg, p)


def _commit_one_segment(
    db: Session, runtime: Any, cfg: Settings | None, unit: PreparedSegmentUnit, seg: Segment, p: IndexedBatchCommit
) -> list[str]:
    replaced: list[str] = []
    for vec_name, vec in unit.vectors.items():
        pid = p.point_ids_by_space.get((seg.id, vec_name)) or p.point_ids.get(seg.id)
        if pid is not None:
            prev = upsert_embedding_ref(
                db, seg.id, p.generation, vec_name, pid, sha256_bytes(np.asarray(vec, dtype=np.float32).tobytes())
            )
            if prev and prev != pid:
                replaced.append(prev)
    _persist_unit_artifacts(db, runtime, cfg, unit, seg, p)
    db.execute(
        update(Segment)
        .where(Segment.id == seg.id)
        .values(feature_state="ready")
        .execution_options(synchronize_session=False)
    )
    return replaced


def commit_indexed_batch(
    db: Session, runtime: Any, cfg: Settings | None, p: IndexedBatchCommit, mark_fn: Any
) -> list[str]:
    """Atomically commit ALL segments/artifacts/refs, purge stale units, and mark READY once."""
    assert_job_fence_and_asset_live(db, asset_id=p.asset_id, job_id=p.job_id, fence_attempt=p.fence_attempt)
    prev_point_ids = [
        pid for u, s in zip(p.units, p.segments, strict=True) for pid in _commit_one_segment(db, runtime, cfg, u, s, p)
    ]
    prev_point_ids.extend(cleanup_stale_segments(db, p))
    assert_job_fence_and_asset_live(db, asset_id=p.asset_id, job_id=p.job_id, fence_attempt=p.fence_attempt)
    mark_fn(db, p.asset_id, p.generation, p.job_id, p.fence_attempt)
    db.commit()
    return sorted(set(prev_point_ids))
