"""Persistence and optional OCR helpers for fenced asset indexing."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.config import Settings
from apps.api.db import Artifact, EmbeddingRef, Segment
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
    ocr_cfg = (rp.ocr if rp is not None else {}) or {}
    if not bool(getattr(settings, "enable_ocr", False) or ocr_cfg.get("enabled", False)):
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
