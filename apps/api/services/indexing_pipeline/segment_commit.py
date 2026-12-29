"""Stale-segment reconciliation helper for idempotent reindexing within a generation."""

from __future__ import annotations

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from apps.api.db import Artifact, EmbeddingRef, Segment
from apps.api.services.indexing_batch import IndexedBatchCommit


def cleanup_stale_segments(db: Session, p: IndexedBatchCommit) -> list[str]:
    """Delete segments, artifacts, and refs no longer emitted by a reindex of (version, generation)."""
    keep = {s.id for s in p.segments}
    rows = db.scalars(
        select(Segment.id).where(Segment.asset_version_id == p.asset_version_id, Segment.generation == p.generation)
    )
    stale = [sid for sid in rows if sid not in keep]
    if not stale:
        return []
    pids = list(db.scalars(select(EmbeddingRef.point_id).where(EmbeddingRef.segment_id.in_(stale))))
    db.execute(delete(Artifact).where(Artifact.segment_id.in_(stale)).execution_options(synchronize_session=False))
    db.execute(
        delete(EmbeddingRef).where(EmbeddingRef.segment_id.in_(stale)).execution_options(synchronize_session=False)
    )
    db.execute(
        update(Segment)
        .where(Segment.parent_segment_id.in_(stale))
        .values(parent_segment_id=None)
        .execution_options(synchronize_session=False)
    )
    db.execute(
        update(Segment)
        .where(Segment.id.in_(stale))
        .values(parent_segment_id=None)
        .execution_options(synchronize_session=False)
    )
    db.execute(delete(Segment).where(Segment.id.in_(stale)).execution_options(synchronize_session=False))
    return pids
