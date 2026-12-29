"""Typed multi-segment indexing batch contracts and Qdrant batch upsert/compensation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from apps.api.db import Segment
from apps.api.storage import QdrantStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreparedArtifactUnit:
    """Typed artifact payload preserving OCR polygons or timestamped ASR spans."""

    modality: str
    producer_version: str
    source_hash: str
    object_key: str | None = None
    text_content: str | None = None
    spans: list[dict[str, Any]] | None = None
    metadata: dict[str, Any] | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class PreparedSegmentUnit:
    """Typed segment unit ready for multi-segment batch Qdrant upsert and DB commit."""

    unit_key: str
    kind: str
    start_ms: int | None = None
    end_ms: int | None = None
    bbox: list[float] | None = None
    parent_unit_key: str | None = None
    thumbnail_key: str | None = None
    metadata: dict[str, Any] | None = None
    vectors: dict[str, np.ndarray] = field(default_factory=dict)
    artifacts: list[PreparedArtifactUnit] = field(default_factory=list)
    ocr_source_path: Path | None = None


@dataclass(frozen=True)
class IndexedBatchCommit:
    """Typed payload for atomic multi-segment fenced commit and compensation."""

    workspace_id: str
    asset_id: str
    asset_version_id: str
    expected_sha: str
    generation: str
    indexing_mode: str
    units: list[PreparedSegmentUnit]
    segments: list[Segment]
    point_ids: dict[str, str]
    job_id: str | None
    fence_attempt: int | None
    owner_token: str | None
    default_vector_name: str = "visual_vi"
    point_ids_by_space: dict[tuple[str, str], str] = field(default_factory=dict)


def _build_qdrant_item(
    asset: Any,
    version: Any,
    unit: PreparedSegmentUnit,
    seg: Segment,
    indexing_mode: str,
    owner_token: str | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "workspace_id": asset.workspace_id,
        "asset_id": asset.id,
        "asset_version_id": version.id,
        "kind": asset.kind,
        "segment_kind": seg.kind,
        "unit_key": seg.unit_key,
        "indexing_mode": indexing_mode,
        "start_ms": seg.start_ms,
        "end_ms": seg.end_ms,
        "bbox": seg.bbox_json,
    }
    if owner_token is not None:
        payload["owner_token"] = owner_token
    return {"segment_id": seg.id, "vectors": unit.vectors, "payload": payload, "owner_token": owner_token}


def _upsert_single_fallback(
    qdrant: Any, generation: str, embedding_dim: int, batch_items: list[dict[str, Any]], owner_token: str | None
) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in batch_items:
        _vname, vec = next(iter(item["vectors"].items()))
        out[item["segment_id"]] = str(
            qdrant.upsert_segment_vector(
                generation=generation,
                embedding_dim=embedding_dim,
                segment_id=item["segment_id"],
                vector=vec,
                payload=item["payload"],
                owner_token=owner_token,
            )
        )
    return out


def _upsert_one_space(
    qdrant: Any,
    runtime: Any,
    vname: str,
    default_vec: str,
    items: list[dict[str, Any]],
    generation: str,
    owner_token: str | None,
) -> tuple[dict[str, str], list[str]]:
    dim = int(runtime.embedding_dim) if vname == default_vec else int(np.asarray(items[0]["vectors"][vname]).size)
    if not hasattr(qdrant, "upsert_segment_vectors"):
        res = _upsert_single_fallback(qdrant, generation, dim, items, owner_token)
        return res, list(res.values())
    kw: dict[str, Any] = {"generation": generation, "embedding_dim": dim, "points": items}
    if vname != default_vec:
        kw["vector_name"] = vname
    ids = [str(pid) for pid in qdrant.upsert_segment_vectors(**kw)]
    return {item["segment_id"]: pid for item, pid in zip(items, ids, strict=True)}, ids


def _group_units_by_space(
    asset: Any,
    version: Any,
    units: list[PreparedSegmentUnit],
    segments: list[Segment],
    indexing_mode: str,
    owner_token: str | None,
) -> dict[str, list[dict[str, Any]]]:
    by_space: dict[str, list[dict[str, Any]]] = {}
    for unit, seg in zip(units, segments, strict=True):
        if not unit.vectors:
            continue
        item = _build_qdrant_item(asset, version, unit, seg, indexing_mode, owner_token)
        for vname, vec in unit.vectors.items():
            by_space.setdefault(vname, []).append({**item, "vectors": {vname: vec}, "id_vector_name": vname})
    return by_space


def upsert_qdrant_batch_from_units(
    qdrant: Any,
    runtime: Any,
    *,
    asset: Any,
    version: Any,
    units: list[PreparedSegmentUnit],
    segments: list[Segment],
    generation: str,
    indexing_mode: str,
    owner_token: str | None,
) -> dict[str, str]:
    """Batch-upsert across vector spaces with partial-upsert compensation on failure."""
    by_space_out = upsert_qdrant_batch_by_space(
        qdrant,
        runtime,
        asset=asset,
        version=version,
        units=units,
        segments=segments,
        generation=generation,
        indexing_mode=indexing_mode,
        owner_token=owner_token,
    )
    out: dict[str, str] = {}
    for (seg_id, _vname), pid in by_space_out.items():
        out.setdefault(seg_id, pid)
    return out


def upsert_qdrant_batch_by_space(
    qdrant: Any,
    runtime: Any,
    *,
    asset: Any,
    version: Any,
    units: list[PreparedSegmentUnit],
    segments: list[Segment],
    generation: str,
    indexing_mode: str,
    owner_token: str | None,
) -> dict[tuple[str, str], str]:
    """Batch-upsert across vector spaces preserving exact (segment_id, vector_name) -> point_id."""
    default_vec = str(getattr(qdrant, "VECTOR_NAME", "visual_vi"))
    by_space = _group_units_by_space(asset, version, units, segments, indexing_mode, owner_token)
    out: dict[tuple[str, str], str] = {}
    upserted_ids: list[str] = []
    try:
        for vname, items in by_space.items():
            part, ids = _upsert_one_space(qdrant, runtime, vname, default_vec, items, generation, owner_token)
            upserted_ids.extend(ids)
            for seg_id, pid in part.items():
                out[(seg_id, vname)] = pid
    except Exception:
        compensate_qdrant_points(qdrant, generation, asset.workspace_id, asset.id, upserted_ids, owner_token)
        raise
    return out


def delete_qdrant_points(qdrant: QdrantStore, generation: str, point_ids: list[str]) -> None:
    """Delete exact isolated point IDs using batch delete when supported."""
    if not point_ids:
        return
    if hasattr(qdrant, "delete_points_by_ids"):
        qdrant.delete_points_by_ids(generation=generation, point_ids=point_ids)
        return
    if hasattr(qdrant, "delete_point_by_id"):
        for pid in point_ids:
            qdrant.delete_point_by_id(generation=generation, point_id=pid)


def build_indexed_batch_commit(
    asset: Any,
    ver: Any,
    units: list[PreparedSegmentUnit],
    segs: list[Segment],
    point_map: dict[str, str],
    gen: str,
    mode: str,
    job_id: str | None,
    fence: int | None,
    tok: str | None,
    point_ids_by_space: dict[tuple[str, str], str] | None = None,
) -> IndexedBatchCommit:
    """Construct IndexedBatchCommit binding asset, version, segments, and ownership token."""
    return IndexedBatchCommit(
        asset.workspace_id,
        asset.id,
        ver.id,
        ver.sha256,
        gen,
        mode,
        units,
        segs,
        point_map,
        job_id,
        fence,
        tok,
        QdrantStore.VECTOR_NAME_VISUAL,
        dict(point_ids_by_space or {}),
    )


def format_batch_result(
    segments: list[Segment],
    point_map: dict[str, str],
    generation: str,
    indexing_mode: str,
    has_audio: bool,
) -> dict[str, Any]:
    """Build normalized indexing summary payload for single or multi-segment commits."""
    first_seg = segments[0]
    return {
        "segment_id": first_seg.id,
        "segment_ids": [s.id for s in segments],
        "point_id": point_map.get(first_seg.id),
        "point_ids": list(point_map.values()),
        "generation": generation,
        "indexing_mode": indexing_mode,
        "has_audio": has_audio,
    }


def compensate_qdrant_points(
    qdrant: QdrantStore,
    generation: str,
    workspace_id: str,
    asset_id: str,
    point_ids: list[str],
    owner_token: str | None,
) -> None:
    """Roll back upserted points belonging strictly to the failed owner attempt."""
    logger.warning(
        "compensating_qdrant_delete asset=%s pts=%s gen=%s owner=%s",
        asset_id,
        point_ids,
        generation,
        owner_token,
    )
    if (
        owner_token is not None
        and point_ids
        and (hasattr(qdrant, "delete_points_by_ids") or hasattr(qdrant, "delete_point_by_id"))
    ):
        delete_qdrant_points(qdrant, generation, point_ids)
        return
    qdrant.delete_asset_points(generation=generation, workspace_id=workspace_id, asset_id=asset_id)
