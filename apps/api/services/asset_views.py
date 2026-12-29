"""Read-only API serialization views for media assets and segments."""

from __future__ import annotations

import logging
import mimetypes
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from sqlalchemy.sql.selectable import ScalarSelect

from apps.api.config import Settings
from apps.api.db import Asset, AssetVersion, Segment, Workspace
from apps.api.storage import ObjectStore

logger = logging.getLogger(__name__)


def latest_version_id(asset_id: Any) -> ScalarSelect[str]:
    """Resolve ties consistently across preview, search and QA."""
    return (
        select(AssetVersion.id)
        .where(AssetVersion.asset_id == asset_id)
        .order_by(AssetVersion.created_at.desc(), AssetVersion.id.desc())
        .correlate_except(AssetVersion)
        .limit(1)
        .scalar_subquery()
    )


def get_asset_latest_version(db: Session, asset_id: str) -> AssetVersion | None:
    version: AssetVersion | None = db.scalar(select(AssetVersion).where(AssetVersion.id == latest_version_id(asset_id)))
    return version


def build_intent_response(
    store: ObjectStore, settings: Settings, asset: Asset, ver: AssetVersion, *, replay: bool
) -> dict[str, Any]:
    """Never reissue a writable PUT URL once an asset leaves UPLOADING."""
    upload_url = (
        store.presign_put(ver.blob_key, ver.mime, content_length=int(ver.bytes)) if asset.status == "UPLOADING" else ""
    )
    return {
        "asset_id": asset.id,
        "asset_version_id": ver.id,
        "status": asset.status,
        "blob_key": ver.blob_key,
        "upload_url": upload_url,
        "expires_in_s": settings.s3_presign_ttl_s if upload_url else 0,
        "idempotent_replay": replay,
    }


def check_workspace_quota(db: Session, workspace_id: str, new_bytes: int) -> None:
    """Fail closed with HTTP 413 when live workspace bytes + new_bytes exceeds quota (row-locked on PG)."""
    ws = db.scalar(select(Workspace).where(Workspace.id == workspace_id).with_for_update())
    if ws is None:
        return
    stmt = (
        select(func.coalesce(func.sum(AssetVersion.bytes), 0))
        .join(Asset, Asset.id == AssetVersion.asset_id)
        .where(Asset.workspace_id == workspace_id, Asset.deleted_at.is_(None))
    )
    if int(db.scalar(stmt) or 0) + int(new_bytes) > int(ws.quota_bytes):
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="workspace_quota_exceeded")


def _presign_optional(store: ObjectStore, key: str | None, asset_id: str) -> str | None:
    if not key:
        return None
    try:
        return store.presign_get(key)
    except Exception as exc:
        logger.warning("asset_preview_presign_failed asset=%s key=%s err=%s", asset_id, key, exc)
        return None


def _serialize_segment_row(store: ObjectStore, seg: Segment) -> dict[str, Any]:
    return {
        "id": seg.id,
        "kind": seg.kind,
        "unit_key": seg.unit_key,
        "start_ms": seg.start_ms,
        "end_ms": seg.end_ms,
        "bbox": seg.bbox_json,
        "thumbnail_url": store.presign_get(seg.thumbnail_key) if seg.thumbnail_key else None,
        "feature_state": seg.feature_state,
    }


def serialize_asset_detail(db: Session, store: ObjectStore, asset: Asset) -> dict[str, Any]:
    """Serialize asset detail payload including presigned URLs and segments."""
    ver = get_asset_latest_version(db, asset.id)
    segs = (
        list(
            db.scalars(
                select(Segment)
                .where(Segment.asset_version_id == ver.id, Segment.generation == asset.active_generation)
                .order_by(Segment.start_ms.asc().nulls_first())
            )
        )
        if ver
        else []
    )
    preview_url = _presign_optional(store, ver.blob_key, asset.id) if ver and not asset.deleted_at else None
    return {
        "id": asset.id,
        "workspace_id": asset.workspace_id,
        "kind": asset.kind,
        "filename": asset.filename,
        "status": asset.status,
        "active_generation": asset.active_generation,
        "asset_version_id": getattr(ver, "id", None),
        "preview_url": preview_url,
        "mime": ver.mime if ver else (mimetypes.guess_type(asset.filename)[0] or "application/octet-stream"),
        "bytes": ver.bytes if ver else 0,
        "duration_ms": ver.duration_ms if ver else None,
        "has_audio": ver.has_audio if ver else False,
        "segments": [_serialize_segment_row(store, s) for s in segs],
        "created_at": asset.created_at.isoformat(),
        "updated_at": asset.updated_at.isoformat(),
    }
