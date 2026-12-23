"""Read-only API serialization views for media assets and segments."""

from __future__ import annotations

import logging
import mimetypes
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import Asset, AssetVersion, Segment
from apps.api.storage import ObjectStore

logger = logging.getLogger(__name__)


def serialize_asset_detail(db: Session, store: ObjectStore, asset: Asset) -> dict[str, Any]:
    """Serialize asset detail payload including presigned URLs and segments."""
    ver = db.scalar(
        select(AssetVersion).where(AssetVersion.asset_id == asset.id).order_by(AssetVersion.created_at.desc())
    )
    segs = (
        list(
            db.scalars(
                select(Segment).where(Segment.asset_version_id == ver.id).order_by(Segment.start_ms.asc().nulls_first())
            )
        )
        if ver
        else []
    )
    preview_url = None
    if ver and asset.deleted_at is None:
        try:
            preview_url = store.presign_get(ver.blob_key)
        except Exception as exc:
            logger.warning("asset_preview_presign_failed asset=%s key=%s err=%s", asset.id, ver.blob_key, exc)
    return {
        "id": asset.id,
        "workspace_id": asset.workspace_id,
        "kind": asset.kind,
        "filename": asset.filename,
        "status": asset.status,
        "active_generation": asset.active_generation,
        "preview_url": preview_url,
        "mime": ver.mime if ver else (mimetypes.guess_type(asset.filename)[0] or "application/octet-stream"),
        "bytes": ver.bytes if ver else 0,
        "duration_ms": ver.duration_ms if ver else None,
        "has_audio": ver.has_audio if ver else False,
        "segments": [
            {
                "id": s.id,
                "kind": s.kind,
                "start_ms": s.start_ms,
                "end_ms": s.end_ms,
                "thumbnail_url": store.presign_get(s.thumbnail_key) if s.thumbnail_key else None,
                "feature_state": s.feature_state,
            }
            for s in segs
        ],
        "created_at": asset.created_at.isoformat(),
        "updated_at": asset.updated_at.isoformat(),
    }
