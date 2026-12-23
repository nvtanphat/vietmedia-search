"""Asset lifecycle service: idempotent upload intent, finalize, delete tombstone, reindex, outbox."""

from __future__ import annotations

import mimetypes
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.config import Settings
from apps.api.db import Asset, AssetVersion, Job, OutboxEvent, Segment
from apps.api.services.jobs import cancel_active_asset_jobs
from apps.api.storage import ObjectStore, build_object_key

_ALLOWED_MIMES = {
    "image/jpeg": ("image", "jpg"),
    "image/png": ("image", "png"),
    "image/webp": ("image", "webp"),
    "video/mp4": ("video", "mp4"),
    "video/x-msvideo": ("video", "avi"),
    "video/quicktime": ("video", "mov"),
    "video/webm": ("video", "webm"),
}


def _safe_filename(name: str) -> str:
    base = Path(name).name.strip()
    return base[:255] if base else "media"


def create_upload_intent(
    db: Session,
    store: ObjectStore,
    settings: Settings,
    *,
    workspace_id: str,
    filename: str,
    mime: str,
    size_bytes: int,
    sha256: str,
    idempotency_key: str,
    generation: str,
) -> dict[str, Any]:
    if mime not in _ALLOWED_MIMES:
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=f"unsupported_mime:{mime}")
    if size_bytes <= 0 or size_bytes > settings.max_upload_bytes:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="upload_size_out_of_range")
    clean_sha = sha256.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", clean_sha):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="invalid_sha256")

    existing = db.scalar(
        select(Asset).where(
            Asset.workspace_id == workspace_id,
            Asset.idempotency_key == idempotency_key,
            Asset.deleted_at.is_(None),
        )
    )
    if existing is not None:
        ver = db.scalar(
            select(AssetVersion).where(AssetVersion.asset_id == existing.id).order_by(AssetVersion.created_at.desc())
        )
        if ver is not None:
            return {
                "asset_id": existing.id,
                "asset_version_id": ver.id,
                "status": existing.status,
                "blob_key": ver.blob_key,
                "upload_url": store.presign_put(ver.blob_key, ver.mime),
                "expires_in_s": settings.s3_presign_ttl_s,
                "idempotent_replay": True,
            }

    kind, ext = _ALLOWED_MIMES[mime]
    asset = Asset(
        workspace_id=workspace_id,
        kind=kind,
        filename=_safe_filename(filename),
        status="UPLOADING",
        active_generation=generation,
        idempotency_key=idempotency_key,
    )
    db.add(asset)
    db.flush()

    blob_key = build_object_key(workspace_id, asset.id, clean_sha, "raw", clean_sha, ext)
    ver = AssetVersion(
        asset_id=asset.id,
        sha256=clean_sha,
        blob_key=blob_key,
        mime=mime,
        bytes=size_bytes,
        has_audio=False,
        metadata_json={"original_filename": _safe_filename(filename)},
    )
    db.add(ver)
    db.commit()
    return {
        "asset_id": asset.id,
        "asset_version_id": ver.id,
        "status": asset.status,
        "blob_key": blob_key,
        "upload_url": store.presign_put(blob_key, mime),
        "expires_in_s": settings.s3_presign_ttl_s,
        "idempotent_replay": False,
    }


def complete_upload(
    db: Session,
    store: ObjectStore,
    *,
    workspace_id: str,
    asset_id: str,
    generation: str,
) -> Job:
    asset = db.scalar(
        select(Asset).where(Asset.id == asset_id, Asset.workspace_id == workspace_id, Asset.deleted_at.is_(None))
    )
    if asset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="asset_not_found")
    ver = db.scalar(
        select(AssetVersion).where(AssetVersion.asset_id == asset.id).order_by(AssetVersion.created_at.desc())
    )
    if ver is None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="asset_version_missing")

    existing_job = db.scalar(
        select(Job).where(Job.asset_version_id == ver.id, Job.generation == generation, Job.job_type == "ingest")
    )
    if existing_job is not None:
        return existing_job

    try:
        head = store.head_object(ver.blob_key)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="uploaded_blob_not_found") from exc
    actual_bytes = int(head.get("ContentLength", 0))
    if actual_bytes != ver.bytes:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=f"blob_size_mismatch:{actual_bytes}!={ver.bytes}"
        )

    asset.status = "QUEUED"
    job = Job(
        workspace_id=workspace_id,
        asset_id=asset.id,
        asset_version_id=ver.id,
        generation=generation,
        job_type="ingest",
        state="QUEUED",
        stage="QUEUED",
        progress_pct=5,
    )
    db.add(job)
    db.flush()
    db.add(
        OutboxEvent(
            event_type="asset.ingest",
            payload={
                "job_id": job.id,
                "workspace_id": workspace_id,
                "asset_id": asset.id,
                "asset_version_id": ver.id,
                "generation": generation,
            },
        )
    )
    db.commit()
    return job


def request_reindex(db: Session, *, workspace_id: str, asset_id: str, generation: str) -> Job:
    asset = db.scalar(
        select(Asset).where(Asset.id == asset_id, Asset.workspace_id == workspace_id, Asset.deleted_at.is_(None))
    )
    if asset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="asset_not_found")
    ver = db.scalar(
        select(AssetVersion).where(AssetVersion.asset_id == asset.id).order_by(AssetVersion.created_at.desc())
    )
    if ver is None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="asset_version_missing")
    existing = db.scalar(
        select(Job).where(Job.asset_version_id == ver.id, Job.generation == generation, Job.job_type == "reindex")
    )
    if existing is not None and existing.state in ("QUEUED", "PREPROCESSING", "EMBEDDING", "INDEXING"):
        return existing
    if existing is not None:
        existing.state = "QUEUED"
        existing.stage = "QUEUED"
        existing.progress_pct = 0
        existing.last_error = None
        job = existing
    else:
        job = Job(
            workspace_id=workspace_id,
            asset_id=asset.id,
            asset_version_id=ver.id,
            generation=generation,
            job_type="reindex",
            state="QUEUED",
            stage="QUEUED",
        )
        db.add(job)
        db.flush()
    db.add(
        OutboxEvent(
            event_type="asset.reindex",
            payload={
                "job_id": job.id,
                "workspace_id": workspace_id,
                "asset_id": asset.id,
                "asset_version_id": ver.id,
                "generation": generation,
            },
        )
    )
    db.commit()
    return job


def request_delete(db: Session, *, workspace_id: str, asset_id: str, generation: str) -> Job:
    asset = db.scalar(select(Asset).where(Asset.id == asset_id, Asset.workspace_id == workspace_id))
    if asset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="asset_not_found")
    if asset.deleted_at is None:
        asset.deleted_at = datetime.now(UTC)
        asset.status = "DELETING"
    # Immediately fence out any live ingest/reindex workers inside the same transaction.
    cancel_active_asset_jobs(db, asset.id, reason="asset_deleted")
    ver = db.scalar(
        select(AssetVersion).where(AssetVersion.asset_id == asset.id).order_by(AssetVersion.created_at.desc())
    )
    existing = db.scalar(select(Job).where(Job.asset_id == asset.id, Job.job_type == "delete"))
    if existing is not None:
        return existing
    job = Job(
        workspace_id=workspace_id,
        asset_id=asset.id,
        asset_version_id=ver.id if ver else None,
        generation=generation,
        job_type="delete",
        state="QUEUED",
        stage="DELETING",
    )
    db.add(job)
    db.flush()
    db.add(
        OutboxEvent(
            event_type="asset.delete",
            payload={"job_id": job.id, "workspace_id": workspace_id, "asset_id": asset.id, "generation": generation},
        )
    )
    db.commit()
    return job


def serialize_asset_detail(db: Session, store: ObjectStore, asset: Asset) -> dict[str, Any]:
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
        except Exception:
            preview_url = None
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
