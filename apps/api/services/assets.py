"""Asset lifecycle service: idempotent upload intent, finalize, delete tombstone, reindex, outbox."""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.config import Settings
from apps.api.db import Asset, AssetVersion, Job, OutboxEvent
from apps.api.services.asset_views import serialize_asset_detail
from apps.api.services.jobs import cancel_active_asset_jobs
from apps.api.storage import ObjectStore, build_object_key

__all__ = ["complete_upload", "create_upload_intent", "request_delete", "request_reindex", "serialize_asset_detail"]

logger = logging.getLogger(__name__)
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


def _enqueue_job(
    db: Session,
    *,
    workspace_id: str,
    asset_id: str,
    asset_version_id: str | None,
    generation: str,
    job_type: str,
    stage: str,
    event_type: str,
    progress_pct: int = 0,
    extra_payload: dict[str, Any] | None = None,
) -> Job:
    job = Job(
        workspace_id=workspace_id,
        asset_id=asset_id,
        asset_version_id=asset_version_id,
        generation=generation,
        job_type=job_type,
        state="QUEUED",
        stage=stage,
        progress_pct=progress_pct,
    )
    db.add(job)
    db.flush()
    payload: dict[str, Any] = {
        "job_id": job.id,
        "workspace_id": workspace_id,
        "asset_id": asset_id,
        "generation": generation,
    }
    if extra_payload:
        payload.update(extra_payload)
    db.add(OutboxEvent(event_type=event_type, payload=payload))
    return job


def _get_asset_latest_version(db: Session, asset_id: str) -> AssetVersion | None:
    return db.scalar(
        select(AssetVersion).where(AssetVersion.asset_id == asset_id).order_by(AssetVersion.created_at.desc())
    )


def _intent_response(
    store: ObjectStore, settings: Settings, asset: Asset, ver: AssetVersion, *, replay: bool
) -> dict[str, Any]:
    return {
        "asset_id": asset.id,
        "asset_version_id": ver.id,
        "status": asset.status,
        "blob_key": ver.blob_key,
        "upload_url": store.presign_put(ver.blob_key, ver.mime),
        "expires_in_s": settings.s3_presign_ttl_s,
        "idempotent_replay": replay,
    }


def _validate_upload_request(mime: str, size_bytes: int, sha256: str, settings: Settings) -> tuple[str, str, str]:
    if mime not in _ALLOWED_MIMES:
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=f"unsupported_mime:{mime}")
    if size_bytes <= 0 or size_bytes > settings.max_upload_bytes:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="upload_size_out_of_range")
    clean_sha = sha256.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", clean_sha):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="invalid_sha256")
    kind, ext = _ALLOWED_MIMES[mime]
    return clean_sha, kind, ext


def _persist_new_asset_and_version(
    db: Session,
    *,
    workspace_id: str,
    kind: str,
    safe_name: str,
    generation: str,
    idempotency_key: str,
    clean_sha: str,
    ext: str,
    mime: str,
    size_bytes: int,
) -> tuple[Asset, AssetVersion]:
    asset = Asset(
        workspace_id=workspace_id,
        kind=kind,
        filename=safe_name,
        status="UPLOADING",
        active_generation=generation,
        idempotency_key=idempotency_key,
    )
    db.add(asset)
    db.flush()
    ver = AssetVersion(
        asset_id=asset.id,
        sha256=clean_sha,
        blob_key=build_object_key(workspace_id, asset.id, clean_sha, "raw", clean_sha, ext),
        mime=mime,
        bytes=size_bytes,
        has_audio=False,
        metadata_json={"original_filename": safe_name},
    )
    db.add(ver)
    db.commit()
    return asset, ver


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
    """Validate upload metadata and create or replay an idempotent upload intent."""
    clean_sha, kind, ext = _validate_upload_request(mime, size_bytes, sha256, settings)
    existing = db.scalar(
        select(Asset).where(
            Asset.workspace_id == workspace_id, Asset.idempotency_key == idempotency_key, Asset.deleted_at.is_(None)
        )
    )
    if existing is not None:
        ver = db.scalar(
            select(AssetVersion).where(AssetVersion.asset_id == existing.id).order_by(AssetVersion.created_at.desc())
        )
        if ver is not None:
            return _intent_response(store, settings, existing, ver, replay=True)
    asset, ver = _persist_new_asset_and_version(
        db,
        workspace_id=workspace_id,
        kind=kind,
        safe_name=_safe_filename(filename),
        generation=generation,
        idempotency_key=idempotency_key,
        clean_sha=clean_sha,
        ext=ext,
        mime=mime,
        size_bytes=size_bytes,
    )
    return _intent_response(store, settings, asset, ver, replay=False)


def _get_live_asset_and_version(db: Session, workspace_id: str, asset_id: str) -> tuple[Asset, AssetVersion]:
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
    return asset, ver


def complete_upload(db: Session, store: ObjectStore, *, workspace_id: str, asset_id: str, generation: str) -> Job:
    """Verify uploaded blob size and enqueue asynchronous ingest job via outbox."""
    asset, ver = _get_live_asset_and_version(db, workspace_id, asset_id)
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
    job = _enqueue_job(
        db,
        workspace_id=workspace_id,
        asset_id=asset.id,
        asset_version_id=ver.id,
        generation=generation,
        job_type="ingest",
        stage="QUEUED",
        event_type="asset.ingest",
        progress_pct=5,
        extra_payload={"asset_version_id": ver.id},
    )
    db.commit()
    return job


def request_reindex(db: Session, *, workspace_id: str, asset_id: str, generation: str) -> Job:
    """Queue or return an active reindex job for the latest live version of an asset."""
    asset, ver = _get_live_asset_and_version(db, workspace_id, asset_id)
    existing = db.scalar(
        select(Job).where(Job.asset_version_id == ver.id, Job.generation == generation, Job.job_type == "reindex")
    )
    if existing is not None and existing.state in ("QUEUED", "PREPROCESSING", "EMBEDDING", "INDEXING"):
        return existing
    if existing is not None:
        existing.state = existing.stage = "QUEUED"
        existing.progress_pct, existing.last_error = 0, None
        db.add(
            OutboxEvent(
                event_type="asset.reindex",
                payload={
                    "job_id": existing.id,
                    "workspace_id": workspace_id,
                    "asset_id": asset.id,
                    "asset_version_id": ver.id,
                    "generation": generation,
                },
            )
        )
        db.commit()
        return existing
    job = _enqueue_job(
        db,
        workspace_id=workspace_id,
        asset_id=asset.id,
        asset_version_id=ver.id,
        generation=generation,
        job_type="reindex",
        stage="QUEUED",
        event_type="asset.reindex",
        extra_payload={"asset_version_id": ver.id},
    )
    db.commit()
    return job


def request_delete(db: Session, *, workspace_id: str, asset_id: str, generation: str) -> Job:
    """Tombstone asset, cancel active ingest/reindex jobs, and enqueue purge via outbox."""
    asset = db.scalar(select(Asset).where(Asset.id == asset_id, Asset.workspace_id == workspace_id))
    if asset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="asset_not_found")
    if asset.deleted_at is None:
        asset.deleted_at, asset.status = datetime.now(UTC), "DELETING"
    cancel_active_asset_jobs(db, asset.id, reason="asset_deleted")
    ver = db.scalar(
        select(AssetVersion).where(AssetVersion.asset_id == asset.id).order_by(AssetVersion.created_at.desc())
    )
    existing = db.scalar(select(Job).where(Job.asset_id == asset.id, Job.job_type == "delete"))
    if existing is not None:
        return existing
    job = _enqueue_job(
        db,
        workspace_id=workspace_id,
        asset_id=asset.id,
        asset_version_id=ver.id if ver else None,
        generation=generation,
        job_type="delete",
        stage="DELETING",
        event_type="asset.delete",
    )
    db.commit()
    return job
