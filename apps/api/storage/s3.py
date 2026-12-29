"""MinIO / S3-compatible private object storage adapter."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from apps.api.config import Settings

_EXT_RE = re.compile(r"^[a-z0-9]{1,10}$")


def build_object_key(
    workspace_id: str, asset_id: str, version_hash: str, stage: str, content_hash: str, ext: str
) -> str:
    """Deterministic safe S3 key — never uses raw user filenames."""
    clean_ext = ext.lower().lstrip(".")
    if not _EXT_RE.match(clean_ext):
        raise ValueError(f"Unsupported object extension: {ext!r}")
    return f"workspaces/{workspace_id}/{asset_id}/{version_hash[:16]}/{stage}/{content_hash[:24]}.{clean_ext}"


class ObjectStore:
    """Thin boto3 S3 adapter supporting MinIO private buckets and short-lived presigned URLs."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._internal: Any = None
        self._public: Any = None

    def _client(self, endpoint_url: str) -> Any:
        import boto3
        from botocore.config import Config

        cfg_kwargs: dict[str, Any] = {"signature_version": "s3v4", "s3": {"addressing_style": "path"}}
        try:
            # botocore >= 1.36 defaults to CRC32 and omits Content-Md5 required by MinIO DeleteObjects.
            cfg = Config(
                **cfg_kwargs, request_checksum_calculation="when_required", response_checksum_validation="when_required"
            )
        except TypeError:
            cfg = Config(**cfg_kwargs)
        return boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=self.settings.s3_access_key,
            aws_secret_access_key=self.settings.s3_secret_key,
            region_name=self.settings.s3_region,
            config=cfg,
        )

    @property
    def internal(self) -> Any:
        if self._internal is None:
            self._internal = self._client(self.settings.s3_endpoint_url)
        return self._internal

    @property
    def public(self) -> Any:
        if self._public is None:
            self._public = self._client(self.settings.s3_public_endpoint_url)
        return self._public

    def ensure_bucket(self) -> None:
        try:
            self.internal.head_bucket(Bucket=self.settings.s3_bucket)
        except Exception:
            self.internal.create_bucket(Bucket=self.settings.s3_bucket)

    def presign_put(
        self,
        key: str,
        content_type: str,
        ttl_s: int | None = None,
        *,
        content_length: int | None = None,
    ) -> str:
        params: dict[str, Any] = {"Bucket": self.settings.s3_bucket, "Key": key, "ContentType": content_type}
        if content_length is not None and content_length > 0:
            params["ContentLength"] = int(content_length)
        url: str = self.public.generate_presigned_url(
            "put_object",
            Params=params,
            ExpiresIn=ttl_s or self.settings.s3_presign_ttl_s,
        )
        return url

    def presign_get(self, key: str, ttl_s: int | None = None) -> str:
        url: str = self.public.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.settings.s3_bucket, "Key": key},
            ExpiresIn=ttl_s or self.settings.s3_presign_ttl_s,
        )
        return url

    def head_object(self, key: str) -> dict[str, Any]:
        meta: dict[str, Any] = self.internal.head_object(Bucket=self.settings.s3_bucket, Key=key)
        return meta

    def download_to_file(self, key: str, dest: Path) -> str:
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.internal.download_file(self.settings.s3_bucket, key, str(dest))
        with dest.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    def upload_file(self, src: Path, key: str, content_type: str) -> None:
        self.internal.upload_file(str(src), self.settings.s3_bucket, key, ExtraArgs={"ContentType": content_type})

    def delete_prefix(self, prefix: str) -> int:
        deleted = 0
        paginator = self.internal.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.settings.s3_bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                # Use per-key DeleteObject to avoid botocore>=1.36 CRC32 vs MinIO Content-Md5 mismatch on DeleteObjects.
                self.internal.delete_object(Bucket=self.settings.s3_bucket, Key=obj["Key"])
                deleted += 1
        return deleted

    def healthcheck(self) -> bool:
        self.internal.head_bucket(Bucket=self.settings.s3_bucket)
        return True
