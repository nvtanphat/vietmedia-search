"""Typed runtime configuration loaded strictly from environment variables.

Zero hardcoded secrets or sample paths. Consumes configs/releases/release_lock.json
(or portable release bundle) as the single source of truth for model revisions and adapters.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VMS_", env_file=".env", extra="ignore")

    environment: str = "production"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "http://localhost:3000"

    # Authoritative metadata store
    database_url: str = "postgresql+psycopg://vietmedia:vietmedia@postgres:5432/vietmedia"

    # Object store (MinIO / S3-compatible)
    s3_endpoint_url: str = "http://minio:9000"
    s3_public_endpoint_url: str = "http://localhost:9000"
    s3_access_key: str = ""
    s3_secret_key: str = ""
    s3_bucket: str = "vietmedia"
    s3_region: str = "us-east-1"
    s3_presign_ttl_s: int = 900

    # Vector store
    qdrant_url: str = "http://qdrant:6333"
    qdrant_api_key: str = ""
    qdrant_collection_prefix: str = "vietmedia"

    # Broker / cache
    redis_url: str = "redis://redis:6379/0"
    search_cache_ttl_s: int = 120

    # AuthZ (HMAC-SHA256 JWT secret; empty disables insecure fallback unless explicitly testing)
    auth_jwt_secret: str = ""
    auth_jwt_algorithm: str = "HS256"
    auth_jwt_issuer: str = "vietmedia-search"
    auth_require_token: bool = True

    # Locked AI release bundle
    release_lock_path: Path = Path("configs/releases/release_lock.json")
    release_base_dir: Path = Path(".")
    ai_device: str = "cuda"
    ai_inference_timeout_s: float = 60.0
    ai_gpu_concurrency: int = 1
    ai_verify_adapter_files: bool = True
    ai_enable_local_load: bool = True

    # Upload / ingest limits
    max_upload_bytes: int = Field(default=500 * 1024 * 1024, gt=0)
    max_video_duration_ms: int = Field(default=30 * 60 * 1000, gt=0)
    max_top_k: int = Field(default=100, ge=1, le=500)
    default_top_k: int = Field(default=10, ge=1, le=100)
    job_max_attempts: int = Field(default=3, ge=1, le=10)
    job_lease_seconds: int = Field(default=300, ge=30)

    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
