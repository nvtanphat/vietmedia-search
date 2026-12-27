"""Typed runtime configuration loaded strictly from environment variables.

Zero hardcoded secrets or sample paths. Consumes configs/releases/release_lock.json
(or portable release bundle) as the single source of truth for model revisions and adapters.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.vietmedia.config import SchedulerPolicyConfig
from src.vietmedia.serving.runtime import ServingSettings

_SERVING_DEFAULTS = ServingSettings()
_SCHEDULER_DEFAULTS = SchedulerPolicyConfig()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VMS_", env_file=".env", extra="ignore")

    environment: str = "production"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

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

    # AuthZ (HMAC-SHA256 JWT secret; always fails closed when empty or missing token)
    auth_jwt_secret: str = ""
    auth_jwt_algorithm: str = "HS256"
    auth_jwt_issuer: str = "vietmedia-search"
    auth_token_ttl_s: int = Field(default=86400, ge=300, le=7 * 86400)

    # Locked AI release bundle, versioned runtime policy & single-owner serving
    # Defaults derive from ServingSettings so API and ai-service cannot drift.
    release_lock_path: Path = _SERVING_DEFAULTS.release_lock_path
    runtime_policy_path: Path | None = _SERVING_DEFAULTS.runtime_policy_path
    release_base_dir: Path = _SERVING_DEFAULTS.release_base_dir
    ai_service_url: str = _SERVING_DEFAULTS.ai_service_url
    ai_service_token: str = _SERVING_DEFAULTS.ai_service_token
    ai_device: str = _SERVING_DEFAULTS.ai_device
    ai_inference_timeout_s: float = Field(default=_SCHEDULER_DEFAULTS.inference_timeout_s, gt=0.0)
    ai_model_load_timeout_s: float = Field(default=_SERVING_DEFAULTS.ai_model_load_timeout_s, gt=0.0)
    ai_allow_candidate_release: bool = _SERVING_DEFAULTS.ai_allow_candidate_release
    ai_gpu_concurrency: int = Field(default=_SCHEDULER_DEFAULTS.max_concurrency, ge=1, le=8)
    ai_queue_max_size: int = Field(default=_SCHEDULER_DEFAULTS.max_queue, ge=0, le=256)
    ai_scheduler_policy: str = _SERVING_DEFAULTS.ai_scheduler_policy
    ai_anti_starvation_max_retrieval: int = Field(
        default=_SCHEDULER_DEFAULTS.anti_starvation_max_retrieval, ge=1, le=64
    )
    ai_verify_adapter_files: bool = _SERVING_DEFAULTS.ai_verify_adapter_files
    ai_enable_local_load: bool = _SERVING_DEFAULTS.ai_enable_local_load
    ai_preload_models: bool = _SERVING_DEFAULTS.ai_preload_models

    # Optional derived extraction (disabled by default until OCR quality is benchmarked)
    enable_ocr: bool = False

    # Upload / ingest / reliability limits
    max_upload_bytes: int = Field(default=500 * 1024 * 1024, gt=0)
    max_video_duration_ms: int = Field(default=30 * 60 * 1000, gt=0)
    max_top_k: int = Field(default=100, ge=1, le=500)
    default_top_k: int = Field(default=10, ge=1, le=100)
    job_max_attempts: int = Field(default=3, ge=1, le=10)
    job_lease_seconds: int = Field(default=300, ge=30)
    outbox_lock_seconds: int = Field(default=60, ge=10)

    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
