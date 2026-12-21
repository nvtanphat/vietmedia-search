"""Strict Pydantic v2 request and response schemas for the G5 API."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class WorkspaceCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    quota_bytes: int = Field(default=10 * 1024 * 1024 * 1024, gt=0)


class WorkspaceOut(BaseModel):
    id: str
    name: str
    quota_bytes: int
    role: str
    created_at: str


class UploadIntentRequest(BaseModel):
    workspace_id: str
    filename: str = Field(min_length=1, max_length=255)
    mime: str = Field(min_length=3, max_length=128)
    size_bytes: int = Field(gt=0)
    sha256: str = Field(min_length=64, max_length=64)
    idempotency_key: str = Field(min_length=4, max_length=128)


class UploadIntentResponse(BaseModel):
    asset_id: str
    asset_version_id: str
    status: str
    blob_key: str
    upload_url: str
    expires_in_s: int
    idempotent_replay: bool


class JobOut(BaseModel):
    id: str
    workspace_id: str
    asset_id: str
    generation: str
    job_type: str
    state: str
    stage: str
    progress_pct: int
    attempt: int
    retryable: bool
    last_error: str | None = None
    updated_at: str


class SearchRequest(BaseModel):
    workspace_id: str
    query: str = Field(min_length=1, max_length=512)
    target_kind: str | None = Field(default=None, pattern="^(image|video)$")
    top_k: int = Field(default=10, ge=1, le=100)
    mode: str = Field(default="hybrid", pattern="^(hybrid|dense|bm25)$")


class SearchResultItem(BaseModel):
    asset_id: str
    segment_id: str | None = None
    filename: str
    kind: str
    start_ms: int | None = None
    end_ms: int | None = None
    rank: int
    ranking_score: float
    thumbnail_url: str | None = None
    evidence: list[dict[str, Any]] = Field(default_factory=list)


class SearchResponse(BaseModel):
    search_run_id: str
    index_generation: str
    routed_intent: str
    degraded: bool
    results: list[SearchResultItem]
    latency_ms: dict[str, float]


class QARequest(BaseModel):
    workspace_id: str
    question: str = Field(min_length=1, max_length=1000)
    asset_ids: list[str] | None = Field(default=None, max_length=4)
    top_k: int = Field(default=2, ge=1, le=4)


class CitationOut(BaseModel):
    evidence_id: str
    asset_id: str
    filename: str
    kind: str
    segment_id: str | None = None
    start_ms: int | None = None
    end_ms: int | None = None


class QAResponseOut(BaseModel):
    request_id: str
    status: str
    qa_mode: str
    answer_vi: str
    citations: list[CitationOut]
    schema_valid: bool | None = None
    semantic_claim_support_status: str = "unannotated_not_evaluated"
    model_version: str
    adapter_sha256: str | None = None
    latency_ms: float
