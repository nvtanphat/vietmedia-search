"""Strict Pydantic v2 request and response schemas for the G5 API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

ALLOWED_UPLOAD_MIMES: dict[str, tuple[str, str]] = {
    "image/jpeg": ("image", "jpg"),
    "image/png": ("image", "png"),
    "image/webp": ("image", "webp"),
    "video/mp4": ("video", "mp4"),
    "video/x-msvideo": ("video", "avi"),
    "video/quicktime": ("video", "mov"),
    "video/webm": ("video", "webm"),
    "audio/mpeg": ("audio", "mp3"),
    "audio/mp3": ("audio", "mp3"),
    "audio/wav": ("audio", "wav"),
    "audio/x-wav": ("audio", "wav"),
    "audio/flac": ("audio", "flac"),
    "audio/ogg": ("audio", "ogg"),
    "audio/mp4": ("audio", "m4a"),
    "audio/x-m4a": ("audio", "m4a"),
    "audio/webm": ("audio", "webm"),
}


def _strip_nonempty(value: str) -> str:
    clean = value.strip()
    if not clean:
        raise ValueError("value must not be blank")
    return clean


class WorkspaceCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    quota_bytes: int = Field(default=10 * 1024 * 1024 * 1024, gt=0)

    _nonempty_name = field_validator("name")(_strip_nonempty)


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

    @classmethod
    def from_model(cls, job: Any) -> JobOut:
        return cls(
            id=job.id,
            workspace_id=job.workspace_id,
            asset_id=job.asset_id,
            generation=job.generation,
            job_type=job.job_type,
            state=job.state,
            stage=job.stage,
            progress_pct=job.progress_pct,
            attempt=job.attempt,
            retryable=job.retryable,
            last_error=job.last_error,
            updated_at=job.updated_at.isoformat(),
        )


class SearchRequest(BaseModel):
    workspace_id: str
    query: str | None = Field(default=None, max_length=512)
    query_image_b64: str | None = Field(default=None, max_length=8_000_000)
    query_bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)
    image_weight: float = Field(default=0.65, ge=0.0, le=1.0)
    target_kind: str | None = Field(default=None, pattern="^(image|video|audio)$")
    top_k: int = Field(default=10, ge=1, le=100)
    mode: str = Field(default="hybrid", pattern="^(hybrid|dense|bm25)$")
    rerank_moments: bool = False

    @model_validator(mode="after")
    def _require_text_or_image(self) -> SearchRequest:
        q_clean = (self.query or "").strip()
        self.query = q_clean or None
        if not self.query and not (self.query_image_b64 or "").strip():
            raise ValueError("Provide a non-empty query or query_image_b64")
        return self


class AuthRegisterRequest(BaseModel):
    email: str = Field(min_length=5, max_length=255)
    password: str = Field(min_length=8, max_length=128)
    display_name: str = Field(min_length=1, max_length=120)
    workspace_name: str = Field(default="Không gian mặc định", min_length=1, max_length=120)

    _nonempty = field_validator("display_name", "workspace_name")(_strip_nonempty)


class AuthLoginRequest(BaseModel):
    email: str = Field(min_length=5, max_length=255)
    password: str = Field(min_length=1, max_length=128)


class UserOut(BaseModel):
    id: str
    email: str
    display_name: str


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_s: int
    user: UserOut
    workspaces: list[WorkspaceOut]


class SearchResultItem(BaseModel):
    asset_version_id: str | None = None
    generation: str | None = None
    asset_id: str
    segment_id: str | None = None
    filename: str
    kind: str
    indexing_mode: str = "whole_clip"
    segment_kind: str | None = None
    unit_key: str | None = None
    start_ms: int | None = None
    end_ms: int | None = None
    bbox: list[float] | None = None
    matched_modality: str | None = None
    snippet: str | None = None
    rank: int
    ranking_score: float
    thumbnail_url: str | None = None
    evidence: list[dict[str, Any]] = Field(default_factory=list)


class SearchResponse(BaseModel):
    search_run_id: str
    index_generation: str
    routed_intent: str
    routing_uncertainty: str | None = None
    degraded: bool
    degraded_reason: str | None = None
    lexical_sources: list[str] = Field(default_factory=list)
    results: list[SearchResultItem]
    moments: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: dict[str, float]


class EvidenceRefIn(BaseModel):
    asset_version_id: str | None = Field(default=None, min_length=1, max_length=128)
    generation: str | None = Field(default=None, min_length=1, max_length=64)
    asset_id: str = Field(min_length=1, max_length=128)
    segment_id: str | None = Field(default=None, max_length=128)
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, ge=0)
    bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)

    @model_validator(mode="after")
    def _validate_bounds(self) -> EvidenceRefIn:
        if self.end_ms is not None and self.start_ms is not None and self.end_ms <= self.start_ms:
            raise ValueError("end_ms must be > start_ms")
        if self.bbox is not None and (
            any(v < 0.0 or v > 1.0 for v in self.bbox) or self.bbox[2] <= self.bbox[0] or self.bbox[3] <= self.bbox[1]
        ):
            raise ValueError("bbox must be normalized [x1, y1, x2, y2] in [0, 1]")
        return self


class QARequest(BaseModel):
    workspace_id: str
    question: str = Field(min_length=1, max_length=1000)
    asset_ids: list[str] | None = Field(default=None, max_length=4)
    evidence_refs: list[EvidenceRefIn] | None = Field(default=None, max_length=4)
    top_k: int | None = Field(default=None, ge=1, le=4)

    _nonempty_question = field_validator("question")(_strip_nonempty)


class CitationOut(BaseModel):
    generation: str | None = None
    frame_ms: int | None = None
    evidence_id: str
    asset_id: str
    asset_version_id: str | None = None
    filename: str
    kind: str
    media_type: str | None = None
    segment_id: str | None = None
    start_ms: int | None = None
    end_ms: int | None = None
    bbox: list[float] | None = None
    audio_events: list[str] | None = None


class QAResponseOut(BaseModel):
    request_id: str
    status: str
    qa_mode: str
    answer_vi: str
    citations: list[CitationOut]
    schema_valid: bool | None = None
    validation_error: str | None = None
    numeric_consistency_status: str = "not_evaluated"
    semantic_claim_support_status: str = "unannotated_not_evaluated"
    model_version: str
    adapter_sha256: str | None = None
    latency_ms: float
    latency_breakdown_ms: dict[str, float] | None = None
