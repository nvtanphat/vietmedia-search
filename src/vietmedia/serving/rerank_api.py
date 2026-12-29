"""Internal /internal/rerank Pydantic schemas and request conversion helpers."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from src.vietmedia.retrieval import RerankerCandidate


class RerankCandidatePayload(BaseModel):
    evidence_id: str = Field(min_length=1, max_length=128)
    asset_id: str = Field(min_length=1, max_length=128)
    modality: str = Field(default="image", max_length=32)
    ocr_text: str = Field(default="", max_length=6000)
    asr_text: str = Field(default="", max_length=6000)
    audio_events: list[str] = Field(default_factory=list, max_length=16)
    caption: str = Field(default="", max_length=2000)
    metadata_text: str = Field(default="", max_length=1000)
    timestamp_ms: int | None = None
    end_timestamp_ms: int | None = None
    bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)
    base_score: float = 0.0
    base_rank: int = 1
    score_type: str = Field(default="raw", max_length=32)
    image_b64: str | None = None
    video_frames_b64: list[str] = Field(default_factory=list, max_length=8)
    frame_timestamps_ms: list[int] = Field(default_factory=list, max_length=8)


class InternalRerankRequest(BaseModel):
    query_vi: str = Field(min_length=1, max_length=1000)
    candidates: list[RerankCandidatePayload] = Field(min_length=1, max_length=32)
    instruction: str | None = None
    rerank_weight: float | None = None
    base_weight: float | None = None


def _to_reranker_candidate(c: RerankCandidatePayload, decode_b64_fn: Any) -> RerankerCandidate:
    bbox = (c.bbox[0], c.bbox[1], c.bbox[2], c.bbox[3]) if c.bbox and len(c.bbox) == 4 else None
    img = decode_b64_fn([c.image_b64])[0] if c.image_b64 else None
    frames = tuple(decode_b64_fn(c.video_frames_b64)) if c.video_frames_b64 else ()
    return RerankerCandidate(
        c.evidence_id,
        c.asset_id,
        c.modality,
        c.ocr_text,
        c.asr_text,
        tuple(c.audio_events),
        c.caption,
        c.metadata_text,
        c.timestamp_ms,
        c.end_timestamp_ms,
        bbox,
        c.base_score,
        c.base_rank,
        img,
        frames,
        tuple(c.frame_timestamps_ms),
        score_type=c.score_type,
    )


def handle_internal_rerank(rt: Any, body: InternalRerankRequest, decode_b64_fn: Any) -> dict[str, Any]:
    """Decode base64 media payloads, invoke runtime.rerank_candidates, and serialize response."""
    cands = [_to_reranker_candidate(c, decode_b64_fn) for c in body.candidates]
    rows, fb, meta = rt.rerank_candidates(
        query_vi=body.query_vi,
        candidates=cands,
        instruction=body.instruction,
        rerank_weight=body.rerank_weight,
        base_weight=body.base_weight,
    )
    return {
        "ranked": [{"evidence_id": r[0].evidence_id, "fused_score": r[1], "rerank_score": r[2]} for r in rows],
        "fallback_reason": fb,
        "meta": meta,
        "active_generation": getattr(rt, "active_generation", None),
    }
