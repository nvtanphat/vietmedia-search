"""Shared media encoding and audio-RPC helpers for AIRuntime and RemoteAIRuntime."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import numpy as np


def encode_pil_png_bounded(img: Any, *, max_side: int | None = None) -> str:
    """Encode PIL image as PNG base64, safely downscaling oversized images before HTTP transport."""
    rgb = img.convert("RGB")
    if max_side and max_side > 0 and max(rgb.size) > max_side:
        rgb = rgb.copy()
        rgb.thumbnail((int(max_side), int(max_side)))
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def encode_pil_images_batched_http(
    post_fn: Any, images: list[Any], *, batch_size: int = 12, max_side: int = 768
) -> np.ndarray:
    """Send PIL images to /internal/embed/pil-images in bounded <= 16 batches preserving order."""
    if not images:
        empty: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        return empty
    step = max(1, min(int(batch_size), 16))
    chunks: list[np.ndarray] = []
    for i in range(0, len(images), step):
        b64_batch = [encode_pil_png_bounded(im, max_side=max_side) for im in images[i : i + step]]
        data = post_fn("/internal/embed/pil-images", {"images_b64": b64_batch})
        chunks.append(np.asarray(data["embeddings"], dtype=np.float32))
    out: np.ndarray = np.concatenate(chunks, axis=0)
    return out


def post_audio_transcribe(
    post_fn: Any,
    audio_path: Path,
    *,
    has_audio_stream: bool | None = None,
    duration_ms: int = 0,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Send raw audio/video bytes to ai-service /internal/audio/transcribe."""
    ext = (audio_path.suffix.lstrip(".") or "wav").lower()[:8]
    payload = {
        "audio_b64": base64.b64encode(audio_path.read_bytes()).decode("ascii"),
        "filename_ext": ext,
        "has_audio_stream": has_audio_stream,
        "duration_ms": int(duration_ms),
    }
    res: dict[str, Any] = post_fn("/internal/audio/transcribe", payload, timeout_s=timeout_s)
    return res


def post_audio_embed(
    post_fn: Any,
    audio_path: Path,
    *,
    window_s: float = 10.0,
    stride_s: float = 5.0,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Send raw audio/video bytes to ai-service /internal/audio/embed (512-d CLAP space)."""
    ext = (audio_path.suffix.lstrip(".") or "wav").lower()[:8]
    payload = {
        "audio_b64": base64.b64encode(audio_path.read_bytes()).decode("ascii"),
        "filename_ext": ext,
        "window_s": float(window_s),
        "stride_s": float(stride_s),
    }
    res: dict[str, Any] = post_fn("/internal/audio/embed", payload, timeout_s=timeout_s)
    return res


def post_audio_embed_text(post_fn: Any, texts: list[str], *, timeout_s: float | None = None) -> np.ndarray:
    """Encode acoustic text queries via ai-service /internal/audio/embed-text."""
    if not texts:
        empty: np.ndarray = np.zeros((0, 512), dtype=np.float32)
        return empty
    data = post_fn("/internal/audio/embed-text", {"texts": list(texts)}, timeout_s=timeout_s)
    out: np.ndarray = np.asarray(data["embeddings"], dtype=np.float32)
    return out


def verify_response_identity(data: dict[str, Any], expected_gen: str) -> None:
    """Fail closed when remote inference response reports a mismatched active generation."""
    got = data.get("active_generation") or data.get("generation")
    if str(got) != expected_gen:
        raise RuntimeError(f"ai_service_generation_mismatch:expected={expected_gen},got={got}")


def serialize_evidence_item(e: Any) -> dict[str, Any]:
    """Serialize an EvidenceItem into JSON payload matching InternalQARequest."""
    return {
        "evidence_id": e.evidence_id,
        "source_image_id": e.source_image_id,
        "media_type": e.media_type,
        "timestamp_ms": e.timestamp_ms,
        "end_timestamp_ms": e.end_timestamp_ms,
        "ocr_text": e.ocr_text,
        "asr_text": e.asr_text,
        "audio_events": list(e.audio_events),
        "bbox": list(e.bbox) if e.bbox is not None else None,
        "segment_id": e.segment_id,
        "unit_key": e.unit_key,
        "asset_version_id": e.asset_version_id,
    }


def serialize_rerank_candidate(c: Any) -> dict[str, Any]:
    """Serialize a RerankerCandidate with bounded PNG frames for /internal/rerank."""
    return {
        "evidence_id": c.evidence_id,
        "asset_id": c.asset_id,
        "modality": c.modality,
        "ocr_text": c.ocr_text,
        "asr_text": c.asr_text,
        "audio_events": list(c.audio_events),
        "caption": c.caption,
        "metadata_text": c.metadata_text,
        "timestamp_ms": c.timestamp_ms,
        "end_timestamp_ms": c.end_timestamp_ms,
        "bbox": list(c.bbox) if c.bbox is not None else None,
        "base_score": float(c.base_score),
        "base_rank": int(c.base_rank),
        "score_type": str(getattr(c, "score_type", "raw") or "raw"),
        "image_b64": encode_pil_png_bounded(c.image, max_side=512) if c.image is not None else None,
        "video_frames_b64": [encode_pil_png_bounded(f, max_side=512) for f in c.video_frames],
        "frame_timestamps_ms": list(c.frame_timestamps_ms),
    }
