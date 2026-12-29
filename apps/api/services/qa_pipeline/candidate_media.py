"""Verified blob caching and visual frame/crop loading for multimodal QA reranking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from apps.api.db import AssetVersion
from apps.api.services.qa_pipeline.media_loaders import crop_region_if_present, sample_video_segment_frames
from src.vietmedia.qa.context_selector import CandidateEvidence


def is_audio_candidate(ver: AssetVersion, modality: str) -> bool:
    return (ver.mime or "").startswith("audio/") or modality.startswith("audio")


def is_video_candidate(ver: AssetVersion, modality: str) -> bool:
    return (ver.mime or "").startswith("video/") or modality.startswith("video")


def fetch_verified_blob(store: Any, ver: AssetVersion, tmp_dir: Path, dl_cache: dict[str, Path] | None) -> Path:
    """Download once per AssetVersion per rerank batch and fail closed on SHA-256 mismatch."""
    cached = dl_cache.get(ver.id) if dl_cache is not None else None
    if cached is not None and cached.is_file():
        return cached
    local_path = tmp_dir / f"ver_{ver.id}{Path(ver.blob_key).suffix or '.jpg'}"
    actual_sha = store.download_to_file(ver.blob_key, local_path)
    if ver.sha256 and actual_sha and actual_sha != ver.sha256:
        raise ValueError(f"blob_integrity_mismatch:expected={ver.sha256},got={actual_sha}")
    if dl_cache is not None:
        dl_cache[ver.id] = local_path
    return local_path


def _resolve_verified_local_path(
    db: Session, store: Any, cand: CandidateEvidence, tmp_dir: Path, dl_cache: dict[str, Path] | None
) -> tuple[AssetVersion | None, Path | None]:
    if store is None or cand.asset_version_id is None:
        return None, None
    ver = db.get(AssetVersion, cand.asset_version_id)
    if ver is None or is_audio_candidate(ver, cand.modality):
        return None, None
    return ver, fetch_verified_blob(store, ver, tmp_dir, dl_cache)


def load_visual_for_candidate(
    db: Session,
    store: Any,
    cand: CandidateEvidence,
    tmp_dir: Path,
    max_frames: int,
    dl_cache: dict[str, Path] | None = None,
) -> tuple[Any, tuple[Any, ...], tuple[int, ...]]:
    """Load cropped image or ordered video frames from a cached, SHA-256-verified blob."""
    ver, local_path = _resolve_verified_local_path(db, store, cand, tmp_dir, dl_cache)
    if ver is None or local_path is None:
        return None, (), ()
    if is_video_candidate(ver, cand.modality):
        sampled = sample_video_segment_frames(local_path, cand.start_ms, cand.end_ms, num_frames=max_frames)
        return None, tuple(f for f, _ts in sampled), tuple(ts for _f, ts in sampled)
    from PIL import Image

    bbox_list = list(cand.bbox) if cand.bbox else None
    return crop_region_if_present(Image.open(local_path).convert("RGB"), bbox_list), (), ()
