"""Segment-aware multimodal evidence loading (no silent fallback, audio & multi-frame video)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import Asset, AssetVersion, Segment
from apps.api.services.asset_views import get_asset_latest_version
from apps.api.services.qa_pipeline.media_loaders import (
    crop_region_if_present,
    load_segment_multimodal_texts,
    resolve_hit_or_seg_bounds,
    sample_video_segment_frames,
)
from apps.api.services.qa_pipeline.payloads import (
    UNANNOTATED_STATUS,
    QATimings,
    build_insufficient_qa_payload,
    build_qa_payload,
    filter_valid_citations,
    finalize_qa_payload,
)
from apps.api.storage import ObjectStore
from src.vietmedia.grounding import EvidenceItem

__all__ = [
    "UNANNOTATED_STATUS",
    "QATimings",
    "build_insufficient_qa_payload",
    "build_qa_payload",
    "filter_valid_citations",
    "finalize_qa_payload",
    "load_evidence_entries",
    "load_evidence_items",
]


def _resolve_exact_segment_and_version(
    db: Session, asset: Asset, generation: str, preferred_segment_id: str | None
) -> tuple[AssetVersion | None, Segment | None]:
    """Fail closed when preferred_segment_id is invalid instead of substituting unrelated evidence."""
    ver = get_asset_latest_version(db, asset.id)
    if ver is None or asset.active_generation != generation or asset.status != "READY" or asset.deleted_at is not None:
        return None, None
    if preferred_segment_id:
        seg = db.scalar(
            select(Segment).where(
                Segment.id == preferred_segment_id, Segment.asset_version_id == ver.id, Segment.generation == generation
            )
        )
        return (ver, seg) if seg is not None else (None, None)
    seg = db.scalar(
        select(Segment).where(
            Segment.asset_version_id == ver.id, Segment.generation == generation, Segment.unit_key == "global"
        )
    )
    return (ver, seg) if seg else (None, None)


def _pack_evidence_entry(
    asset: Asset,
    ver: AssetVersion,
    seg: Segment | None,
    ev_id: str,
    media_type: str,
    ts_ms: int | None,
    end_ts_ms: int | None,
    bbox: list[float] | None,
    texts: tuple[str | None, str | None, tuple[str, ...]],
) -> tuple[EvidenceItem, dict[str, Any]]:
    bbox_tuple = (bbox[0], bbox[1], bbox[2], bbox[3]) if bbox and len(bbox) == 4 else None
    ev = EvidenceItem(
        evidence_id=ev_id,
        source_image_id=asset.id,
        media_type=media_type,
        timestamp_ms=ts_ms,
        end_timestamp_ms=end_ts_ms,
        ocr_text=texts[0],
        asr_text=texts[1],
        audio_events=texts[2],
        bbox=bbox_tuple,
        segment_id=seg.id if seg else None,
        unit_key=seg.unit_key if seg else None,
        asset_version_id=ver.id,
    )
    meta = {
        "asset_id": asset.id,
        "asset_version_id": ver.id,
        "generation": seg.generation if seg else None,
        "filename": asset.filename,
        "kind": asset.kind,
        "media_type": media_type,
        "segment_id": ev.segment_id,
        "start_ms": ts_ms,
        "end_ms": end_ts_ms,
        "bbox": bbox,
        "audio_events": list(texts[2]) if texts[2] else None,
    }
    return ev, meta


def _load_audio_asset_evidence(
    db: Session, asset: Asset, ver: AssetVersion, seg: Segment | None, start_idx: int, hit_meta: dict[str, Any] | None
) -> list[tuple[Any, EvidenceItem, dict[str, Any]]]:
    ts_ms, end_ts_ms, _ = resolve_hit_or_seg_bounds(seg, hit_meta)
    texts = load_segment_multimodal_texts(db, seg, start_ms=ts_ms, end_ms=end_ts_ms)
    if not (texts[1] or texts[2] or texts[0]):
        return []
    ev, meta = _pack_evidence_entry(asset, ver, seg, f"ev_{start_idx}", "audio_chunk", ts_ms, end_ts_ms, None, texts)
    return [(None, ev, meta)]


def _load_video_asset_evidence(
    db: Session,
    asset: Asset,
    ver: AssetVersion,
    seg: Segment | None,
    local_path: Path,
    start_idx: int,
    num_video_frames: int,
    hit_meta: dict[str, Any] | None = None,
) -> list[tuple[Any, EvidenceItem, dict[str, Any]]]:
    start_ms, end_ms, bbox = resolve_hit_or_seg_bounds(seg, hit_meta)
    texts = load_segment_multimodal_texts(db, seg, start_ms=start_ms, end_ms=end_ms)
    sampled = sample_video_segment_frames(local_path, start_ms, end_ms, num_frames=num_video_frames)
    m_type = "video_shot" if (seg is not None and seg.kind == "shot") else "video_keyframe"
    out = []
    for i, (frame, pts) in enumerate(sampled):
        # Attach segment-level OCR/ASR/acoustic text once on frame 0 to avoid N× duplication in VLM context.
        frame_texts = texts if i == 0 else (None, None, ())
        ev, meta = _pack_evidence_entry(asset, ver, seg, f"ev_{start_idx + i}", m_type, pts, end_ms, bbox, frame_texts)
        meta.update(start_ms=start_ms, frame_ms=pts)
        out.append((frame, ev, meta))
    return out


def _load_image_asset_evidence(
    db: Session,
    asset: Asset,
    ver: AssetVersion,
    seg: Segment | None,
    local_path: Path,
    start_idx: int,
    hit_meta: dict[str, Any] | None = None,
) -> list[tuple[Any, EvidenceItem, dict[str, Any]]]:
    from PIL import Image

    ts_ms, end_ts_ms, bbox = resolve_hit_or_seg_bounds(seg, hit_meta)
    pil_img = crop_region_if_present(Image.open(local_path).convert("RGB"), bbox)
    texts = load_segment_multimodal_texts(db, seg)
    ev, meta = _pack_evidence_entry(
        asset, ver, seg, f"ev_{start_idx}", "image_region" if bbox else "image", ts_ms, end_ts_ms, bbox, texts
    )
    return [(pil_img, ev, meta)]


def _load_single_evidence_asset(
    db: Session,
    store: ObjectStore,
    asset: Asset,
    generation: str,
    start_idx: int,
    tmp_dir: Path,
    hit_meta: dict[str, Any] | None = None,
    *,
    num_video_frames: int = 4,
) -> list[tuple[Any, EvidenceItem, dict[str, Any]]]:
    pref_seg_id = str(hit_meta["segment_id"]) if hit_meta and hit_meta.get("segment_id") else None
    ver, seg = _resolve_exact_segment_and_version(db, asset, generation, pref_seg_id)
    if ver is None:
        return []
    if asset.kind == "audio":
        return _load_audio_asset_evidence(db, asset, ver, seg, start_idx, hit_meta)
    local_path = tmp_dir / f"ev_{start_idx}{Path(ver.blob_key).suffix or '.jpg'}"
    actual_sha = store.download_to_file(ver.blob_key, local_path)
    if ver.sha256 and actual_sha and actual_sha != ver.sha256:
        raise ValueError(f"blob_integrity_mismatch:expected={ver.sha256},got={actual_sha}")
    if asset.kind == "video":
        return _load_video_asset_evidence(db, asset, ver, seg, local_path, start_idx, num_video_frames, hit_meta)
    return _load_image_asset_evidence(db, asset, ver, seg, local_path, start_idx, hit_meta)


def _frames_per_video(assets: list[Asset], requested: int, max_total_visual: int = 8) -> int:
    n_vid = sum(1 for a in assets if a.kind == "video")
    if n_vid <= 0:
        return 1
    n_img = sum(1 for a in assets if a.kind == "image")
    avail = max(n_vid, max_total_visual - n_img)
    return max(1, min(int(requested), 4 if n_vid == 1 else avail // n_vid, avail // n_vid))


def _append_loaded_item(
    loaded: list[tuple[Any, EvidenceItem, dict[str, Any]]],
    is_audio: bool,
    images: list[Any],
    evidence: list[EvidenceItem],
    citation_meta: dict[str, dict[str, Any]],
    audio_count: int,
    max_total_visual: int,
    max_total_audio: int,
) -> int:
    for pil_img, ev, meta in loaded:
        if pil_img is not None and len(images) >= max_total_visual:
            break
        if is_audio and audio_count >= max_total_audio:
            break
        if pil_img is not None:
            images.append(pil_img)
        elif is_audio:
            audio_count += 1
        evidence.append(ev)
        citation_meta[ev.evidence_id] = meta
    return audio_count


def load_evidence_entries(
    db: Session,
    store: ObjectStore,
    entries: list[tuple[Asset, dict[str, Any] | None]],
    generation: str,
    tmp_dir: Path,
    *,
    num_video_frames: int = 4,
    max_total_visual: int = 8,
    max_total_audio: int = 4,
) -> tuple[list[Any], list[EvidenceItem], dict[str, dict[str, Any]]]:
    """Load distinct segment-level evidence with separate visual and audio budgets."""
    images: list[Any] = []
    evidence: list[EvidenceItem] = []
    citation_meta: dict[str, dict[str, Any]] = {}
    audio_count = 0
    vid_cap = _frames_per_video([a for a, _ in entries], num_video_frames, max_total_visual=max_total_visual)
    for asset, hm in entries:
        is_audio = asset.kind == "audio"
        if (audio_count >= max_total_audio) if is_audio else (len(images) >= max_total_visual):
            continue
        per_vid = min(vid_cap, max(1, max_total_visual - len(images))) if asset.kind == "video" else 1
        loaded = _load_single_evidence_asset(
            db, store, asset, generation, len(evidence), tmp_dir, hit_meta=hm, num_video_frames=per_vid
        )
        audio_count = _append_loaded_item(
            loaded, is_audio, images, evidence, citation_meta, audio_count, max_total_visual, max_total_audio
        )
    return images, evidence, citation_meta


def load_evidence_items(
    db: Session,
    store: ObjectStore,
    assets: list[Asset],
    generation: str,
    tmp_dir: Path,
    *,
    hit_meta_by_asset: dict[str, dict[str, Any]] | None = None,
    num_video_frames: int = 4,
    max_total_visual: int = 8,
) -> tuple[list[Any], list[EvidenceItem], dict[str, dict[str, Any]]]:
    """Backwards-compatible asset-list wrapper delegating to load_evidence_entries."""
    entries = [(a, (hit_meta_by_asset or {}).get(a.id)) for a in assets]
    return load_evidence_entries(
        db, store, entries, generation, tmp_dir, num_video_frames=num_video_frames, max_total_visual=max_total_visual
    )
