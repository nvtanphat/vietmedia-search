"""Segment-aware multimodal evidence loading (no silent fallback, audio & multi-frame video)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import Asset, AssetVersion, Segment
from apps.api.services.qa_pipeline.media_loaders import (
    crop_region_if_present,
    load_segment_multimodal_texts,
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
    "apply_selective_gate",
    "build_insufficient_qa_payload",
    "build_qa_payload",
    "filter_valid_citations",
    "finalize_qa_payload",
    "load_evidence_items",
    "resolve_qa_policy_and_model",
]


def _resolve_exact_segment_and_version(
    db: Session, asset: Asset, generation: str, preferred_segment_id: str | None
) -> tuple[AssetVersion | None, Segment | None]:
    """Fail closed when preferred_segment_id is invalid instead of substituting unrelated evidence."""
    if preferred_segment_id:
        seg = db.scalar(select(Segment).where(Segment.id == preferred_segment_id, Segment.generation == generation))
        ver = db.get(AssetVersion, seg.asset_version_id) if seg is not None else None
        if seg is not None and ver is not None and ver.asset_id == asset.id:
            return ver, seg
        return None, None
    ver = db.scalar(
        select(AssetVersion).where(AssetVersion.asset_id == asset.id).order_by(AssetVersion.created_at.desc())
    )
    if ver is None:
        return None, None
    seg = db.scalar(
        select(Segment).where(
            Segment.asset_version_id == ver.id, Segment.generation == generation, Segment.unit_key == "global"
        )
    )
    if seg is None:
        seg = db.scalar(
            select(Segment)
            .where(Segment.asset_version_id == ver.id, Segment.generation == generation)
            .order_by(Segment.start_ms.asc().nulls_first(), Segment.id.asc())
        )
    return ver, seg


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
    seg_id = seg.id if seg is not None else None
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
        segment_id=seg_id,
        unit_key=seg.unit_key if seg is not None else None,
        asset_version_id=ver.id,
    )
    meta = {
        "asset_id": asset.id,
        "asset_version_id": ver.id,
        "filename": asset.filename,
        "kind": asset.kind,
        "media_type": media_type,
        "segment_id": seg_id,
        "start_ms": ts_ms,
        "end_ms": end_ts_ms,
        "bbox": bbox,
        "audio_events": list(texts[2]) if texts[2] else None,
    }
    return ev, meta


def _load_audio_asset_evidence(
    db: Session, asset: Asset, ver: AssetVersion, seg: Segment | None, start_idx: int
) -> list[tuple[Any, EvidenceItem, dict[str, Any]]]:
    texts = load_segment_multimodal_texts(db, seg)
    if not (texts[1] or texts[2] or texts[0]):
        return []
    ts_ms = seg.start_ms if seg is not None else None
    end_ts_ms = seg.end_ms if seg is not None else None
    ev, meta = _pack_evidence_entry(asset, ver, seg, f"ev_{start_idx}", "audio_chunk", ts_ms, end_ts_ms, None, texts)
    return [(None, ev, meta)]


def _resolve_hit_or_seg_bounds(
    seg: Segment | None, hit_meta: dict[str, Any] | None
) -> tuple[int | None, int | None, list[float] | None]:
    hm = hit_meta or {}
    seg_s = seg.start_ms if seg is not None else None
    seg_e = seg.end_ms if seg is not None else None
    seg_b = list(seg.bbox_json) if (seg is not None and seg.bbox_json) else None
    start_ms = int(hm["start_ms"]) if hm.get("start_ms") is not None else seg_s
    end_ms = int(hm["end_ms"]) if hm.get("end_ms") is not None else seg_e
    bbox = list(hm["bbox"]) if hm.get("bbox") else seg_b
    return start_ms, end_ms, bbox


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
    start_ms, end_ms, bbox = _resolve_hit_or_seg_bounds(seg, hit_meta)
    texts = load_segment_multimodal_texts(db, seg)
    sampled = sample_video_segment_frames(local_path, start_ms, end_ms, num_frames=num_video_frames)
    media_type = "video_shot" if (seg is not None and seg.kind == "shot") else "video_keyframe"
    out: list[tuple[Any, EvidenceItem, dict[str, Any]]] = []
    for f_off, (pil_frame, frame_ms) in enumerate(sampled):
        ev, meta = _pack_evidence_entry(
            asset, ver, seg, f"ev_{start_idx + f_off}", media_type, frame_ms, end_ms, bbox, texts
        )
        out.append((pil_frame, ev, meta))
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

    hm_bbox = hit_meta.get("bbox") if hit_meta else None
    bbox = list(hm_bbox) if hm_bbox else (list(seg.bbox_json) if (seg is not None and seg.bbox_json) else None)
    pil_img = crop_region_if_present(Image.open(local_path).convert("RGB"), bbox)
    texts = load_segment_multimodal_texts(db, seg)
    ts_ms = seg.start_ms if seg is not None else None
    end_ts_ms = seg.end_ms if seg is not None else None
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
        return _load_audio_asset_evidence(db, asset, ver, seg, start_idx)
    local_path = tmp_dir / f"ev_{start_idx}{Path(ver.blob_key).suffix or '.jpg'}"
    store.download_to_file(ver.blob_key, local_path)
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
    """Download media bytes pinned to exact retrieved segment/version/generation (capped <= max_total_visual)."""
    images: list[Any] = []
    evidence: list[EvidenceItem] = []
    citation_meta: dict[str, dict[str, Any]] = {}
    vid_cap = _frames_per_video(assets, num_video_frames, max_total_visual=max_total_visual)
    for asset in assets:
        if len(images) >= max_total_visual and asset.kind != "audio":
            continue
        hm = hit_meta_by_asset.get(asset.id) if hit_meta_by_asset else None
        per_vid = min(vid_cap, max(1, max_total_visual - len(images))) if asset.kind == "video" else 1
        entries = _load_single_evidence_asset(
            db, store, asset, generation, len(evidence), tmp_dir, hit_meta=hm, num_video_frames=per_vid
        )
        for pil_img, ev, meta in entries:
            if len(evidence) >= max_total_visual:
                break
            if pil_img is not None:
                images.append(pil_img)
            evidence.append(ev)
            citation_meta[ev.evidence_id] = meta
    return images, evidence, citation_meta


def resolve_qa_policy_and_model(
    runtime: Any, top_k: int | None, ret_cfg_cls: Any, sel_cfg_cls: Any
) -> tuple[Any, Any, int, str, str | None]:
    """Resolve QA retrieval/selective policy configs and model version identifiers."""
    rp = runtime.runtime_policy
    ret_cfg = rp.retrieval if rp is not None else ret_cfg_cls(mode="hybrid", selection_policy="fixed_top_k")
    sel_cfg = rp.selective if rp is not None else sel_cfg_cls()
    eff_top_k = max(1, min(int(top_k if top_k is not None else ret_cfg.top_k), 4))
    eff_qa = runtime.effective_qa_config
    model_version = f"{eff_qa.model_id}@{eff_qa.model_revision[:8]}"
    adapter_sha = eff_qa.adapter.sha256 if eff_qa.adapter else None
    return ret_cfg, sel_cfg, eff_top_k, model_version, adapter_sha


def apply_selective_gate(
    runtime: Any,
    question_vi: str,
    resp: Any,
    images: list[Any],
    evidence: list[Any],
    retrieval_signals: dict[str, float],
    timings: QATimings,
    low_conf_msg: str,
) -> tuple[str, str]:
    """Run selective answering gate if enabled and return final (status, answer)."""
    t_ver0 = time.perf_counter()
    try:
        sel_res = runtime.evaluate_selective_gate(
            question_vi=question_vi,
            candidate_answer=resp.answer_vi,
            images=images,
            ocr_snippets=[e.ocr_text or "" for e in evidence],
            retrieval_signals=retrieval_signals,
            mean_logprob=resp.mean_logprob,
        )
    except ValueError as exc:
        if "missing_selective_feature" in str(exc):
            return "insufficient_evidence", low_conf_msg
        raise
    timings.selective_verify_ms = max(
        (time.perf_counter() - t_ver0) * 1000.0, float(sel_res.get("verify_latency_ms") or 0.0)
    )
    if sel_res.get("enabled") and not sel_res.get("should_answer", True):
        return "insufficient_evidence", low_conf_msg
    return resp.status, resp.answer_vi
