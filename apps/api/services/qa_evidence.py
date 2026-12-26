"""Segment-aware evidence loading and selective-gate helpers for grounded QA service."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import Artifact, Asset, AssetVersion, Segment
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
from src.vietmedia.retrieval import sample_uniform_frames_with_timestamps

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
    if preferred_segment_id:
        seg = db.scalar(select(Segment).where(Segment.id == preferred_segment_id, Segment.generation == generation))
        ver = db.get(AssetVersion, seg.asset_version_id) if seg is not None else None
        if seg is not None and ver is not None and ver.asset_id == asset.id:
            return ver, seg
    ver = db.scalar(
        select(AssetVersion).where(AssetVersion.asset_id == asset.id).order_by(AssetVersion.created_at.desc())
    )
    if ver is None:
        return None, None
    seg = db.scalar(select(Segment).where(Segment.asset_version_id == ver.id, Segment.generation == generation))
    return ver, seg


def _load_segment_texts(db: Session, seg: Segment | None) -> tuple[str | None, str | None]:
    if seg is None:
        return None, None
    stmt = select(Artifact.modality, Artifact.text_content).where(
        Artifact.segment_id == seg.id,
        Artifact.modality.in_(("ocr", "asr", "transcript")),
        Artifact.text_content.is_not(None),
    )
    ocr_parts: list[str] = []
    asr_parts: list[str] = []
    for mod, txt in db.execute(stmt).all():
        clean = str(txt or "").strip()
        if clean:
            (ocr_parts if mod == "ocr" else asr_parts).append(clean)
    return (" | ".join(ocr_parts) or None), (" | ".join(asr_parts) or None)


def _crop_region_if_present(pil_img: Any, bbox: list[float] | None) -> Any:
    if not bbox or len(bbox) != 4:
        return pil_img
    w, h = pil_img.size
    x1, y1, x2, y2 = (max(0.0, min(1.0, float(v))) for v in bbox)
    if x2 <= x1 or y2 <= y1:
        return pil_img
    return pil_img.crop(
        (int(x1 * w), int(y1 * h), max(int(x1 * w) + 1, int(x2 * w)), max(int(y1 * h) + 1, int(y2 * h)))
    )


def _read_video_frame_at_ms(local_path: Path, target_ms: int) -> tuple[Any, int] | None:
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(str(local_path))
    if not cap.isOpened():
        return None
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(max(0, target_ms)))
        ok, bgr = cap.read()
        if not ok:
            return None
        actual_ms = max(0, int(round(float(cap.get(cv2.CAP_PROP_POS_MSEC) or target_ms))))
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), actual_ms
    finally:
        cap.release()


def _midpoint_ms(start_ms: int, end_ms: int | None) -> int:
    if end_ms is not None and end_ms > start_ms:
        return (start_ms + end_ms) // 2
    return start_ms


def _decode_video_evidence(seg: Segment | None, local_path: Path) -> tuple[Any, str, int | None, int | None]:
    start_ms = seg.start_ms if seg is not None else None
    end_ms = seg.end_ms if seg is not None else None
    media_type = "video_shot" if (seg is not None and seg.kind == "shot") else "video_keyframe"
    if start_ms is not None:
        seeked = _read_video_frame_at_ms(local_path, _midpoint_ms(start_ms, end_ms))
        if seeked is not None:
            return seeked[0], media_type, start_ms, end_ms
    frames, pts_ms = sample_uniform_frames_with_timestamps(local_path, num_frames=1)
    if start_ms is None and pts_ms:
        start_ms = pts_ms[0]
    return frames[0], media_type, start_ms, end_ms


def _decode_evidence_visual(
    asset: Asset, seg: Segment | None, local_path: Path
) -> tuple[Any, str, int | None, int | None, list[float] | None]:
    from PIL import Image

    bbox = list(seg.bbox_json) if (seg is not None and seg.bbox_json) else None
    if asset.kind == "video":
        img, mtype, ts_ms, end_ts_ms = _decode_video_evidence(seg, local_path)
        return img, mtype, ts_ms, end_ts_ms, bbox
    pil_img = _crop_region_if_present(Image.open(local_path).convert("RGB"), bbox)
    ts_ms = seg.start_ms if seg is not None else None
    end_ts_ms = seg.end_ms if seg is not None else None
    return pil_img, ("image_region" if bbox else "image"), ts_ms, end_ts_ms, bbox


def _pack_evidence_result(
    asset: Asset,
    seg: Segment | None,
    idx: int,
    pil_img: Any,
    media_type: str,
    ts_ms: int | None,
    end_ts_ms: int | None,
    bbox: list[float] | None,
    texts: tuple[str | None, str | None],
) -> tuple[Any, EvidenceItem, dict[str, Any]]:
    bbox_tuple = (bbox[0], bbox[1], bbox[2], bbox[3]) if bbox and len(bbox) == 4 else None
    seg_id = seg.id if seg is not None else None
    unit_key = seg.unit_key if seg is not None else None
    ev = EvidenceItem(
        evidence_id=f"ev_{idx}",
        source_image_id=asset.id,
        media_type=media_type,
        timestamp_ms=ts_ms,
        end_timestamp_ms=end_ts_ms,
        ocr_text=texts[0],
        asr_text=texts[1],
        bbox=bbox_tuple,
        segment_id=seg_id,
        unit_key=unit_key,
    )
    meta = {
        "asset_id": asset.id,
        "filename": asset.filename,
        "kind": asset.kind,
        "media_type": media_type,
        "segment_id": seg_id,
        "start_ms": ts_ms,
        "end_ms": end_ts_ms,
        "bbox": bbox,
    }
    return pil_img, ev, meta


def _load_single_evidence_asset(
    db: Session,
    store: ObjectStore,
    asset: Asset,
    generation: str,
    idx: int,
    tmp_dir: Path,
    hit_meta: dict[str, Any] | None = None,
) -> tuple[Any, EvidenceItem, dict[str, Any]] | None:
    pref_seg_id = str(hit_meta["segment_id"]) if hit_meta and hit_meta.get("segment_id") else None
    ver, seg = _resolve_exact_segment_and_version(db, asset, generation, pref_seg_id)
    if ver is None or asset.kind == "audio":
        return None
    local_path = tmp_dir / f"ev_{idx}{Path(ver.blob_key).suffix or '.jpg'}"
    store.download_to_file(ver.blob_key, local_path)
    pil_img, media_type, ts_ms, end_ts_ms, bbox = _decode_evidence_visual(asset, seg, local_path)
    texts = _load_segment_texts(db, seg)
    return _pack_evidence_result(asset, seg, idx, pil_img, media_type, ts_ms, end_ts_ms, bbox, texts)


def load_evidence_items(
    db: Session,
    store: ObjectStore,
    assets: list[Asset],
    generation: str,
    tmp_dir: Path,
    *,
    hit_meta_by_asset: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[Any], list[EvidenceItem], dict[str, dict[str, Any]]]:
    """Download media bytes pinned to exact retrieved segment/version/generation."""
    images: list[Any] = []
    evidence: list[EvidenceItem] = []
    citation_meta: dict[str, dict[str, Any]] = {}
    for idx, asset in enumerate(assets):
        hm = hit_meta_by_asset.get(asset.id) if hit_meta_by_asset else None
        if (loaded := _load_single_evidence_asset(db, store, asset, generation, idx, tmp_dir, hit_meta=hm)) is None:
            continue
        pil_img, ev, meta = loaded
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
    sel_res = runtime.evaluate_selective_gate(
        question_vi=question_vi,
        candidate_answer=resp.answer_vi,
        images=images,
        ocr_snippets=[e.ocr_text or "" for e in evidence],
        retrieval_signals=retrieval_signals,
        mean_logprob=resp.mean_logprob,
    )
    timings.selective_verify_ms = max(
        (time.perf_counter() - t_ver0) * 1000.0, float(sel_res.get("verify_latency_ms") or 0.0)
    )
    if sel_res.get("enabled") and not sel_res.get("should_answer", True):
        return "insufficient_evidence", low_conf_msg
    return resp.status, resp.answer_vi
