"""Typed multi-frame video, region crop, and OCR/ASR/CLAP artifact loaders for grounded QA."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import Artifact, Segment
from src.vietmedia.retrieval import sample_uniform_frames_with_timestamps


def _append_artifact_text(
    mod: str, txt: Any, ocr_parts: list[str], asr_parts: list[str], audio_labels: list[str]
) -> None:
    clean = str(txt or "").strip()
    if not clean:
        return
    if mod == "ocr":
        ocr_parts.append(clean)
    elif mod in ("asr", "transcript"):
        asr_parts.append(clean)
    else:
        audio_labels.extend(lbl.strip() for lbl in clean.split(",") if lbl.strip())


def load_segment_multimodal_texts(db: Session, seg: Segment | None) -> tuple[str | None, str | None, tuple[str, ...]]:
    """Load OCR spans, ASR transcripts, and CLAP acoustic event labels pinned to a segment."""
    if seg is None:
        return None, None, ()
    stmt = select(Artifact.modality, Artifact.text_content).where(
        Artifact.segment_id == seg.id,
        Artifact.modality.in_(("ocr", "asr", "transcript", "audio_events", "clap")),
        Artifact.text_content.is_not(None),
    )
    ocr_parts: list[str] = []
    asr_parts: list[str] = []
    audio_labels: list[str] = []
    for mod, txt in db.execute(stmt).all():
        _append_artifact_text(mod, txt, ocr_parts, asr_parts, audio_labels)
    return (" | ".join(ocr_parts) or None), (" | ".join(asr_parts) or None), tuple(dict.fromkeys(audio_labels))


def crop_region_if_present(pil_img: Any, bbox: list[float] | None) -> Any:
    """Crop normalized [x1, y1, x2, y2] region safely when present."""
    if not bbox or len(bbox) != 4:
        return pil_img
    w, h = pil_img.size
    x1, y1, x2, y2 = (max(0.0, min(1.0, float(v))) for v in bbox)
    if x2 <= x1 or y2 <= y1:
        return pil_img
    return pil_img.crop(
        (int(x1 * w), int(y1 * h), max(int(x1 * w) + 1, int(x2 * w)), max(int(y1 * h) + 1, int(y2 * h)))
    )


def _read_cap_frame_at_ms(cap: Any, cv2_mod: Any, pil_mod: Any, target_ms: int) -> tuple[Any, int] | None:
    cap.set(cv2_mod.CAP_PROP_POS_MSEC, float(max(0, target_ms)))
    ok, bgr = cap.read()
    if not ok:
        return None
    actual_ms = max(0, int(round(float(cap.get(cv2_mod.CAP_PROP_POS_MSEC) or 0.0))))
    if abs(actual_ms - target_ms) > max(2000, target_ms // 4) and actual_ms < target_ms:
        return None
    return pil_mod.fromarray(cv2_mod.cvtColor(bgr, cv2_mod.COLOR_BGR2RGB)), actual_ms


def _sample_single_midpoint(local_path: Path, start_ms: int, span_end: int) -> list[tuple[Any, int]]:
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(str(local_path))
    if not cap.isOpened():
        return []
    try:
        seeked = _read_cap_frame_at_ms(cap, cv2, Image, (start_ms + span_end) // 2)
        return [seeked] if seeked is not None and start_ms <= seeked[1] < max(start_ms + 1, span_end) else []
    finally:
        cap.release()


def _sample_span_frames(local_path: Path, start_ms: int, span_end: int, count: int) -> list[tuple[Any, int]]:
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(str(local_path))
    if not cap.isOpened():
        return []
    targets = [start_ms + int(round((i + 0.5) * (span_end - start_ms) / count)) for i in range(count)]
    out: list[tuple[Any, int]] = []
    seen_ts: set[int] = set()
    try:
        for t_ms in targets:
            seeked = _read_cap_frame_at_ms(cap, cv2, Image, t_ms)
            if seeked is not None and start_ms <= seeked[1] < span_end and seeked[1] not in seen_ts:
                out.append(seeked)
                seen_ts.add(seeked[1])
        return out
    finally:
        cap.release()


def _check_bound(seg_val: int | None, req_val: int | None, *, is_start: bool) -> int | None:
    if req_val is None:
        return seg_val
    if seg_val is not None and ((is_start and req_val < seg_val) or (not is_start and req_val > seg_val)):
        raise ValueError("segment_bounds_out_of_range")
    return req_val


def _as_opt_int(val: Any) -> int | None:
    return int(val) if val is not None else None


def _resolve_bbox(seg: Segment | None, hm: dict[str, Any]) -> list[float] | None:
    if seg is not None and seg.bbox_json:
        return list(seg.bbox_json)
    raw = hm.get("bbox")
    return list(raw) if raw else None


def resolve_hit_or_seg_bounds(
    seg: Segment | None, hit_meta: dict[str, Any] | None
) -> tuple[int | None, int | None, list[float] | None]:
    """Validate client-supplied temporal overrides against authoritative segment bounds and protect bbox."""
    hm = hit_meta or {}
    req_s, req_e = _as_opt_int(hm.get("start_ms")), _as_opt_int(hm.get("end_ms"))
    bbox = _resolve_bbox(seg, hm)
    if seg is None:
        return req_s, req_e, bbox
    out_s = _check_bound(seg.start_ms, req_s, is_start=True)
    out_e = _check_bound(seg.end_ms, req_e, is_start=False)
    if out_s is not None and out_e is not None and out_e <= out_s:
        raise ValueError("segment_bounds_out_of_range")
    return out_s, out_e, bbox


def validate_entry_bounds_before_gpu(
    db: Session, generation: str, entries: list[tuple[Any, dict[str, Any] | None]], resolve_fn: Any
) -> None:
    """Validate client-supplied QA-S segment IDs and temporal bounds before invoking any GPU reranker."""
    for asset, hm in entries:
        if not hm:
            continue
        pref_seg_id = str(hm["segment_id"]) if hm.get("segment_id") else None
        ver, seg = resolve_fn(db, asset, generation, pref_seg_id)
        if ver is None or seg is None:
            raise ValueError(f"invalid_segment_id:{pref_seg_id}" if pref_seg_id else "missing_active_segment")
        validate_segment_reference(seg, ver.duration_ms, hm)


def validate_segment_reference(seg: Segment, duration_ms: int | None, hm: dict[str, Any]) -> None:
    if hm.get("generation") not in (None, seg.generation) or hm.get("asset_version_id") not in (
        None,
        seg.asset_version_id,
    ):
        raise ValueError("stale_evidence")
    start, end, _ = resolve_hit_or_seg_bounds(seg, hm)
    if duration_ms and max(start or 0, end or 0) > duration_ms:
        raise ValueError("segment_bounds_out_of_range")


def sample_video_segment_frames(
    local_path: Path,
    start_ms: int | None,
    end_ms: int | None,
    *,
    num_frames: int = 4,
) -> list[tuple[Any, int]]:
    """Sample chronologically ordered frames with real PTS timestamps inside a located segment."""
    count = max(1, min(int(num_frames), 8))
    if start_ms is None:
        frames, pts = sample_uniform_frames_with_timestamps(local_path, num_frames=count)
        return list(zip(frames, pts, strict=True))
    span_end = end_ms if (end_ms is not None and end_ms > start_ms) else start_ms
    if count == 1 or span_end <= start_ms:
        return _sample_single_midpoint(local_path, start_ms, span_end)
    return _sample_span_frames(local_path, start_ms, span_end, count)
