"""PTS-accurate hierarchical video shot and keyframe extraction (zero dropped shots)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.vietmedia.perception.media import (
    VideoSegment,
    compute_frame_deltas,
    detect_shot_boundaries,
    probe_media_metadata,
)
from src.vietmedia.retrieval.engine import sample_uniform_frames_with_timestamps


@dataclass(frozen=True)
class KeyframeSample:
    """Single decoded keyframe retaining exact PTS timestamp."""

    unit_key: str
    shot_unit_key: str
    frame_idx: int
    timestamp_ms: int
    image: Any | None = None


@dataclass(frozen=True)
class VideoHierarchy:
    """Global clip frames plus lossless shot and keyframe hierarchy."""

    clip_id: str
    duration_ms: int
    global_frames: list[Any]
    global_pts_ms: list[int]
    shots: list[VideoSegment]
    keyframes: list[KeyframeSample]


def _append_if_due(
    cap: Any,
    cv2_mod: Any,
    pil_mod: Any,
    raw_idx: int,
    step_ms: float,
    next_ms: float,
    frames: list[Any],
    pts_ms: list[int],
) -> float:
    ok, bgr = cap.read()
    if not ok:
        return -1.0
    pos_ms = float(cap.get(cv2_mod.CAP_PROP_POS_MSEC) or 0.0)
    if pos_ms < next_ms and raw_idx > 0:
        return next_ms
    rgb = cv2_mod.cvtColor(bgr, cv2_mod.COLOR_BGR2RGB)
    frames.append(pil_mod.fromarray(rgb))
    pts_ms.append(max(0, int(round(pos_ms))))
    return max(next_ms + step_ms, pos_ms + step_ms)


def decode_video_frames_with_pts(
    video_path: Path,
    *,
    sample_fps: float = 1.0,
    max_frames: int = 120,
) -> tuple[list[Any], list[int], int]:
    """Sequentially decode video frames using true PTS timestamps (VFR-safe)."""
    import cv2
    from PIL import Image

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    meta = probe_media_metadata(video_path)
    dur_ms = int(meta.get("duration_ms") or 0)
    step_ms = 1000.0 / max(0.1, float(sample_fps))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    frames: list[Any] = []
    pts_ms: list[int] = []
    next_ms = 0.0
    raw_idx = 0
    try:
        while len(frames) < max_frames:
            res = _append_if_due(cap, cv2, Image, raw_idx, step_ms, next_ms, frames, pts_ms)
            if res < 0.0:
                break
            next_ms = res
            raw_idx += 1
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"No readable frames decoded from {video_path}")
    final_dur = max(dur_ms, pts_ms[-1] + int(round(step_ms)))
    return frames, pts_ms, final_dur


def _pick_shot_keyframe_indices(
    start: int,
    end: int,
    deltas: list[float],
    *,
    max_per_shot: int,
    dedup_delta: float,
) -> list[int]:
    length = end - start + 1
    if length <= 1 or max_per_shot <= 1:
        return [(start + end) // 2]
    candidates = [start, (start + end) // 2, end] if max_per_shot >= 3 else [start, end]
    kept: list[int] = []
    for idx in dict.fromkeys(candidates):
        if not kept:
            kept.append(idx)
            continue
        prev = kept[-1]
        span_delta = sum(deltas[k] for k in range(max(0, prev), min(len(deltas), idx)))
        if span_delta >= dedup_delta:
            kept.append(idx)
    return kept[:max_per_shot]


def _shot_end_ms(end: int, pts_ms: list[int], duration_ms: int) -> int:
    if end + 1 < len(pts_ms):
        return max(pts_ms[end] + 1, pts_ms[end + 1])
    return max(pts_ms[end] + 1, duration_ms)


def _assemble_shots_and_keyframes(
    clip_id: str,
    scan_frames: list[Any],
    scan_pts: list[int],
    duration_ms: int,
    deltas: list[float],
    boundaries: list[int],
    max_per_shot: int,
    dedup_delta: float,
) -> tuple[list[VideoSegment], list[KeyframeSample]]:
    shots: list[VideoSegment] = []
    keyframes: list[KeyframeSample] = []
    for s_idx, start in enumerate(boundaries):
        end = boundaries[s_idx + 1] - 1 if s_idx + 1 < len(boundaries) else len(scan_frames) - 1
        kf_idxs = _pick_shot_keyframe_indices(start, end, deltas, max_per_shot=max_per_shot, dedup_delta=dedup_delta)
        shot_key = f"shot_{s_idx}"
        shots.append(
            VideoSegment(
                f"{clip_id}::{shot_key}",
                clip_id,
                scan_pts[start],
                _shot_end_ms(end, scan_pts, duration_ms),
                kf_idxs,
                [scan_pts[i] for i in kf_idxs],
            )
        )
        for k_ord, fi in enumerate(kf_idxs):
            keyframes.append(KeyframeSample(f"kf_{s_idx}_{k_ord}", shot_key, fi, scan_pts[fi], scan_frames[fi]))
    return shots, keyframes


def build_video_hierarchy(
    video_path: Path,
    clip_id: str,
    *,
    sample_fps: float = 1.0,
    max_scan_frames: int = 120,
    shot_threshold: float = 0.65,
    max_keyframes_per_shot: int = 3,
    dedup_delta: float = 0.08,
    global_num_frames: int = 4,
) -> VideoHierarchy:
    """Build lossless shot + keyframe hierarchy plus canonical 4-frame global clip frames."""
    global_frames, global_pts = sample_uniform_frames_with_timestamps(video_path, num_frames=global_num_frames)
    scan_frames, scan_pts, duration_ms = decode_video_frames_with_pts(
        video_path, sample_fps=sample_fps, max_frames=max_scan_frames
    )
    arr_frames = [np.asarray(im) for im in scan_frames]
    deltas = compute_frame_deltas(arr_frames)
    boundaries = detect_shot_boundaries(arr_frames, threshold=shot_threshold)
    shots, keyframes = _assemble_shots_and_keyframes(
        clip_id, scan_frames, scan_pts, duration_ms, deltas, boundaries, max_keyframes_per_shot, dedup_delta
    )
    return VideoHierarchy(clip_id, duration_ms, global_frames, global_pts, shots, keyframes)
