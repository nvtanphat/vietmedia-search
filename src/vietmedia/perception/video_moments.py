"""Hierarchical shot + uniform + motion-peak keyframe extraction built on video_stream."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.vietmedia.perception.media import VideoSegment, probe_media_metadata
from src.vietmedia.perception.video_stream import (
    TemporalCoverage,
    compute_temporal_coverage,
    decode_video_frames_with_coverage,
    decode_video_frames_with_pts,
    iter_video_chunks_with_pts,
)
from src.vietmedia.retrieval.engine import sample_uniform_frames_with_timestamps

__all__ = [
    "KeyframeSample",
    "TemporalCoverage",
    "VideoHierarchy",
    "build_video_hierarchy",
    "compute_temporal_coverage",
    "decode_video_frames_with_coverage",
    "decode_video_frames_with_pts",
    "iter_video_chunks_with_pts",
]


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
    """Global clip frames plus full-coverage shot and keyframe hierarchy."""

    clip_id: str
    duration_ms: int
    global_frames: list[Any]
    global_pts_ms: list[int]
    shots: list[VideoSegment]
    keyframes: list[KeyframeSample]
    coverage: TemporalCoverage | None = None


def _motion_peak_indices(start: int, end: int, deltas: list[float], motion_threshold: float) -> list[int]:
    return [
        idx
        for idx in range(start + 1, end)
        if (0 <= idx - 1 < len(deltas) and deltas[idx - 1] >= motion_threshold)
        and (idx >= len(deltas) or deltas[idx - 1] >= deltas[idx])
    ]


def _uniform_span_indices(start: int, end: int, pts_ms: list[int], stride_s: float) -> list[int]:
    stride_ms = max(500, int(round(stride_s * 1000.0)))
    kept = [start]
    for idx in range(start + 1, end + 1):
        if pts_ms[idx] - pts_ms[kept[-1]] >= stride_ms:
            kept.append(idx)
    if end not in kept:
        kept.append(end)
    return kept


def _dedup_and_cap(
    candidates: list[int], deltas: list[float], dedup_delta: float, max_per_shot: int | None
) -> list[int]:
    if dedup_delta > 0.0:
        kept: list[int] = []
        for idx in candidates:
            if not kept or sum(deltas[k] for k in range(max(0, kept[-1]), min(len(deltas), idx))) >= dedup_delta:
                kept.append(idx)
        candidates = kept
    if max_per_shot is not None and len(candidates) > max_per_shot:
        pick = [int(i * (len(candidates) - 1) / max(1, max_per_shot - 1)) for i in range(max_per_shot)]
        return list(dict.fromkeys(candidates[p] for p in pick))
    return candidates


def _pick_shot_keyframe_indices(
    start: int,
    end: int,
    deltas: list[float],
    pts_ms: list[int],
    *,
    max_per_shot: int | None,
    dedup_delta: float,
    uniform_stride_s: float | None,
    motion_threshold: float,
) -> list[int]:
    if end <= start:
        return [start]
    base = (
        _uniform_span_indices(start, end, pts_ms, uniform_stride_s)
        if uniform_stride_s
        else [start, (start + end) // 2, end]
    )
    candidates = sorted(set(base) | set(_motion_peak_indices(start, end, deltas, motion_threshold)))
    return _dedup_and_cap(candidates, deltas, dedup_delta, max_per_shot)


def _shot_end_ms(end: int, pts_ms: list[int], decoded_end_ms: int) -> int:
    if end + 1 < len(pts_ms):
        return max(pts_ms[end] + 1, pts_ms[end + 1])
    return max(pts_ms[end] + 1, decoded_end_ms)


def _frame_rgb_hist(image: Any) -> np.ndarray:
    arr = np.asarray(image, dtype=np.uint8)
    parts = [
        np.histogram(arr[..., c], bins=16, range=(0, 256))[0].astype(np.float32) for c in range(min(3, arr.shape[-1]))
    ]
    vec = np.concatenate(parts)
    tot = float(vec.sum())
    normed: np.ndarray = vec / tot if tot > 0.0 else vec
    return normed


def _stream_histograms_and_pts(
    video_path: Path, sample_fps: float, max_scan_frames: int | None, chunk_size: int = 32
) -> tuple[list[np.ndarray], list[int], TemporalCoverage]:
    probed_dur_ms = int(probe_media_metadata(video_path).get("duration_ms") or 0)
    hists: list[np.ndarray] = []
    pts_ms: list[int] = []
    for c_frames, c_pts in iter_video_chunks_with_pts(
        video_path, sample_fps=sample_fps, chunk_size=chunk_size, max_frames=max_scan_frames
    ):
        for im in c_frames:
            hists.append(_frame_rgb_hist(im))
        pts_ms.extend(c_pts)
    if not hists:
        raise RuntimeError(f"No readable frames decoded from {video_path}")
    truncated = max_scan_frames is not None and len(hists) >= max_scan_frames and probed_dur_ms > (pts_ms[-1] + 1500)
    strat = "full_pts_stream" if max_scan_frames is None else f"capped_pts_{max_scan_frames}"
    cov = compute_temporal_coverage(
        pts_ms, probed_dur_ms, sample_fps=sample_fps, truncated_by_cap=truncated, sampling_strategy=strat
    )
    return hists, pts_ms, cov


def _fetch_selected_frames(
    video_path: Path, wanted_indices: set[int], sample_fps: float, max_scan_frames: int | None, chunk_size: int = 32
) -> dict[int, Any]:
    picked: dict[int, Any] = {}
    if not wanted_indices:
        return picked
    max_needed = max(wanted_indices)
    cur_idx = 0
    for c_frames, _c_pts in iter_video_chunks_with_pts(
        video_path, sample_fps=sample_fps, chunk_size=chunk_size, max_frames=max_scan_frames
    ):
        for im in c_frames:
            if cur_idx in wanted_indices:
                picked[cur_idx] = im
            cur_idx += 1
        if cur_idx > max_needed:
            break
    return picked


def _assemble_shots_and_keyframes(
    clip_id: str,
    scan_pts: list[int],
    decoded_end_ms: int,
    deltas: list[float],
    boundaries: list[int],
    max_per_shot: int | None,
    dedup_delta: float,
    uniform_stride_s: float | None,
    motion_threshold: float,
) -> tuple[list[VideoSegment], list[KeyframeSample]]:
    shots: list[VideoSegment] = []
    keyframes: list[KeyframeSample] = []
    for s_idx, start in enumerate(boundaries):
        end = boundaries[s_idx + 1] - 1 if s_idx + 1 < len(boundaries) else len(scan_pts) - 1
        kf_idxs = _pick_shot_keyframe_indices(
            start,
            end,
            deltas,
            scan_pts,
            max_per_shot=max_per_shot,
            dedup_delta=dedup_delta,
            uniform_stride_s=uniform_stride_s,
            motion_threshold=motion_threshold,
        )
        shot_key = f"shot_{s_idx}"
        shots.append(
            VideoSegment(
                f"{clip_id}::{shot_key}",
                clip_id,
                scan_pts[start],
                _shot_end_ms(end, scan_pts, decoded_end_ms),
                kf_idxs,
                [scan_pts[i] for i in kf_idxs],
            )
        )
        for k_ord, fi in enumerate(kf_idxs):
            keyframes.append(KeyframeSample(f"kf_{s_idx}_{k_ord}", shot_key, fi, scan_pts[fi], None))
    return shots, keyframes


def build_video_hierarchy(
    video_path: Path,
    clip_id: str,
    *,
    sample_fps: float = 1.0,
    max_scan_frames: int | None = None,
    shot_threshold: float = 0.65,
    max_keyframes_per_shot: int | None = None,
    dedup_delta: float = 0.0,
    uniform_stride_s: float | None = 2.0,
    motion_threshold: float = 0.15,
    global_num_frames: int = 8,
) -> VideoHierarchy:
    """Build full-coverage shot + uniform + motion-peak keyframe hierarchy with bounded RAM streaming."""
    global_frames, global_pts = sample_uniform_frames_with_timestamps(video_path, num_frames=global_num_frames)
    hists, scan_pts, cov = _stream_histograms_and_pts(video_path, sample_fps, max_scan_frames)
    deltas = [round(float(np.abs(hists[i] - hists[i - 1]).sum()), 6) for i in range(1, len(hists))]
    boundaries = [0, *(idx for idx, delta in enumerate(deltas, start=1) if delta >= shot_threshold)]
    shots, kf_meta = _assemble_shots_and_keyframes(
        clip_id,
        scan_pts,
        cov.decoded_duration_ms,
        deltas,
        boundaries,
        max_keyframes_per_shot,
        dedup_delta,
        uniform_stride_s,
        motion_threshold,
    )
    img_map = _fetch_selected_frames(video_path, {kf.frame_idx for kf in kf_meta}, sample_fps, max_scan_frames)
    keyframes = [
        KeyframeSample(k.unit_key, k.shot_unit_key, k.frame_idx, k.timestamp_ms, img_map.get(k.frame_idx))
        for k in kf_meta
    ]
    return VideoHierarchy(clip_id, cov.duration_ms, global_frames, global_pts, shots, keyframes, coverage=cov)
