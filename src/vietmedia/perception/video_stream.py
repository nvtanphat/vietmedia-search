"""Chunked PTS-accurate streaming video decoder and truthful temporal coverage audit."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.vietmedia.perception.media import probe_media_metadata


@dataclass(frozen=True)
class TemporalCoverage:
    """Truthful temporal coverage audit for decoded video frames."""

    duration_ms: int
    decoded_duration_ms: int
    coverage_ratio: float
    is_complete: bool
    frame_count: int
    unprocessed_ranges_ms: list[tuple[int, int]]
    sampling_strategy: str


def _read_next_due(
    cap: Any, cv2_mod: Any, pil_mod: Any, raw_idx: int, step_ms: float, next_ms: float
) -> tuple[Any, int, float] | None:
    ok, bgr = cap.read()
    if not ok:
        return None
    pos_ms = float(cap.get(cv2_mod.CAP_PROP_POS_MSEC) or 0.0)
    if pos_ms < next_ms and raw_idx > 0:
        return (None, -1, next_ms)
    rgb = cv2_mod.cvtColor(bgr, cv2_mod.COLOR_BGR2RGB)
    return (pil_mod.fromarray(rgb), max(0, int(round(pos_ms))), max(next_ms + step_ms, pos_ms + step_ms))


def _stream_cap_chunks(
    cap: Any, cv2_mod: Any, pil_mod: Any, step_ms: float, chunk_size: int, max_frames: int | None
) -> Iterator[tuple[list[Any], list[int]]]:
    frames: list[Any] = []
    pts_ms: list[int] = []
    emitted = raw_idx = 0
    next_ms = 0.0
    while max_frames is None or emitted < max_frames:
        res = _read_next_due(cap, cv2_mod, pil_mod, raw_idx, step_ms, next_ms)
        if res is None:
            break
        img, ts_ms, next_ms = res
        raw_idx += 1
        if img is None:
            continue
        frames.append(img)
        pts_ms.append(ts_ms)
        emitted += 1
        if len(frames) >= chunk_size:
            yield (list(frames), list(pts_ms))
            frames.clear()
            pts_ms.clear()
    if frames:
        yield (list(frames), list(pts_ms))


def iter_video_chunks_with_pts(
    video_path: Path, *, sample_fps: float = 1.0, chunk_size: int = 64, max_frames: int | None = None
) -> Iterator[tuple[list[Any], list[int]]]:
    """Stream video frames in bounded RAM chunks across the full timeline using true PTS (VFR-safe)."""
    import cv2
    from PIL import Image

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    step_ms = 1000.0 / max(0.05, float(sample_fps))
    try:
        yield from _stream_cap_chunks(cap, cv2, Image, step_ms, chunk_size, max_frames)
    finally:
        cap.release()


def _find_coverage_gaps(pts_ms: list[int], total_dur: int, effective_end: int, step_ms: int) -> list[tuple[int, int]]:
    gaps: list[tuple[int, int]] = []
    if pts_ms[0] > step_ms * 2:
        gaps.append((0, pts_ms[0]))
    gap_limit = max(step_ms * 3, 2000)
    for prev_ts, cur_ts in zip(pts_ms, pts_ms[1:], strict=False):
        if cur_ts - prev_ts > gap_limit:
            gaps.append((prev_ts + step_ms, cur_ts))
    if effective_end < total_dur - step_ms:
        gaps.append((effective_end, total_dur))
    return gaps


def compute_temporal_coverage(
    pts_ms: list[int],
    duration_ms: int,
    *,
    sample_fps: float = 1.0,
    truncated_by_cap: bool = False,
    sampling_strategy: str = "full_pts_stream",
) -> TemporalCoverage:
    """Measure actual decoded coverage including internal timestamp gaps without fabricating spans."""
    step_ms = max(250, int(round(1000.0 / max(0.05, float(sample_fps)))))
    if not pts_ms:
        unproc = [(0, max(1, duration_ms))] if duration_ms > 0 else []
        return TemporalCoverage(max(0, duration_ms), 0, 0.0, False, 0, unproc, sampling_strategy)
    ordered = sorted(int(t) for t in pts_ms)
    decoded_end = ordered[-1] + step_ms
    total_dur = max(duration_ms, decoded_end) if not truncated_by_cap else max(duration_ms, ordered[-1] + 1)
    effective_end = min(total_dur, decoded_end)
    unprocessed = _find_coverage_gaps(ordered, total_dur, effective_end, step_ms)
    missing_ms = sum(max(0, e - s) for s, e in unprocessed)
    covered_ms = max(0, total_dur - missing_ms)
    ratio = min(1.0, covered_ms / max(1, total_dur))
    return TemporalCoverage(
        total_dur,
        effective_end,
        round(ratio, 6),
        (not truncated_by_cap and not unprocessed),
        len(ordered),
        unprocessed,
        sampling_strategy,
    )


def decode_video_frames_with_coverage(
    video_path: Path, *, sample_fps: float = 1.0, max_frames: int | None = None, chunk_size: int = 64
) -> tuple[list[Any], list[int], int, TemporalCoverage]:
    """Decode full video (default max_frames=None) and return truthful PTS coverage audit."""
    probed_dur_ms = int(probe_media_metadata(video_path).get("duration_ms") or 0)
    frames: list[Any] = []
    pts_ms: list[int] = []
    for c_frames, c_pts in iter_video_chunks_with_pts(
        video_path, sample_fps=sample_fps, chunk_size=chunk_size, max_frames=max_frames
    ):
        frames.extend(c_frames)
        pts_ms.extend(c_pts)
    if not frames:
        raise RuntimeError(f"No readable frames decoded from {video_path}")
    truncated = max_frames is not None and len(frames) >= max_frames and probed_dur_ms > (pts_ms[-1] + 1500)
    strat = "full_pts_stream" if max_frames is None else f"capped_pts_{max_frames}"
    cov = compute_temporal_coverage(
        pts_ms, probed_dur_ms, sample_fps=sample_fps, truncated_by_cap=truncated, sampling_strategy=strat
    )
    return frames, pts_ms, cov.duration_ms, cov


def decode_video_frames_with_pts(
    video_path: Path, *, sample_fps: float = 1.0, max_frames: int | None = None
) -> tuple[list[Any], list[int], int]:
    """Decode video frames using true PTS timestamps across full video by default."""
    frames, pts_ms, final_dur, _cov = decode_video_frames_with_coverage(
        video_path, sample_fps=sample_fps, max_frames=max_frames
    )
    return frames, pts_ms, final_dur
