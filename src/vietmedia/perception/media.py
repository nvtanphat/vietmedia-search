"""Video metadata probing, shot-boundary detection, and adaptive keyframe selection."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class VideoSegment:
    """Shot-based video segment carrying representative keyframe indices and timestamps."""

    segment_id: str
    clip_id: str
    start_ms: int
    end_ms: int
    keyframe_indices: list[int]
    keyframe_timestamps_ms: list[int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_frame_deltas(frames: list[np.ndarray]) -> list[float]:
    """Compute normalized L1 color-histogram delta between consecutive RGB/BGR frames."""
    if len(frames) < 2:
        return []
    hists: list[np.ndarray] = []
    for frame in frames:
        arr = np.asarray(frame, dtype=np.uint8)
        ch_hists = [
            np.histogram(arr[..., c], bins=16, range=(0, 256))[0].astype(np.float32)
            for c in range(min(3, arr.shape[-1]))
        ]
        vec = np.concatenate(ch_hists)
        total = float(vec.sum())
        hists.append(vec / total if total > 0.0 else vec)
    return [round(float(np.abs(hists[i] - hists[i - 1]).sum()), 6) for i in range(1, len(hists))]


def detect_shot_boundaries(frames: list[np.ndarray], threshold: float = 0.65) -> list[int]:
    """Return frame indices where a visual shot change exceeds threshold."""
    deltas = compute_frame_deltas(frames)
    return [0, *(idx for idx, delta in enumerate(deltas, start=1) if delta >= threshold)]


def _parse_fps(rate: str) -> float:
    if "/" not in rate:
        return float(rate) if rate else 0.0
    num, den = rate.split("/", 1)
    return float(num) / float(den) if float(den) > 0 else 0.0


def _extract_stream_fps(vstream: dict[str, Any] | None) -> float:
    if not vstream:
        return 0.0
    rate = vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "0/1"
    return _parse_fps(str(rate))


def _parse_ffprobe_info(info: dict[str, Any]) -> dict[str, Any]:
    streams = info.get("streams") or []
    vstream: dict[str, Any] = next((s for s in streams if s.get("codec_type") == "video"), {})
    nb = str(vstream.get("nb_frames") or "")
    fmt_dur = (info.get("format") or {}).get("duration")
    dur_s = float(fmt_dur if fmt_dur is not None else vstream.get("duration", 0.0))
    return {
        "probe_backend": "ffprobe",
        "fps": round(_extract_stream_fps(vstream or None), 4),
        "duration_ms": int(round(dur_s * 1000.0)),
        "frame_count": int(nb) if nb.isdigit() else 0,
        "has_audio_stream": any(s.get("codec_type") == "audio" for s in streams),
    }


def _probe_with_ffprobe(ffprobe: str, media_path: Path) -> dict[str, Any] | None:
    cmd = [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(media_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    return _parse_ffprobe_info(json.loads(proc.stdout))


def probe_media_metadata(media_path: Path) -> dict[str, Any]:
    """Probe real media metadata (fps, duration_ms, frame_count, has_audio_stream) via ffprobe/OpenCV."""
    if not media_path.is_file():
        raise FileNotFoundError(f"Media not found: {media_path}")
    ffprobe = shutil.which("ffprobe")
    if ffprobe is not None:
        parsed = _probe_with_ffprobe(ffprobe, media_path)
        if parsed is not None:
            return parsed
    import cv2

    cap = cv2.VideoCapture(str(media_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open media for metadata probe: {media_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur_ms = int(round((frame_count / fps) * 1000.0)) if fps > 0 and frame_count > 0 else 0
    finally:
        cap.release()
    return {
        "probe_backend": "opencv_fallback",
        "fps": round(fps, 4),
        "duration_ms": dur_ms,
        "frame_count": frame_count,
        "has_audio_stream": None,
    }


def detect_audio_stream(media_path: Path) -> bool | None:
    """Return True/False if ffprobe confirms audio stream presence, else None."""
    val: bool | None = probe_media_metadata(media_path)["has_audio_stream"]
    return val


def _resolve_end_ms(end: int, fps: float, timestamps_ms: list[int] | None) -> int:
    if timestamps_ms is None:
        return int(round(((end + 1) / fps) * 1000.0))
    if end + 1 < len(timestamps_ms):
        return int(timestamps_ms[end + 1])
    if len(timestamps_ms) >= 2:
        step = max(1, int(timestamps_ms[-1] - timestamps_ms[-2]))
        return int(timestamps_ms[end]) + step
    return int(timestamps_ms[end])


def _idx_to_ms(idx: int, fps: float, timestamps_ms: list[int] | None) -> int:
    if timestamps_ms is not None:
        return int(timestamps_ms[idx])
    return int(round((idx / fps) * 1000.0))


def _validate_keyframe_inputs(
    frames: list[np.ndarray], fps: float, max_keyframes: int, timestamps_ms: list[int] | None
) -> None:
    if not frames or max_keyframes <= 0:
        raise ValueError("frames must be non-empty and max_keyframes must be positive")
    if timestamps_ms is not None and len(timestamps_ms) != len(frames):
        raise ValueError("timestamps_ms length must match frames length")
    if timestamps_ms is None and fps <= 0:
        raise ValueError("fps must be positive")


def select_adaptive_keyframes(
    frames: list[np.ndarray],
    fps: float = 1.0,
    clip_id: str = "clip",
    threshold: float = 0.65,
    max_keyframes: int = 8,
    timestamps_ms: list[int] | None = None,
) -> list[VideoSegment]:
    """Segment a video into shot-based VideoSegments with bounded adaptive keyframes."""
    _validate_keyframe_inputs(frames, fps, max_keyframes, timestamps_ms)
    boundaries = detect_shot_boundaries(frames, threshold=threshold)
    segments: list[VideoSegment] = []
    for seg_idx, start in enumerate(boundaries):
        end = boundaries[seg_idx + 1] - 1 if seg_idx + 1 < len(boundaries) else len(frames) - 1
        mid = (start + end) // 2
        segments.append(
            VideoSegment(
                segment_id=f"{clip_id}::seg{seg_idx}",
                clip_id=clip_id,
                start_ms=_idx_to_ms(start, fps, timestamps_ms),
                end_ms=_resolve_end_ms(end, fps, timestamps_ms),
                keyframe_indices=[mid],
                keyframe_timestamps_ms=[_idx_to_ms(mid, fps, timestamps_ms)],
            )
        )
    if len(segments) > max_keyframes:
        pick = [int(i * len(segments) / max_keyframes) for i in range(max_keyframes)]
        segments = [segments[i] for i in pick]
    return segments
