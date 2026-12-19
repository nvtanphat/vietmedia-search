"""Video perception & derived-feature extraction (shot detection, adaptive keyframes, OCR/ASR adapters)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class VideoSegment:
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
        # Lightweight 16-bin per-channel histogram (pure NumPy, deterministic)
        ch_hists = [np.histogram(arr[..., c], bins=16, range=(0, 256))[0].astype(np.float32) for c in range(min(3, arr.shape[-1]))]
        vec = np.concatenate(ch_hists)
        total = float(vec.sum())
        hists.append(vec / total if total > 0.0 else vec)
    return [round(float(np.abs(hists[i] - hists[i - 1]).sum()), 6) for i in range(1, len(hists))]


def detect_shot_boundaries(frames: list[np.ndarray], threshold: float = 0.65) -> list[int]:
    """Return frame indices where a visual shot change exceeds threshold."""
    deltas = compute_frame_deltas(frames)
    boundaries = [0]
    for idx, delta in enumerate(deltas, start=1):
        if delta >= threshold:
            boundaries.append(idx)
    return boundaries


def select_adaptive_keyframes(
    frames: list[np.ndarray],
    fps: float = 1.0,
    clip_id: str = "clip",
    threshold: float = 0.65,
    max_keyframes: int = 8,
) -> list[VideoSegment]:
    """Segment a video into shot-based VideoSegments with bounded adaptive keyframes.

    Uses real frame rate (fps) to derive millisecond timestamps.
    """
    if not frames:
        raise ValueError("frames must be non-empty")
    if fps <= 0:
        raise ValueError("fps must be positive")
    if max_keyframes <= 0:
        raise ValueError("max_keyframes must be positive")

    boundaries = detect_shot_boundaries(frames, threshold=threshold)
    segments: list[VideoSegment] = []
    for seg_idx, start in enumerate(boundaries):
        end = boundaries[seg_idx + 1] - 1 if seg_idx + 1 < len(boundaries) else len(frames) - 1
        mid = (start + end) // 2
        start_ms = int(round((start / fps) * 1000.0))
        end_ms = int(round(((end + 1) / fps) * 1000.0))
        mid_ms = int(round((mid / fps) * 1000.0))
        segments.append(
            VideoSegment(
                segment_id=f"{clip_id}::seg{seg_idx}",
                clip_id=clip_id,
                start_ms=start_ms,
                end_ms=end_ms,
                keyframe_indices=[mid],
                keyframe_timestamps_ms=[mid_ms],
            )
        )

    # Cap total segments/keyframes deterministically when a video has excessive cuts.
    if len(segments) > max_keyframes:
        pick = [int(i * len(segments) / max_keyframes) for i in range(max_keyframes)]
        segments = [segments[i] for i in pick]
    return segments


class VietnameseOCRAdapter:
    """Lazy-loaded PaddleOCR adapter for Vietnamese text extraction (no silent fallback)."""

    def __init__(self, lang: str = "vi") -> None:
        self.lang = lang
        self._engine: Any = None

    def load(self) -> None:
        from paddleocr import PaddleOCR  # type: ignore[import-not-found]

        self._engine = PaddleOCR(use_angle_cls=True, lang=self.lang, show_log=False)

    def extract_text(self, image_path: Path) -> list[dict[str, Any]]:
        if self._engine is None:
            raise RuntimeError("Call load() before extract_text()")
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")
        raw = self._engine.ocr(str(image_path), cls=True) or []
        spans: list[dict[str, Any]] = []
        for page in raw:
            for item in page or []:
                box, (text, score) = item[0], item[1]
                spans.append({"text": str(text).strip(), "confidence": round(float(score), 4), "polygon": box})
        return spans


class VietnameseASRAdapter:
    """Lazy-loaded Whisper/PhoWhisper adapter (checks audio presence explicitly)."""

    def __init__(self, model_id: str = "vinai/PhoWhisper-small") -> None:
        self.model_id = model_id
        self._pipe: Any = None

    def load(self) -> None:
        from transformers import pipeline

        self._pipe = pipeline("automatic-speech-recognition", model=self.model_id)

    def transcribe(self, audio_path: Path, has_audio_stream: bool | None = None) -> dict[str, Any]:
        if has_audio_stream is False:
            return {"status": "no_audio_stream", "text": "", "chunks": []}
        if self._pipe is None:
            raise RuntimeError("Call load() before transcribe()")
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        result = self._pipe(str(audio_path), return_timestamps=True)
        return {"status": "ok", "text": str(result.get("text", "")).strip(), "chunks": list(result.get("chunks", []))}
