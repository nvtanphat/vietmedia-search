"""Video perception & derived-feature extraction (shot detection, adaptive keyframes, OCR/ASR adapters)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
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
    boundaries = [0]
    for idx, delta in enumerate(deltas, start=1):
        if delta >= threshold:
            boundaries.append(idx)
    return boundaries


def probe_media_metadata(media_path: Path) -> dict[str, Any]:
    """Probe real media metadata (fps, duration_ms, frame_count, has_audio_stream) via ffprobe/OpenCV."""
    if not media_path.is_file():
        raise FileNotFoundError(f"Media not found: {media_path}")
    ffprobe = shutil.which("ffprobe")
    if ffprobe is not None:
        cmd = [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(media_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            info = json.loads(proc.stdout)
            streams = info.get("streams") or []
            has_audio = any(s.get("codec_type") == "audio" for s in streams)
            vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
            fps = 0.0
            frame_count = 0
            if vstream is not None:
                rate = str(vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "0/1")
                if "/" in rate:
                    num, den = rate.split("/", 1)
                    fps = float(num) / float(den) if float(den) > 0 else 0.0
                else:
                    fps = float(rate) if rate else 0.0
                nb = vstream.get("nb_frames")
                frame_count = int(nb) if nb and str(nb).isdigit() else 0
            dur_s = float((info.get("format") or {}).get("duration") or 0.0)
            if dur_s <= 0.0 and vstream is not None and vstream.get("duration"):
                dur_s = float(vstream["duration"])
            return {
                "probe_backend": "ffprobe",
                "fps": round(fps, 4),
                "duration_ms": int(round(dur_s * 1000.0)),
                "frame_count": frame_count,
                "has_audio_stream": has_audio,
            }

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
    return probe_media_metadata(media_path)["has_audio_stream"]


def select_adaptive_keyframes(
    frames: list[np.ndarray],
    fps: float = 1.0,
    clip_id: str = "clip",
    threshold: float = 0.65,
    max_keyframes: int = 8,
    timestamps_ms: list[int] | None = None,
) -> list[VideoSegment]:
    """Segment a video into shot-based VideoSegments with bounded adaptive keyframes.

    Prefers real decoded presentation timestamps (timestamps_ms) when supplied;
    otherwise derives millisecond timestamps from the probed frame rate (fps).
    """
    if not frames:
        raise ValueError("frames must be non-empty")
    if timestamps_ms is not None:
        if len(timestamps_ms) != len(frames):
            raise ValueError("timestamps_ms length must match frames length")
    elif fps <= 0:
        raise ValueError("fps must be positive")
    if max_keyframes <= 0:
        raise ValueError("max_keyframes must be positive")

    def _ts_ms(idx: int) -> int:
        if timestamps_ms is not None:
            return int(timestamps_ms[idx])
        return int(round((idx / fps) * 1000.0))

    boundaries = detect_shot_boundaries(frames, threshold=threshold)
    segments: list[VideoSegment] = []
    for seg_idx, start in enumerate(boundaries):
        end = boundaries[seg_idx + 1] - 1 if seg_idx + 1 < len(boundaries) else len(frames) - 1
        mid = (start + end) // 2
        start_ms = _ts_ms(start)
        if timestamps_ms is not None:
            if end + 1 < len(timestamps_ms):
                end_ms = int(timestamps_ms[end + 1])
            elif len(timestamps_ms) >= 2:
                step = max(1, int(timestamps_ms[-1] - timestamps_ms[-2]))
                end_ms = int(timestamps_ms[end]) + step
            else:
                end_ms = int(timestamps_ms[end])
        else:
            end_ms = int(round(((end + 1) / fps) * 1000.0))
        mid_ms = _ts_ms(mid)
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


def _polygon_reading_key(polygon: Any) -> tuple[float, float]:
    """Sort OCR spans top-to-bottom (row-bucketed) then left-to-right."""
    if not polygon:
        return (0.0, 0.0)
    try:
        xs = [float(pt[0]) for pt in polygon]
        ys = [float(pt[1]) for pt in polygon]
        y_center = sum(ys) / len(ys)
        return (round(y_center / 16.0), min(xs))
    except Exception:
        return (0.0, 0.0)


def format_ocr_context(
    spans: list[dict[str, Any]],
    source_image_id: str | None = None,
    min_confidence: float = 0.5,
    max_chars: int = 1200,
) -> str:
    """Build compact, reading-order OCR context preserving Vietnamese accents, numbers, and negation."""
    ordered = sorted(
        (s for s in spans if float(s.get("confidence", 0.0)) >= min_confidence),
        key=lambda s: _polygon_reading_key(s.get("polygon")),
    )
    seen: set[str] = set()
    lines: list[str] = []
    total_chars = 0
    for s in ordered:
        txt = " ".join(str(s.get("text", "")).strip().split())
        if not txt:
            continue
        key = txt.lower()
        if key in seen:
            continue
        seen.add(key)
        if total_chars + len(txt) + 1 > max_chars:
            break
        lines.append(txt)
        total_chars += len(txt) + 1
    if not lines:
        return ""
    body = " | ".join(lines)
    return f"[{source_image_id}] {body}" if source_image_id else body


def compute_ocr_cache_fingerprint(cache_path: Path) -> str:
    """Return deterministic SHA-256 fingerprint of a versioned OCR JSON/JSONL cache file."""
    if not cache_path.is_file():
        raise FileNotFoundError(f"OCR cache not found: {cache_path}")
    with cache_path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class VietnameseOCRAdapter:
    """Lazy-loaded Vietnamese OCR adapter supporting PaddleOCR and EasyOCR (no silent fallback)."""

    def __init__(self, lang: str = "vi", backend: str = "paddleocr", *, gpu: bool = True, max_side: int = 1280) -> None:
        if backend not in ("paddleocr", "easyocr"):
            raise ValueError(f"Unsupported OCR backend: {backend!r}; expected 'paddleocr' or 'easyocr'")
        self.lang = lang
        self.backend = backend
        self.gpu = gpu
        self.max_side = max_side
        self._engine: Any = None

    def load(self) -> None:
        if self.backend == "paddleocr":
            import inspect

            from paddleocr import PaddleOCR

            sig_params = inspect.signature(PaddleOCR.__init__).parameters
            if "show_log" in sig_params:
                # PaddleOCR 2.x API
                self._engine = PaddleOCR(use_angle_cls=True, lang=self.lang, show_log=False)
            else:
                # PaddleOCR 3.x / PaddleX API (show_log removed)
                kwargs: dict[str, Any] = {"lang": self.lang}
                if "use_textline_orientation" in sig_params:
                    kwargs["use_textline_orientation"] = True
                self._engine = PaddleOCR(**kwargs)
        else:
            import easyocr

            langs = ["vi", "en"] if self.lang == "vi" else [self.lang]
            self._engine = easyocr.Reader(langs, gpu=self.gpu, verbose=False)

    def extract_text(self, image_path: Path) -> list[dict[str, Any]]:
        if self._engine is None:
            raise RuntimeError("Call load() before extract_text()")
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")
        if self.backend == "paddleocr":
            if hasattr(self._engine, "predict"):
                results = list(self._engine.predict(str(image_path)) or [])
                spans: list[dict[str, Any]] = []
                for res in results:
                    data = (
                        res.json
                        if hasattr(res, "json") and isinstance(res.json, dict)
                        else (res if isinstance(res, dict) else {})
                    )
                    inner = data.get("res", data) if isinstance(data, dict) else {}
                    texts = inner.get("rec_texts") or getattr(res, "rec_texts", None) or []
                    scores = inner.get("rec_scores") or getattr(res, "rec_scores", None) or []
                    polys = inner.get("dt_polys") or inner.get("rec_polys") or getattr(res, "dt_polys", None) or []
                    for i, txt in enumerate(texts):
                        s_txt = str(txt).strip()
                        if not s_txt:
                            continue
                        sc = float(scores[i]) if i < len(scores) else 0.0
                        poly_raw = polys[i] if i < len(polys) else []
                        poly = [
                            [round(float(pt[0]), 1), round(float(pt[1]), 1)]
                            for pt in (poly_raw.tolist() if hasattr(poly_raw, "tolist") else poly_raw)
                        ]
                        spans.append({"text": s_txt, "confidence": round(sc, 4), "polygon": poly})
                return spans
            raw = self._engine.ocr(str(image_path), cls=True) or []
            spans = []
            for page in raw:
                for item in page or []:
                    box, (text, score) = item[0], item[1]
                    spans.append({"text": str(text).strip(), "confidence": round(float(score), 4), "polygon": box})
            return spans

        from PIL import Image

        im = Image.open(image_path).convert("RGB")
        orig_w, orig_h = im.size
        scale = 1.0
        if max(orig_w, orig_h) > self.max_side:
            scale = self.max_side / max(orig_w, orig_h)
            im = im.resize((max(1, int(orig_w * scale)), max(1, int(orig_h * scale))))
        raw_items = self._engine.readtext(np.asarray(im), detail=1, paragraph=False)
        spans = []
        inv = 1.0 / scale
        for box, text, score in raw_items:
            s_txt = str(text).strip()
            if not s_txt:
                continue
            orig_poly = [[round(float(pt[0]) * inv, 1), round(float(pt[1]) * inv, 1)] for pt in box]
            spans.append({"text": s_txt, "confidence": round(float(score), 4), "polygon": orig_poly})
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
        if has_audio_stream is None:
            has_audio_stream = detect_audio_stream(audio_path)
        if has_audio_stream is False:
            return {"status": "no_audio_stream", "text": "", "chunks": []}
        if self._pipe is None:
            raise RuntimeError("Call load() before transcribe()")
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        result = self._pipe(str(audio_path), return_timestamps=True)
        return {"status": "ok", "text": str(result.get("text", "")).strip(), "chunks": list(result.get("chunks", []))}
