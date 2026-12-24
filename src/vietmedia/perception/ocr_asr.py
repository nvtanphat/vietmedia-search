"""Vietnamese OCR and ASR adapters with reading-order formatting and cache fingerprinting."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from .media import detect_audio_stream


def _polygon_reading_key(polygon: Any) -> tuple[float, float]:
    if not polygon:
        return (0.0, 0.0)
    try:
        xs = [float(pt[0]) for pt in polygon]
        ys = [float(pt[1]) for pt in polygon]
        return (round((sum(ys) / len(ys)) / 16.0), min(xs))
    except (TypeError, ValueError, IndexError):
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
        if not txt or txt.lower() in seen:
            continue
        seen.add(txt.lower())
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


def _extract_paddle_inner(res: Any) -> dict[str, Any]:
    raw_json = getattr(res, "json", None)
    data = raw_json if isinstance(raw_json, dict) else (res if isinstance(res, dict) else {})
    inner = data.get("res", data) if isinstance(data, dict) else {}
    return inner if isinstance(inner, dict) else {}


def _format_paddle_poly(poly_raw: Any) -> list[list[float]]:
    pts = poly_raw.tolist() if hasattr(poly_raw, "tolist") else poly_raw
    return [[round(float(pt[0]), 1), round(float(pt[1]), 1)] for pt in pts]


def _first_attr(inner: dict[str, Any], res: Any, keys: tuple[str, ...]) -> Any:
    for k in keys:
        val = inner.get(k)
        if val is not None:
            return val
        attr_val = getattr(res, k, None)
        if attr_val is not None:
            return attr_val
    return ()


def _collect_paddle_spans(res: Any) -> list[dict[str, Any]]:
    inner = _extract_paddle_inner(res)
    texts = _first_attr(inner, res, ("rec_texts",))
    scores = _first_attr(inner, res, ("rec_scores",))
    polys = _first_attr(inner, res, ("dt_polys", "rec_polys"))
    spans: list[dict[str, Any]] = []
    for i, txt in enumerate(texts):
        if s_txt := str(txt).strip():
            sc = float(scores[i]) if i < len(scores) else 0.0
            poly = _format_paddle_poly(polys[i] if i < len(polys) else ())
            spans.append({"text": s_txt, "confidence": round(sc, 4), "polygon": poly})
    return spans


def _parse_paddle_v3(results: list[Any]) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    for res in results:
        spans.extend(_collect_paddle_spans(res))
    return spans


def _parse_paddle_v2(raw: list[Any]) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    for page in raw:
        for item in page or []:
            box, (text, score) = item[0], item[1]
            spans.append({"text": str(text).strip(), "confidence": round(float(score), 4), "polygon": box})
    return spans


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
        """Load the configured OCR backend engine."""
        if self.backend == "paddleocr":
            import inspect

            from paddleocr import PaddleOCR

            sig_params = inspect.signature(PaddleOCR.__init__).parameters
            if "show_log" in sig_params:
                self._engine = PaddleOCR(use_angle_cls=True, lang=self.lang, show_log=False)
            else:
                kwargs: dict[str, Any] = {"lang": self.lang}
                if "use_textline_orientation" in sig_params:
                    kwargs["use_textline_orientation"] = True
                self._engine = PaddleOCR(**kwargs)
            return
        import easyocr

        langs = ["vi", "en"] if self.lang == "vi" else [self.lang]
        self._engine = easyocr.Reader(langs, gpu=self.gpu, verbose=False)

    def _extract_easyocr(self, image_path: Path) -> list[dict[str, Any]]:
        from PIL import Image

        im = Image.open(image_path).convert("RGB")
        orig_w, orig_h = im.size
        scale = 1.0
        if max(orig_w, orig_h) > self.max_side:
            scale = self.max_side / max(orig_w, orig_h)
            im = im.resize((max(1, int(orig_w * scale)), max(1, int(orig_h * scale))))
        raw_items = self._engine.readtext(np.asarray(im), detail=1, paragraph=False)
        inv = 1.0 / scale
        spans: list[dict[str, Any]] = []
        for box, text, score in raw_items:
            s_txt = str(text).strip()
            if not s_txt:
                continue
            orig_poly = [[round(float(pt[0]) * inv, 1), round(float(pt[1]) * inv, 1)] for pt in box]
            spans.append({"text": s_txt, "confidence": round(float(score), 4), "polygon": orig_poly})
        return spans

    def extract_text(self, image_path: Path) -> list[dict[str, Any]]:
        """Extract text spans with confidence scores and bounding polygons."""
        if self._engine is None:
            raise RuntimeError("Call load() before extract_text()")
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")
        if self.backend == "paddleocr":
            if hasattr(self._engine, "predict"):
                return _parse_paddle_v3(list(self._engine.predict(str(image_path)) or []))
            return _parse_paddle_v2(self._engine.ocr(str(image_path), cls=True) or [])
        return self._extract_easyocr(image_path)


class VietnameseASRAdapter:
    """Lazy-loaded Whisper/PhoWhisper adapter (checks audio presence explicitly)."""

    def __init__(self, model_id: str = "vinai/PhoWhisper-small") -> None:
        self.model_id = model_id
        self._pipe: Any = None

    def load(self) -> None:
        from transformers import pipeline

        self._pipe = pipeline("automatic-speech-recognition", model=self.model_id)

    def transcribe(self, audio_path: Path, has_audio_stream: bool | None = None) -> dict[str, Any]:
        """Transcribe audio file when an audio stream is present."""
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
