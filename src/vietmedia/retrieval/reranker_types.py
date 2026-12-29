"""Canonical multimodal reranker schemas, score cache, formatting, and modality-aware fusion."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

DEFAULT_VL_RERANKER_MODEL_ID = "Qwen/Qwen3-VL-Reranker-2B"
DEFAULT_VL_RERANKER_REVISION = "4bd860ac4f15ad1897a214615cccc700f8f71818"
VL_IMAGE_FACTOR = 32
VL_MIN_PIXELS = 4 * VL_IMAGE_FACTOR * VL_IMAGE_FACTOR
VL_MAX_PIXELS = 256 * VL_IMAGE_FACTOR * VL_IMAGE_FACTOR
VL_FRAME_MAX_PIXELS = 192 * VL_IMAGE_FACTOR * VL_IMAGE_FACTOR
DEFAULT_RERANK_INSTRUCTION = (
    "Given a Vietnamese search or question-answering query, judge whether the media evidence document "
    "contains relevant facts, visual elements, text, speech, or events needed to answer the query."
)


@dataclass(frozen=True, slots=True)
class RerankerCandidate:
    """Typed multimodal candidate passed to Qwen3-VL-Reranker-2B (no GT fields permitted)."""

    evidence_id: str
    asset_id: str
    modality: str = "image"
    ocr_text: str = ""
    asr_text: str = ""
    audio_events: tuple[str, ...] = ()
    caption: str = ""
    metadata_text: str = ""
    timestamp_ms: int | None = None
    end_timestamp_ms: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    base_score: float = 0.0
    base_rank: int = 1
    image: Any = None
    video_frames: tuple[Any, ...] = ()
    frame_timestamps_ms: tuple[int, ...] = ()
    score_type: str = "raw"

    def has_visual_evidence(self) -> bool:
        return self.image is not None or bool(self.video_frames)

    def has_text_evidence(self) -> bool:
        return bool(self.ocr_text.strip() or self.asr_text.strip() or self.audio_events or self.caption.strip())

    def has_any_evidence(self) -> bool:
        return self.has_visual_evidence() or self.has_text_evidence()


def format_candidate_document(cand: RerankerCandidate) -> str:
    """Format untrusted media text fields preserving Vietnamese diacritics, numbers, and timestamps."""
    parts: list[str] = [f"Modality: {cand.modality}"]
    if cand.timestamp_ms is not None:
        span = f"{cand.timestamp_ms}ms-{cand.end_timestamp_ms}ms" if cand.end_timestamp_ms else f"{cand.timestamp_ms}ms"
        parts.append(f"Timestamp: {span}")
    for label, val in (
        ("OCR", cand.ocr_text),
        ("ASR", cand.asr_text),
        ("Caption", cand.caption),
        ("Meta", cand.metadata_text),
    ):
        if val.strip():
            parts.append(f"{label}: {val.strip()}")
    if cand.audio_events:
        parts.append(f"AcousticEvents: {', '.join(e.strip() for e in cand.audio_events if e.strip())}")
    return "\n".join(parts)


class RerankScoreCache:
    """Thread-safe LRU cache keyed by revision, instruction, query, and candidate content hash."""

    def __init__(self, max_size: int = 1024) -> None:
        self._max_size = max(1, max_size)
        self._items: OrderedDict[str, float] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def make_key(model_revision: str, instruction: str, query: str, document: str) -> str:
        raw = f"{model_revision}\x1f{instruction}\x1f{query.strip()}\x1f{document.strip()}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> float | None:
        with self._lock:
            val = self._items.get(key)
            if val is not None:
                self._items.move_to_end(key)
            return val

    def put(self, key: str, score: float) -> None:
        with self._lock:
            self._items[key] = float(score)
            self._items.move_to_end(key)
            while len(self._items) > self._max_size:
                self._items.popitem(last=False)


def _hash_pil_bytes(img: Any) -> str:
    if img is None:
        return "none"
    if not hasattr(img, "tobytes"):
        return hashlib.sha256(repr(img).encode("utf-8")).hexdigest()[:16]
    rgb = img.convert("RGB") if hasattr(img, "convert") and img.mode != "RGB" else img
    h = hashlib.blake2b(f"{rgb.size[0]}x{rgb.size[1]}:".encode("ascii"), digest_size=16)
    h.update(rgb.tobytes())
    return h.hexdigest()


def candidate_cache_key(revision: str, inst: str, query: str, cand: RerankerCandidate) -> str:
    doc = format_candidate_document(cand)
    if cand.video_frames:
        frame_sig = ",".join(_hash_pil_bytes(f) for f in cand.video_frames)
        vis_sig = f"vid:{cand.asset_id}:{cand.frame_timestamps_ms}:{frame_sig}"
    elif cand.image is not None:
        vis_sig = f"img:{cand.asset_id}:{cand.bbox}:{_hash_pil_bytes(cand.image)}"
    else:
        vis_sig = f"txt:{cand.asset_id}"
    return RerankScoreCache.make_key(revision, inst, query, f"{cand.evidence_id}\x1f{vis_sig}\x1f{doc}")


def normalize_base_scores(candidates: list[RerankerCandidate]) -> list[float]:
    """Use scale-invariant reciprocal rank when candidates span incompatible score spaces."""
    if not candidates:
        return []
    score_spaces = {(c.score_type if c.score_type != "raw" else c.modality) for c in candidates}
    if len(score_spaces) > 1:
        return [round(1.0 / max(1, int(c.base_rank)), 6) for c in candidates]
    vals = [float(c.base_score) for c in candidates]
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        return [1.0 / max(1, c.base_rank) for c in candidates]
    return [(v - lo) / (hi - lo) for v in vals]


def _fallback_rows(
    candidates: list[RerankerCandidate], norm_base: list[float]
) -> list[tuple[RerankerCandidate, float, float | None]]:
    return [(c, round(nb, 6), None) for c, nb in zip(candidates, norm_base, strict=True)]


def ranking_sort_key(
    *, is_reranked: bool, score: float, base_rank: int = 0, evidence_id: str = ""
) -> tuple[int, float, int, str]:
    """Single canonical ordering key: reranked candidates always precede unscored ones."""
    return (0 if is_reranked else 1, -float(score), int(base_rank), evidence_id)


def _fuse_rerank_scores(
    candidates: list[RerankerCandidate],
    norm_base: list[float],
    rerank_map: dict[int, float],
    rerank_weight: float,
    base_weight: float,
) -> list[tuple[RerankerCandidate, float, float | None]]:
    """Keep reranked candidates strictly ahead of unscored candidates (never fake equivalence)."""
    w_tot = max(1e-6, rerank_weight + base_weight)
    ranked: list[tuple[RerankerCandidate, float, float | None]] = []
    for i, (cand, nb) in enumerate(zip(candidates, norm_base, strict=True)):
        rsc = rerank_map.get(i)
        fused = nb if rsc is None else (rerank_weight * rsc + base_weight * nb) / w_tot
        ranked.append((cand, round(fused, 6), rsc))
    ranked.sort(
        key=lambda row: ranking_sort_key(
            is_reranked=row[2] is not None, score=row[1], base_rank=row[0].base_rank, evidence_id=row[0].evidence_id
        )
    )
    return ranked


def _score_with_adapter(
    query: str,
    adapter: Any,
    candidates: list[RerankerCandidate],
    target_idx: list[int],
    instruction: str | None,
    fallback_on_error: bool,
) -> tuple[list[float] | None, dict[str, Any], str | None]:
    try:
        scores, meta = adapter.score_candidates(query, [candidates[i] for i in target_idx], instruction=instruction)
        return list(scores), meta, None
    except Exception as exc:
        if not fallback_on_error:
            raise RuntimeError(f"reranker_unavailable:{type(exc).__name__}:{exc}") from exc
        return None, {"rerank_used": False, "latency_ms": 0.0}, f"reranker_fallback:{type(exc).__name__}"


def rerank_modality_aware(
    query: str,
    candidates: list[RerankerCandidate],
    adapter: Any,
    *,
    instruction: str | None = None,
    rerank_weight: float = 0.75,
    base_weight: float = 0.25,
    fallback_on_error: bool = False,
) -> tuple[list[tuple[RerankerCandidate, float, float | None]], str | None, dict[str, Any]]:
    """Rerank multimodal candidates; fail closed when fallback_on_error=False."""
    if not candidates:
        return [], None, {"rerank_used": False, "cache_hits": 0, "scored_count": 0, "latency_ms": 0.0}
    norm_base = normalize_base_scores(candidates)
    target_idx = [i for i, c in enumerate(candidates) if c.has_any_evidence()]
    if adapter is None:
        if not fallback_on_error:
            raise RuntimeError("reranker_unavailable:adapter_missing")
        return _fallback_rows(candidates, norm_base), "reranker_disabled", {"rerank_used": False, "latency_ms": 0.0}
    if not target_idx:
        return (
            _fallback_rows(candidates, norm_base),
            "no_rerankable_evidence",
            {"rerank_used": False, "latency_ms": 0.0},
        )
    scores, meta, err_reason = _score_with_adapter(
        query, adapter, candidates, target_idx, instruction, fallback_on_error
    )
    if scores is None:
        return _fallback_rows(candidates, norm_base), err_reason, meta
    rerank_map = {i: sc for i, sc in zip(target_idx, scores, strict=True)}
    fused = _fuse_rerank_scores(candidates, norm_base, rerank_map, rerank_weight, base_weight)
    unscored = len(candidates) - len(target_idx)
    return fused, None, {"rerank_used": True, "unscored_count": unscored, **meta}
