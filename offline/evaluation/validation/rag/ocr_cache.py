"""OCR cache extraction and loading for RAG validation suites."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ..common import sha256_file


def _try_load_cached_ocr(
    cache_path: Path, gallery_ids: list[str], ocr_backend: str
) -> tuple[dict[str, str], dict[str, list[dict[str, Any]]], list[float], dict[str, Any]] | None:
    if not cache_path.is_file():
        return None
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    cached_texts = payload.get("texts", {})
    cached_spans = payload.get("spans", {})
    if not all(gid in cached_texts for gid in gallery_ids) or payload.get("backend", ocr_backend) != ocr_backend:
        return None
    return (
        {gid: cached_texts[gid] for gid in gallery_ids},
        {gid: cached_spans.get(gid, []) for gid in gallery_ids},
        list(payload.get("latencies_ms", [])),
        {
            "source": "cache_hit",
            "backend": payload.get("backend", ocr_backend),
            "cache_path": str(cache_path),
            "cache_sha256": sha256_file(cache_path),
            "index_time_s": 0.0,
            "non_empty_images": sum(1 for gid in gallery_ids if cached_texts.get(gid, "").strip()),
            "total_images": len(gallery_ids),
        },
    )


def _write_ocr_cache_payload(
    cache_path: Path,
    ocr_backend: str,
    texts: dict[str, str],
    spans_map: dict[str, list[dict[str, Any]]],
    lats_ms: list[float],
    elapsed_s: float,
) -> dict[str, Any]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "backend": ocr_backend,
                "count": len(texts),
                "texts": texts,
                "spans": spans_map,
                "latencies_ms": lats_ms,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {
        "source": "computed_once_at_index",
        "backend": ocr_backend,
        "cache_path": str(cache_path),
        "cache_sha256": sha256_file(cache_path),
        "index_time_s": elapsed_s,
        "non_empty_images": sum(1 for v in texts.values() if v.strip()),
        "total_images": len(texts),
    }


def _extract_and_write_ocr(
    gallery_ids: list[str],
    path_by_rel: dict[str, Path],
    cache_path: Path,
    ocr_backend: str,
    max_side: int,
) -> tuple[dict[str, str], dict[str, list[dict[str, Any]]], list[float], dict[str, Any]]:
    from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context

    t0 = time.perf_counter()
    adapter = VietnameseOCRAdapter(lang="vi", backend=ocr_backend, max_side=max_side)
    adapter.load()
    texts: dict[str, str] = {}
    spans_map: dict[str, list[dict[str, Any]]] = {}
    lats_ms: list[float] = []
    min_conf = 0.25 if ocr_backend == "easyocr" else 0.35
    for gid in gallery_ids:
        ti0 = time.perf_counter()
        spans = adapter.extract_text(path_by_rel[gid])
        lats_ms.append(round((time.perf_counter() - ti0) * 1000.0, 2))
        spans_map[gid] = spans
        texts[gid] = format_ocr_context(spans, min_confidence=min_conf, max_chars=2400)
    del adapter
    meta = _write_ocr_cache_payload(
        cache_path, ocr_backend, texts, spans_map, lats_ms, round(time.perf_counter() - t0, 2)
    )
    return texts, spans_map, lats_ms, meta


def build_or_load_ocr_cache(
    gallery_ids: list[str],
    path_by_rel: dict[str, Path],
    cache_path: Path,
    *,
    ocr_backend: str = "easyocr",
    max_side: int = 1280,
) -> tuple[dict[str, str], dict[str, list[dict[str, Any]]], list[float], dict[str, Any]]:
    """Index gallery images with canonical VietnameseOCRAdapter ONCE and cache with SHA-256."""
    cached = _try_load_cached_ocr(cache_path, gallery_ids, ocr_backend)
    if cached is not None:
        return cached
    return _extract_and_write_ocr(gallery_ids, path_by_rel, cache_path, ocr_backend, max_side)
