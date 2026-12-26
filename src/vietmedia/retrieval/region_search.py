"""Canonical global + region + OCR image retrieval scoring and multimodal query composition."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.vietmedia.retrieval.engine import l2_normalize
from src.vietmedia.retrieval.hybrid import rrf_fuse_rankings, tokenize_vi


def compose_multimodal_query_vector(
    image_vec: np.ndarray | None,
    text_vec: np.ndarray | None,
    *,
    image_weight: float = 0.65,
    text_weight: float = 0.35,
) -> np.ndarray:
    """Compose an L2-normalized vector for I2I, region-to-image, or image+text retrieval."""
    if image_vec is None and text_vec is None:
        raise ValueError("At least one of image_vec or text_vec must be provided")
    if image_vec is not None and text_vec is None:
        return l2_normalize(np.asarray(image_vec, dtype=np.float32).reshape(1, -1))[0]
    if text_vec is not None and image_vec is None:
        return l2_normalize(np.asarray(text_vec, dtype=np.float32).reshape(1, -1))[0]
    iv = l2_normalize(np.asarray(image_vec, dtype=np.float32).reshape(1, -1))[0]
    tv = l2_normalize(np.asarray(text_vec, dtype=np.float32).reshape(1, -1))[0]
    if iv.shape != tv.shape:
        raise ValueError(f"Query vector dim mismatch: image={iv.shape} vs text={tv.shape}")
    iw = max(0.0, float(image_weight))
    tw = max(0.0, float(text_weight))
    if iw + tw <= 0.0:
        raise ValueError("Sum of image_weight and text_weight must be positive")
    combined = (iw * iv + tw * tv) / (iw + tw)
    return l2_normalize(combined.reshape(1, -1))[0]


def _best_regions_by_parent(
    region_scores: np.ndarray,
    region_parents: list[str],
    region_meta: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[float]] = {}
    for idx, parent_id in enumerate(region_parents):
        sc = float(region_scores[idx])
        grouped.setdefault(parent_id, []).append(sc)
        prev = best.get(parent_id)
        if prev is None or sc > float(prev["region_score"]):
            meta = region_meta[idx] if idx < len(region_meta) else {}
            best[parent_id] = {
                "region_score": sc,
                "region_id": meta.get("unit_key", f"region_{idx}"),
                "bbox_norm": meta.get("bbox_norm"),
            }
    for parent_id, vals in grouped.items():
        top2 = sorted(vals, reverse=True)[:2]
        best[parent_id]["top2_region_mean"] = sum(top2) / len(top2)
    return best


def _ocr_overlap(query_text: str, doc_ocr: str) -> float:
    q_toks = {t for t in tokenize_vi(query_text) if len(t) >= 2}
    if not q_toks or not doc_ocr:
        return 0.0
    d_toks = set(tokenize_vi(doc_ocr))
    return sum(1 for t in q_toks if t in d_toks) / len(q_toks)


def _pick_mode_score(
    gs: float, rs: float, rb: dict[str, Any] | None, mode: str, global_weight: float, region_weight: float
) -> tuple[float, str, Any]:
    if mode == "I0":
        return gs, "global", None
    if mode == "I1":
        return rs, (str(rb["region_id"]) if rb else "global"), (rb["bbox_norm"] if rb else None)
    use_reg = rb is not None and rs > gs
    win_unit = str(rb["region_id"]) if (rb is not None and use_reg) else "global"
    bbox = rb["bbox_norm"] if (rb is not None and use_reg) else None
    return global_weight * gs + region_weight * rs, win_unit, bbox


def _score_doc_row(
    did: str, gs: float, rb: dict[str, Any] | None, mode: str, global_weight: float, region_weight: float
) -> dict[str, Any]:
    rs = float(rb["region_score"]) if rb is not None else gs
    sc, win_unit, bbox = _pick_mode_score(gs, rs, rb, mode, global_weight, region_weight)
    t2 = float(rb["top2_region_mean"]) if rb is not None else gs
    return {
        "doc_id": did,
        "score": round(sc, 6),
        "winning_unit": win_unit,
        "bbox_norm": bbox,
        "global_score": gs,
        "region_score": rs,
        "top2_region_mean": t2,
    }


def _rank_i0_i1_i2(
    doc_ids: list[str],
    global_scores: np.ndarray,
    best_reg: dict[str, dict[str, Any]],
    mode: str,
    global_weight: float,
    region_weight: float,
) -> list[dict[str, Any]]:
    rows = [
        _score_doc_row(did, float(global_scores[idx]), best_reg.get(did), mode, global_weight, region_weight)
        for idx, did in enumerate(doc_ids)
    ]
    return sorted(rows, key=lambda r: (-float(r["score"]), str(r["doc_id"])))


def _apply_i4_light_rerank(
    rows: list[dict[str, Any]],
    query_text: str,
    ocr_by_id: dict[str, str] | None,
    rerank_top_m: int,
) -> list[dict[str, Any]]:
    head = rows[:rerank_top_m]
    tail = rows[rerank_top_m:]
    scored_head: list[dict[str, Any]] = []
    for r in head:
        did = str(r["doc_id"])
        ocr_ov = _ocr_overlap(query_text, (ocr_by_id or {}).get(did, ""))
        new_sc = (
            0.45 * float(r["global_score"])
            + 0.30 * float(r["region_score"])
            + 0.15 * float(r["top2_region_mean"])
            + 0.10 * ocr_ov
        )
        scored_head.append({**r, "score": round(new_sc, 6)})
    scored_head.sort(key=lambda r: (-float(r["score"]), str(r["doc_id"])))
    return [*scored_head, *tail]


def _fuse_with_ocr_rrf(
    rows: list[dict[str, Any]], ocr_ranked_ids: list[str], rrf_k: int, doc_count: int
) -> list[dict[str, Any]]:
    fused = rrf_fuse_rankings([[str(r["doc_id"]) for r in rows], ocr_ranked_ids], k=rrf_k, top_n=doc_count)
    by_id = {str(r["doc_id"]): r for r in rows}
    return [{**by_id[did], "score": sc} for did, sc in fused if did in by_id]


def _maybe_best_regions(
    region_scores: np.ndarray | None,
    region_parents: list[str] | None,
    region_meta: list[dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    if region_scores is None or not region_parents:
        return {}
    return _best_regions_by_parent(region_scores, region_parents, region_meta or [])


def rank_global_and_regions(
    *,
    doc_ids: list[str],
    global_scores: np.ndarray,
    region_scores: np.ndarray | None = None,
    region_parents: list[str] | None = None,
    region_meta: list[dict[str, Any]] | None = None,
    ocr_ranked_ids: list[str] | None = None,
    ocr_by_id: dict[str, str] | None = None,
    query_text: str = "",
    mode: str = "I2",
    global_weight: float = 0.6,
    region_weight: float = 0.4,
    rrf_k: int = 60,
    rerank_top_m: int = 30,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Canonical image retrieval ranker supporting I0, I1, I2, I3 (RRF+OCR), and I4 (light rerank)."""
    if mode not in ("I0", "I1", "I2", "I3", "I4"):
        raise ValueError(f"Unsupported image retrieval mode: {mode!r}")
    best_reg = _maybe_best_regions(region_scores, region_parents, region_meta)
    base_mode = "I2" if mode in ("I3", "I4") else mode
    rows = _rank_i0_i1_i2(doc_ids, global_scores, best_reg, base_mode, global_weight, region_weight)
    if mode in ("I3", "I4") and ocr_ranked_ids:
        rows = _fuse_with_ocr_rrf(rows, ocr_ranked_ids, rrf_k, len(doc_ids))
    if mode == "I4":
        rows = _apply_i4_light_rerank(rows, query_text, ocr_by_id, max(top_k, rerank_top_m))
    return rows[:top_k]
