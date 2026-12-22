"""Hierarchical multi-scale retrieval, OCR-aware regions, query-adaptive fusion, and MMR selection.

Uses locked SigLIP-2 embeddings on global images and spatially grouped OCR/tile crops.
Explicitly NOT ColPali's learned token-level MaxSim representation: these are independent
multi-scale crop embeddings aggregated cleanly to immutable parent-child EvidenceCandidates.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.vietmedia.grounding import EvidenceCandidate
from src.vietmedia.retrieval.hybrid import VietnameseBM25Index, tokenize_vi

_NUMERIC_QUERY_RE = re.compile(r"\d+(?:[.,]\d+)?%?")
_MULTI_SOURCE_CUES = (
    "so sánh",
    "các ảnh",
    "những ảnh",
    "cả hai",
    "hai ảnh",
    "ba ảnh",
    "mỗi",
    "tổng cộng",
    "chênh lệch",
    "hơn hay kém",
    "tăng hay giảm",
    "tất cả",
    "bao nhiêu",
)


@dataclass(frozen=True)
class RegionRecord:
    """Immutable child region record linked to a parent asset/image."""

    region_id: str
    parent_id: str
    asset_version: str
    bbox_norm: tuple[float, float, float, float]  # (x0, y0, x1, y1) in [0, 1]
    modality: str  # "ocr_region" | "tile_region"
    content_hash: str
    ocr_text: str
    text_density: float
    pixel_area: int


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def _clamp_box(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = box
    x0 = max(0.0, min(1.0, float(x0)))
    y0 = max(0.0, min(1.0, float(y0)))
    x1 = max(x0 + 1e-4, min(1.0, float(x1)))
    y1 = max(y0 + 1e-4, min(1.0, float(y1)))
    return (round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5))


def _region_hash(parent_id: str, asset_version: str, bbox: tuple[float, float, float, float], text: str) -> str:
    payload = f"{parent_id}|{asset_version}|{bbox[0]:.4f},{bbox[1]:.4f},{bbox[2]:.4f},{bbox[3]:.4f}|{text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def build_ocr_aware_regions(
    parent_id: str,
    image_width: int,
    image_height: int,
    ocr_spans: list[dict[str, Any]],
    *,
    asset_version: str = "v1",
    max_regions: int = 4,
    min_area_ratio: float = 0.04,
    merge_y_gap: float = 0.06,
    dedup_iou: float = 0.72,
    pad_ratio: float = 0.025,
) -> list[RegionRecord]:
    """Group spatially adjacent OCR spans into bounded, non-duplicate high-information regions.

    Falls back to bounded 2x2 overlapping tiles only when OCR boxes are sparse/absent so every
    infographic remains bounded without index explosion.
    """
    w = max(1, int(image_width))
    h = max(1, int(image_height))
    norm_spans: list[tuple[tuple[float, float, float, float], str, float]] = []
    for sp in ocr_spans:
        poly = sp.get("polygon") or sp.get("bbox")
        txt = str(sp.get("text", "")).strip()
        conf = float(sp.get("confidence", 1.0))
        if not txt or not poly or conf < 0.25:
            continue
        try:
            xs = [float(pt[0]) for pt in poly]
            ys = [float(pt[1]) for pt in poly]
            bx = _clamp_box((min(xs) / w, min(ys) / h, max(xs) / w, max(ys) / h))
            norm_spans.append((bx, txt, conf))
        except Exception:
            continue

    candidates: list[tuple[tuple[float, float, float, float], list[str], str]] = []
    if norm_spans:
        # Spatial row-band clustering: sort top-to-bottom, merge spans vertically within merge_y_gap
        # when horizontal intervals overlap or lie close together.
        norm_spans.sort(key=lambda s: (s[0][1], s[0][0]))
        groups: list[tuple[list[float], list[str]]] = []
        for bx, txt, _ in norm_spans:
            merged = False
            for gbox, gtexts in groups:
                v_gap = max(0.0, bx[1] - gbox[3], gbox[1] - bx[3])
                h_overlap = min(bx[2], gbox[2]) - max(bx[0], gbox[0])
                if v_gap <= merge_y_gap and (h_overlap >= -0.15 or (gbox[3] - gbox[1]) < 0.25):
                    gbox[0] = min(gbox[0], bx[0])
                    gbox[1] = min(gbox[1], bx[1])
                    gbox[2] = max(gbox[2], bx[2])
                    gbox[3] = max(gbox[3], bx[3])
                    gtexts.append(txt)
                    merged = True
                    break
            if not merged:
                groups.append([list(bx), [txt]])

        for gbox, gtexts in groups:
            px0, py0 = gbox[0] - pad_ratio, gbox[1] - pad_ratio
            px1, py1 = gbox[2] + pad_ratio, gbox[3] + pad_ratio
            cb = _clamp_box((px0, py0, px1, py1))
            # Expand tiny strips into readable context crops respecting min_area_ratio.
            area = (cb[2] - cb[0]) * (cb[3] - cb[1])
            if area < min_area_ratio:
                cx, cy = (cb[0] + cb[2]) / 2.0, (cb[1] + cb[3]) / 2.0
                side = max(0.28, math.sqrt(min_area_ratio))
                cb = _clamp_box((cx - side / 2.0, cy - side / 2.0, cx + side / 2.0, cy + side / 2.0))
            candidates.append((cb, gtexts, "ocr_region"))

    # Add bounded overlapping vertical bands / 2x2 tiles only when OCR yielded fewer than 2 regions.
    if len(candidates) < 2:
        tile_boxes = [
            (0.0, 0.0, 1.0, 0.55),
            (0.0, 0.45, 1.0, 1.0),
            (0.0, 0.0, 0.58, 0.58),
            (0.42, 0.42, 1.0, 1.0),
        ]
        for tb in tile_boxes:
            if len(candidates) >= max_regions:
                break
            candidates.append((_clamp_box(tb), [], "tile_region"))

    # Score candidate regions by text length * compactness, then deduplicate with IoU cap.
    def _rank_key(item: tuple[tuple[float, float, float, float], list[str], str]) -> tuple[int, float]:
        cb, txts, mod = item
        char_n = sum(len(t) for t in txts)
        return (1 if mod == "ocr_region" else 0, char_n + 1e-3 * (1.0 - (cb[2] - cb[0]) * (cb[3] - cb[1])))

    candidates.sort(key=_rank_key, reverse=True)
    selected: list[RegionRecord] = []
    for cb, txts, mod in candidates:
        if len(selected) >= max_regions:
            break
        if any(_bbox_iou(cb, r.bbox_norm) >= dedup_iou for r in selected):
            continue
        joined = " | ".join(txts)
        area_px = max(1, int(round((cb[2] - cb[0]) * w)) * int(round((cb[3] - cb[1]) * h)))
        density = round(len(joined) / max((cb[2] - cb[0]) * (cb[3] - cb[1]) * 100.0, 1.0), 4)
        chash = _region_hash(parent_id, asset_version, cb, joined)
        selected.append(
            RegionRecord(
                region_id=f"{parent_id}::r_{chash[:8]}",
                parent_id=parent_id,
                asset_version=asset_version,
                bbox_norm=cb,
                modality=mod,
                content_hash=chash,
                ocr_text=joined,
                text_density=density,
                pixel_area=area_px,
            )
        )
    return selected


def make_candidates_from_scores(
    doc_ids: list[str],
    scores: list[float],
    modality: str,
    *,
    ocr_by_id: dict[str, str] | None = None,
    region_by_id: dict[str, RegionRecord] | None = None,
    top_n: int = 10,
) -> list[EvidenceCandidate]:
    """Construct immutable rank-ordered EvidenceCandidates (score strictly travels with ID)."""
    pairs = sorted(zip(doc_ids, scores), key=lambda x: (-float(x[1]), str(x[0])))[:top_n]
    out: list[EvidenceCandidate] = []
    for rank, (did, sc) in enumerate(pairs, start=1):
        reg = region_by_id.get(did) if region_by_id else None
        parent = reg.parent_id if reg else did
        snip = (reg.ocr_text if reg else (ocr_by_id.get(did, "") if ocr_by_id else ""))[:240]
        dens = reg.text_density if reg else (round(len(snip) / 100.0, 4) if snip else 0.0)
        out.append(
            EvidenceCandidate(
                evidence_id=did,
                source_id=parent,
                score=round(float(sc), 6),
                rank=rank,
                modality=modality,
                parent_id=parent,
                region_id=reg.region_id if reg else None,
                bbox_norm=reg.bbox_norm if reg else None,
                content_hash=reg.content_hash if reg else None,
                text_snippet=snip,
                text_density=dens,
            )
        )
    return out


def aggregate_region_candidates_to_parents(
    region_candidates: list[EvidenceCandidate],
    *,
    top_n: int = 20,
) -> list[EvidenceCandidate]:
    """Aggregate fine-grained region scores to unique parent source IDs keeping best region provenance."""
    best: dict[str, EvidenceCandidate] = {}
    for cand in region_candidates:
        pid = cand.parent_id or cand.source_id
        if pid not in best or cand.score > best[pid].score:
            best[pid] = cand
    ordered = sorted(best.values(), key=lambda c: (-c.score, c.source_id))[:top_n]
    return [
        EvidenceCandidate(
            evidence_id=c.source_id,
            source_id=c.source_id,
            score=c.score,
            rank=r,
            modality="region_visual",
            parent_id=c.source_id,
            region_id=c.region_id,
            bbox_norm=c.bbox_norm,
            content_hash=c.content_hash,
            text_snippet=c.text_snippet,
            text_density=c.text_density,
        )
        for r, c in enumerate(ordered, start=1)
    ]


def _score_margin_and_entropy(cands: list[EvidenceCandidate]) -> tuple[float, float]:
    if not cands:
        return 0.0, 1.0
    vals = [max(0.0, float(c.score)) for c in cands[:10]]
    margin = float(vals[0] - vals[1]) if len(vals) > 1 else float(vals[0])
    s = sum(vals)
    if s <= 1e-9:
        return round(margin, 4), 1.0
    ps = [v / s for v in vals if v > 0.0]
    ent = -sum(p * math.log(p + 1e-12) for p in ps) / max(math.log(len(vals) + 1e-9), 1.0)
    return round(margin, 4), round(min(1.0, max(0.0, ent)), 4)


def compute_query_adaptive_weights(
    query_vi: str,
    visual_cands: list[EvidenceCandidate],
    bm25_cands: list[EvidenceCandidate],
    region_cands: list[EvidenceCandidate] | None = None,
) -> dict[str, float]:
    """GT-free query-adaptive fusion weights derived from lexical confidence, margins, entropy, and numbers."""
    q_toks = tokenize_vi(query_vi)
    has_num = bool(_NUMERIC_QUERY_RE.search(query_vi))
    q_len = len(q_toks)
    b_top = bm25_cands[0].score if bm25_cands else 0.0
    b_margin, b_ent = _score_margin_and_entropy(bm25_cands)
    v_margin, v_ent = _score_margin_and_entropy(visual_cands)

    # Strong lexical signal (high BM25 top score, low entropy, or numeric/specific infographic query).
    lex_conf = min(1.0, b_top / 12.0) * (1.0 - 0.35 * b_ent)
    if has_num:
        lex_conf = min(1.0, lex_conf + 0.18)
    if q_len >= 8:
        lex_conf = min(1.0, lex_conf + 0.10)
    vis_conf = max(0.15, (1.0 - 0.4 * v_ent) + min(0.25, v_margin))

    w_bm25 = 0.55 + 1.45 * lex_conf
    w_vis = 0.35 + 0.65 * vis_conf
    w_reg = (0.35 + 0.35 * (1.0 if has_num else 0.0)) if region_cands else 0.0
    total = w_bm25 + w_vis + w_reg
    return {
        "visual": round(w_vis / total, 4),
        "bm25": round(w_bm25 / total, 4),
        "region": round(w_reg / total, 4),
        "lexical_confidence": round(lex_conf, 4),
        "has_numeric": float(has_num),
    }


def fuse_evidence_candidates_rrf(
    rankings: dict[str, list[EvidenceCandidate]],
    weights: dict[str, float],
    *,
    rrf_k: int = 60,
    top_n: int = 10,
    modality_label: str = "rrf_hybrid",
) -> list[EvidenceCandidate]:
    """Weighted RRF over immutable EvidenceCandidates preserving best region provenance per source."""
    fused_scores: dict[str, float] = {}
    best_meta: dict[str, EvidenceCandidate] = {}
    best_meta_priority: dict[str, tuple[int, float]] = {}

    for name, cands in rankings.items():
        w = float(weights.get(name, 0.0))
        if w <= 0.0 or not cands:
            continue
        for rank, c in enumerate(cands, start=1):
            sid = c.source_id
            fused_scores[sid] = fused_scores.get(sid, 0.0) + w / (rrf_k + rank)
            # Prefer region provenance (with bbox_norm) over bare image record when available.
            prio = (1 if c.bbox_norm is not None else 0, c.score)
            if sid not in best_meta or prio > best_meta_priority[sid]:
                best_meta[sid] = c
                best_meta_priority[sid] = prio

    ordered = sorted(fused_scores.items(), key=lambda x: (-x[1], x[0]))[:top_n]
    out: list[EvidenceCandidate] = []
    for rank, (sid, sc) in enumerate(ordered, start=1):
        m = best_meta[sid]
        out.append(
            EvidenceCandidate(
                evidence_id=sid,
                source_id=sid,
                score=round(sc, 6),
                rank=rank,
                modality=modality_label,
                parent_id=sid,
                region_id=m.region_id,
                bbox_norm=m.bbox_norm,
                content_hash=m.content_hash,
                text_snippet=m.text_snippet,
                text_density=m.text_density,
            )
        )
    return out


def select_evidence_mmr(
    candidates: list[EvidenceCandidate],
    *,
    query_vi: str,
    embeddings_by_id: dict[str, np.ndarray] | None = None,
    max_images: int = 3,
    min_images: int = 1,
    lambda_diversity: float = 0.72,
    min_score_ratio: float = 0.55,
    redundancy_cosine: float = 0.96,
) -> dict[str, Any]:
    """MMR diversity and coverage-aware selection over immutable EvidenceCandidates (zero GT leakage)."""
    if not candidates:
        return {"selected": [], "dropped_redundant": [], "effective_min": 0}
    q_low = query_vi.lower()
    is_multi = any(c in q_low for c in _MULTI_SOURCE_CUES)
    eff_min = min(max_images, max(min_images, 2 if is_multi else min_images))
    top_sc = max(candidates[0].score, 1e-9)
    pool = list(candidates)
    selected: list[EvidenceCandidate] = []
    dropped: list[str] = []

    while pool and len(selected) < max_images:
        best_idx = 0
        best_mmr = -1e9
        for i, cand in enumerate(pool):
            rel = cand.score / top_sc
            max_sim = 0.0
            if selected and embeddings_by_id is not None and cand.source_id in embeddings_by_id:
                vc = embeddings_by_id[cand.source_id]
                max_sim = max(
                    float(np.dot(vc, embeddings_by_id[s.source_id]))
                    for s in selected
                    if s.source_id in embeddings_by_id
                )
            mmr = lambda_diversity * rel - (1.0 - lambda_diversity) * max_sim
            if mmr > best_mmr:
                best_mmr = mmr
                best_idx = i
        chosen = pool.pop(best_idx)
        # Drop near-duplicate once minimum coverage is satisfied.
        if selected and len(selected) >= eff_min and embeddings_by_id is not None and chosen.source_id in embeddings_by_id:
            vc = embeddings_by_id[chosen.source_id]
            max_sim = max(
                float(np.dot(vc, embeddings_by_id[s.source_id]))
                for s in selected
                if s.source_id in embeddings_by_id
            )
            if max_sim >= redundancy_cosine:
                dropped.append(chosen.source_id)
                continue
        if len(selected) >= eff_min and (chosen.score / top_sc) < min_score_ratio:
            break
        selected.append(chosen)

    return {"selected": selected, "dropped_redundant": dropped, "effective_min": eff_min}


def hierarchical_retrieve(
    query_vi: str,
    global_visual_cands: list[EvidenceCandidate],
    bm25_index: VietnameseBM25Index | None,
    region_cands: list[EvidenceCandidate] | None = None,
    *,
    mode: str = "adaptive_fusion",  # r0_visual | r1_bm25 | r2_rrf | r3_hier | r4_adaptive
    rrf_k: int = 60,
    top_n: int = 10,
    bm25_top_k: int = 20,
    ocr_by_id: dict[str, str] | None = None,
) -> tuple[list[EvidenceCandidate], dict[str, float]]:
    """Single canonical retrieval entrypoint returning immutable EvidenceCandidates + fusion weights."""
    if mode == "r0_visual":
        return global_visual_cands[:top_n], {"visual": 1.0, "bm25": 0.0, "region": 0.0}

    bm25_cands: list[EvidenceCandidate] = []
    if bm25_index is not None:
        hits = bm25_index.search(query_vi, top_k=bm25_top_k)
        bm25_cands = make_candidates_from_scores(
            [d for d, _ in hits], [s for _, s in hits], "ocr_bm25", ocr_by_id=ocr_by_id, top_n=bm25_top_k
        )
    if mode == "r1_bm25":
        return bm25_cands[:top_n], {"visual": 0.0, "bm25": 1.0, "region": 0.0}

    parent_reg_cands = aggregate_region_candidates_to_parents(region_cands, top_n=bm25_top_k) if region_cands else []
    if mode == "r2_rrf":
        w = {"visual": 0.5, "bm25": 0.5, "region": 0.0}
        return (
            fuse_evidence_candidates_rrf({"visual": global_visual_cands, "bm25": bm25_cands}, w, rrf_k=rrf_k, top_n=top_n, modality_label="rrf_hybrid"),
            w,
        )
    if mode == "r3_hier":
        w = {"visual": 0.35, "bm25": 0.45, "region": 0.20} if parent_reg_cands else {"visual": 0.45, "bm25": 0.55, "region": 0.0}
        return (
            fuse_evidence_candidates_rrf(
                {"visual": global_visual_cands, "bm25": bm25_cands, "region": parent_reg_cands},
                w,
                rrf_k=rrf_k,
                top_n=top_n,
                modality_label="region_hierarchical",
            ),
            w,
        )
    # r4_adaptive / default
    w_info = compute_query_adaptive_weights(query_vi, global_visual_cands, bm25_cands, parent_reg_cands)
    w = {"visual": w_info["visual"], "bm25": w_info["bm25"], "region": w_info["region"]}
    fused = fuse_evidence_candidates_rrf(
        {"visual": global_visual_cands, "bm25": bm25_cands, "region": parent_reg_cands},
        w,
        rrf_k=rrf_k,
        top_n=top_n,
        modality_label="adaptive_fusion",
    )
    return fused, w_info
