"""Rank-space multimodal fusion and oracle proposal recall for multi-scale video moments."""

from __future__ import annotations

from dataclasses import replace
from math import isfinite

import numpy as np

from src.vietmedia.retrieval.fusion import fuse_multimodal_rankings
from src.vietmedia.retrieval.reranker_types import RerankerCandidate
from src.vietmedia.retrieval.temporal import TemporalProposal, temporal_iou


def normalize_branch_scores(scores: list[float] | np.ndarray) -> np.ndarray:
    """Min-max normalize heterogeneous branch scores safely into [0, 1]."""
    arr: np.ndarray = np.asarray(scores, dtype=np.float32)
    if arr.size == 0:
        return arr
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo <= 1e-8:
        zeros: np.ndarray = np.zeros_like(arr)
        return zeros
    scaled: np.ndarray = (arr - lo) / (hi - lo)
    return scaled


def _collect_branches(
    visual_ids: list[str], ocr_ids: list[str] | None, asr_ids: list[str] | None, clap_ids: list[str] | None
) -> tuple[dict[str, list[str]], dict[str, int]]:
    branches: dict[str, list[str]] = {"visual_vi": visual_ids}
    vis_set = set(visual_ids)
    for name, ranked in (("ocr_bm25", ocr_ids), ("asr_bm25", asr_ids), ("audio_clap", clap_ids)):
        if ranked:
            branches[name] = list(ranked)
    hits = {
        "ocr_hits": len(vis_set & set(ocr_ids or ())),
        "asr_hits": len(vis_set & set(asr_ids or ())),
        "clap_hits": len(vis_set & set(clap_ids or ())),
    }
    return branches, hits


def fuse_temporal_modalities(
    proposals: list[TemporalProposal],
    *,
    ocr_ranked_ids: list[str] | None = None,
    asr_ranked_ids: list[str] | None = None,
    clap_ranked_ids: list[str] | None = None,
    branch_weights: dict[str, float] | None = None,
    method: str = "query_adaptive",
    rrf_k: int = 60,
    top_k: int = 10,
) -> tuple[list[TemporalProposal], dict[str, int]]:
    """Fuse visual temporal proposals with OCR/ASR/CLAP rankings strictly in rank space."""
    visual_ids = [p.segment_id for p in sorted(proposals, key=lambda x: -x.score)]
    branches, hits = _collect_branches(visual_ids, ocr_ranked_ids, asr_ranked_ids, clap_ranked_ids)
    if len(branches) == 1:
        return sorted(proposals, key=lambda x: -x.score)[:top_k], hits
    fused = fuse_multimodal_rankings(
        branches, method=method, branch_weights=branch_weights, rrf_k=rrf_k, top_k=max(top_k, len(proposals))
    )
    by_id = {p.segment_id: p for p in proposals}
    out = [
        TemporalProposal(
            by_id[sid].video_id,
            by_id[sid].start_ms,
            by_id[sid].end_ms,
            sc,
            sid,
            "hybrid_moment",
            by_id[sid].keyframe_ms,
        )
        for sid, sc in fused
        if sid in by_id
    ]
    return out[:top_k], hits


def center_frame_embeddings(frame_embs: np.ndarray, *, alpha: float = 1.0) -> np.ndarray:
    """Subtract video-level mean embedding to suppress static-camera background dominance, then L2-normalize."""
    arr: np.ndarray = np.asarray(frame_embs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 2 or alpha <= 0.0:
        return arr
    centered = arr - float(alpha) * arr.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=-1, keepdims=True)
    safe: np.ndarray = np.divide(centered, np.maximum(norms, 1e-8))
    return safe


def smooth_temporal_scores(scores: np.ndarray, *, kernel_size: int = 3) -> np.ndarray:
    """Apply lightweight Gaussian temporal smoothing to reduce single-frame jitter."""
    arr: np.ndarray = np.asarray(scores, dtype=np.float32)
    if kernel_size <= 1 or arr.size < 3:
        return arr
    if kernel_size >= 5:
        kern = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
    else:
        kern = np.array([1.0, 2.0, 1.0], dtype=np.float32) / 4.0
    pad = kern.size // 2
    padded = np.pad(arr, pad_width=pad, mode="edge")
    out: np.ndarray = np.convolve(padded, kern, mode="valid")
    return out


def compute_window_contrast(
    scores_arr: np.ndarray, pts_arr: np.ndarray, in_idxs: np.ndarray, *, beta: float = 0.0
) -> float:
    """Return outside-window background subtraction penalty weighted by beta."""
    if beta <= 0.0 or in_idxs.size == 0 or in_idxs.size >= scores_arr.size:
        return 0.0
    mask = np.ones(pts_arr.shape[0], dtype=bool)
    mask[in_idxs] = False
    return float(beta) * float(scores_arr[mask].mean())


def compute_oracle_proposal_recall(
    proposals: list[TemporalProposal],
    gt_intervals_ms: list[tuple[int, int]],
    *,
    iou_thresholds: tuple[float, ...] = (0.3, 0.5, 0.7),
) -> dict[str, float]:
    """Compute best achievable proposal IoU against any valid GT interval to isolate proposal vs ranking errors."""
    if not proposals or not gt_intervals_ms:
        return {"best_iou": 0.0, **{f"oracle_R@{t}": 0.0 for t in iou_thresholds}}
    best_iou = max(temporal_iou(p.start_ms, p.end_ms, gs, ge) for p in proposals for gs, ge in gt_intervals_ms)
    return {"best_iou": round(best_iou, 6), **{f"oracle_R@{t}": float(best_iou >= t) for t in iou_thresholds}}


def apply_moment_ranking(
    proposals: list[TemporalProposal], ranked: list[tuple[RerankerCandidate, float, float | None]]
) -> list[TemporalProposal]:
    """Preserve the model's tie order and fused scores only for a complete scored shortlist."""
    by_id = {p.segment_id: p for p in proposals}
    scored = {c.evidence_id for c, f, r in ranked if r is not None and isfinite(r) and isfinite(f)}
    if len(ranked) != len(proposals) or len(scored) != len(proposals) or scored != by_id.keys():
        raise RuntimeError("reranker_unavailable:incomplete_moment_scores")
    return [replace(by_id[c.evidence_id], score=float(f)) for c, f, _ in ranked]
