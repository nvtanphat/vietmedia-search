"""Multi-scale temporal proposals, Soft-NMS, boundary refinement, and V3.1 moment retrieval."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.vietmedia.retrieval.temporal import TemporalProposal, temporal_iou
from src.vietmedia.retrieval.temporal_fusion import (
    TemporalEvidenceSpan,
    center_frame_embeddings,
    compute_oracle_proposal_recall,
    compute_window_contrast,
    fuse_temporal_modalities,
    smooth_temporal_scores,
)


@dataclass(frozen=True, slots=True)
class MomentConfig:
    """Canonical multi-scale moment localization parameters shared by eval and serving."""

    scales_ms: tuple[int, ...] = (16000, 32000, 48000)
    pool_method: str = "max"
    contrast_beta: float = 0.5
    smooth_kernel: int = 5
    use_shots: bool = False
    rerank_top_n: int = 12
    rerank_frames: int = 3
    rerank_weight: float = 0.8


DEFAULT_WINDOW_SCALES_MS: tuple[int, ...] = (2000, 4000, 8000, 16000)
CANONICAL_MOMENT_CONFIG = MomentConfig()

__all__ = ["CANONICAL_MOMENT_CONFIG", "DEFAULT_WINDOW_SCALES_MS", "MomentConfig", "TemporalEvidenceSpan", "center_frame_embeddings", "compute_oracle_proposal_recall", "compute_window_contrast", "fuse_temporal_modalities", "generate_multiscale_windows", "pool_window_scores", "refine_proposal_boundaries", "retrieve_multiscale_moments", "smooth_temporal_scores", "soft_temporal_nms"]  # fmt: skip


def pool_window_scores(scores: np.ndarray | list[float], *, method: str = "top_m", top_m: int = 2) -> float:
    """Pool frame similarity scores inside a temporal window without erasing short events."""
    arr = np.asarray(scores, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    if method == "mean":
        return float(arr.mean())
    if method == "max":
        return float(arr.max())
    if method == "top_m":
        m = max(1, min(int(top_m), int(arr.size)))
        return float(np.partition(arr, arr.size - m)[-m:].mean())
    raise ValueError(f"Unsupported temporal window pooling method: {method!r}")


def _window_frame_indices(pts_arr: np.ndarray, start_ms: int, end_ms: int) -> np.ndarray:
    idxs: np.ndarray = np.nonzero((pts_arr >= start_ms) & (pts_arr <= end_ms))[0]
    return idxs


def _append_scale_windows(
    out: list[TemporalProposal],
    vid: str,
    dur: int,
    pts: np.ndarray,
    scs: np.ndarray,
    scale_ms: int,
    stride_r: float,
    pool: str,
    top_m: int,
    beta: float = 0.0,
) -> None:
    stride_ms, start_ms, w_idx = max(500, int(round(scale_ms * stride_r))), 0, 0
    while start_ms < max(1, dur):
        end_ms = min(dur, start_ms + scale_ms)
        if end_ms - start_ms >= min(1000, scale_ms // 2) or w_idx == 0:
            idxs = _window_frame_indices(pts, start_ms, end_ms)
            if idxs.size > 0:
                sc = pool_window_scores(scs[idxs], method=pool, top_m=top_m) - compute_window_contrast(
                    scs, pts, idxs, beta=beta
                )
                out.append(
                    TemporalProposal(
                        vid,
                        start_ms,
                        end_ms,
                        sc,
                        f"{vid}::w_{scale_ms // 1000}s_{w_idx}",
                        "multiscale",
                        (start_ms + end_ms) // 2,
                    )
                )
        if end_ms >= dur:
            break
        start_ms, w_idx = start_ms + stride_ms, w_idx + 1


def _append_shot_proposals(
    out: list[TemporalProposal],
    video_id: str,
    shot_spans_ms: list[tuple[int, int]] | None,
    shot_scores: np.ndarray | None,
    duration_ms: int = 0,
) -> None:
    if not shot_spans_ms or shot_scores is None or len(shot_spans_ms) != len(shot_scores):
        return
    has_windows = bool(out)
    for si, (s_ms, e_ms) in enumerate(shot_spans_ms):
        span_ms = int(e_ms) - int(s_ms)
        # On static-camera videos shot detection emits one full-video span; adding it unpenalized defeats localization.
        if has_windows and duration_ms > 0 and span_ms >= duration_ms * 0.90:
            continue
        out.append(
            TemporalProposal(
                video_id,
                int(s_ms),
                max(int(s_ms) + 500, int(e_ms)),
                float(shot_scores[si]),
                f"{video_id}::shot_{si}",
                "shot",
                (int(s_ms) + int(e_ms)) // 2,
            )
        )


def generate_multiscale_windows(
    video_id: str,
    duration_ms: int,
    pts_ms: list[int],
    frame_scores: np.ndarray,
    *,
    scales_ms: tuple[int, ...] = DEFAULT_WINDOW_SCALES_MS,
    stride_ratio: float = 0.5,
    pool_method: str = "top_m",
    top_m: int = 2,
    contrast_beta: float = 0.0,
    smooth_kernel: int = 1,
    shot_spans_ms: list[tuple[int, int]] | None = None,
    shot_scores: np.ndarray | None = None,
) -> list[TemporalProposal]:
    """Generate overlapping multi-scale temporal window proposals across the full decoded timeline."""
    pts_arr = np.asarray(pts_ms, dtype=np.int64)
    scores_arr = smooth_temporal_scores(np.asarray(frame_scores, dtype=np.float32), kernel_size=smooth_kernel)
    if pts_arr.size == 0 or scores_arr.size != pts_arr.size:
        return []
    safe_dur = int(duration_ms) if duration_ms > 0 else int(pts_arr[-1]) + 1000
    out: list[TemporalProposal] = []
    for scale_ms in scales_ms:
        if scale_ms > safe_dur * 2 and out:
            continue
        _append_scale_windows(
            out, video_id, safe_dur, pts_arr, scores_arr, int(scale_ms), stride_ratio, pool_method, top_m, contrast_beta
        )
    _append_shot_proposals(out, video_id, shot_spans_ms, shot_scores, duration_ms=safe_dur)
    return out


def _soft_decay(iou: float, sigma: float, iou_threshold: float, method: str) -> float:
    return (
        (1.0 - iou if iou >= iou_threshold else 1.0)
        if method == "linear"
        else math.exp(-(iou * iou) / max(sigma, 1e-6))
    )


def _decay_candidate(
    best: TemporalProposal, cand: TemporalProposal, sigma: float, iou_thr: float, method: str
) -> TemporalProposal:
    if cand.video_id != best.video_id:
        return cand
    decay = _soft_decay(temporal_iou(best.start_ms, best.end_ms, cand.start_ms, cand.end_ms), sigma, iou_thr, method)
    sc = cand.score * decay if cand.score >= 0.0 else cand.score / max(decay, 1e-3)
    return TemporalProposal(
        cand.video_id, cand.start_ms, cand.end_ms, float(sc), cand.segment_id, cand.modality, cand.keyframe_ms
    )


def soft_temporal_nms(
    proposals: list[TemporalProposal],
    *,
    sigma: float = 0.5,
    iou_threshold: float = 0.5,
    method: str = "gaussian",
    score_floor: float = -1e9,
    top_k: int = 10,
) -> list[TemporalProposal]:
    """Apply Temporal Soft-NMS to retain adjacent distinct actions instead of hard deletion."""
    remaining = sorted(proposals, key=lambda p: (-p.score, p.video_id, p.start_ms))
    kept: list[TemporalProposal] = []
    while remaining and len(kept) < top_k:
        best = remaining.pop(0)
        if best.score < score_floor:
            break
        kept.append(best)
        updated = [_decay_candidate(best, c, sigma, iou_threshold, method) for c in remaining]
        remaining = sorted(updated, key=lambda p: (-p.score, p.video_id, p.start_ms))
    return kept


def refine_proposal_boundaries(
    proposal: TemporalProposal,
    frame_scores: np.ndarray,
    pts_ms: list[int],
    duration_ms: int,
    *,
    ratio: float = 0.85,
    min_span_ms: int = 2000,
    context_pad_ms: int = 500,
) -> TemporalProposal:
    """Coarse-to-fine span refinement trimming low-response edges inside a candidate window."""
    pts_arr, sc_arr = np.asarray(pts_ms, dtype=np.int64), np.asarray(frame_scores, dtype=np.float32)
    idxs = _window_frame_indices(pts_arr, proposal.start_ms, proposal.end_ms)
    if idxs.size < 2 or sc_arr.size != pts_arr.size:
        return proposal
    win_sc = sc_arr[idxs]
    peak_val = float(win_sc.max())
    keep = idxs[win_sc >= peak_val * ratio] if peak_val > 0.0 else np.array([], dtype=np.int64)
    if keep.size == 0:
        return proposal
    new_s = max(0, int(pts_arr[keep[0]]) - context_pad_ms)
    new_e = min(duration_ms, int(pts_arr[keep[-1]]) + context_pad_ms)
    if new_e - new_s < min_span_ms:
        center = (new_s + new_e) // 2
        new_s = max(0, center - min_span_ms // 2)
        new_e = min(duration_ms, new_s + min_span_ms)
    return TemporalProposal(
        proposal.video_id, new_s, new_e, proposal.score, proposal.segment_id, proposal.modality, proposal.keyframe_ms
    )


def _run_v2_refinement(
    raw_props: list[TemporalProposal],
    frame_scores: np.ndarray,
    frame_pts_ms: list[int],
    duration_ms: int,
    top_k: int,
    opts: dict[str, object],
) -> tuple[list[TemporalProposal], dict[str, int]]:
    fused, hits = fuse_temporal_modalities(
        raw_props,
        ocr_ranked_ids=opts.get("ocr_ranked_ids"),  # type: ignore[arg-type]
        asr_ranked_ids=opts.get("asr_ranked_ids"),  # type: ignore[arg-type]
        clap_ranked_ids=opts.get("clap_ranked_ids"),  # type: ignore[arg-type]
        ocr_spans=opts.get("ocr_spans"),  # type: ignore[arg-type]
        asr_spans=opts.get("asr_spans"),  # type: ignore[arg-type]
        clap_spans=opts.get("clap_spans"),  # type: ignore[arg-type]
        branch_weights=opts.get("branch_weights"),  # type: ignore[arg-type]
        top_k=len(raw_props),
    )
    ratio = float(opts.get("refine_ratio", 0.8))  # type: ignore[arg-type]
    duration = duration_ms if duration_ms > 0 else max((p.end_ms for p in fused), default=0)
    refined = [refine_proposal_boundaries(p, frame_scores, frame_pts_ms, duration, ratio=ratio) for p in fused]
    return soft_temporal_nms(refined, top_k=top_k), hits


def retrieve_multiscale_moments(
    *,
    video_id: str,
    duration_ms: int,
    global_score: float,
    frame_scores: np.ndarray,
    frame_pts_ms: list[int],
    mode: str = "V2",
    top_k: int = 5,
    **opts: object,
) -> tuple[list[TemporalProposal], list[TemporalProposal], dict[str, int]]:
    """Canonical V3.1 video moment retriever (V0 global, V1 multi-scale, V2 hybrid+refinement+Soft-NMS)."""
    empty_hits = {"ocr_hits": 0, "asr_hits": 0, "clap_hits": 0}
    if mode not in ("V0", "V1", "V2"):
        raise ValueError(f"Unsupported V3.1 video mode: {mode!r}")
    if mode == "V0":
        p = TemporalProposal(video_id, 0, max(1, duration_ms), float(global_score), f"{video_id}::global", "global")
        return [p], [p], empty_hits
    raw_props = generate_multiscale_windows(
        video_id,
        duration_ms,
        frame_pts_ms,
        frame_scores,
        scales_ms=opts.get("scales_ms", DEFAULT_WINDOW_SCALES_MS),  # type: ignore[arg-type]
        pool_method=str(opts.get("pool_method", "top_m")),
        top_m=int(opts.get("top_m", 2)),  # type: ignore[call-overload]
        contrast_beta=float(opts.get("contrast_beta", 0.0)),  # type: ignore[arg-type]
        smooth_kernel=int(opts.get("smooth_kernel", 1)),  # type: ignore[call-overload]
        shot_spans_ms=opts.get("shot_spans_ms"),  # type: ignore[arg-type]
        shot_scores=opts.get("shot_scores"),  # type: ignore[arg-type]
    )
    if mode == "V1":
        return soft_temporal_nms(raw_props, top_k=top_k), raw_props, empty_hits
    out_p, hits = _run_v2_refinement(raw_props, frame_scores, frame_pts_ms, duration_ms, top_k, opts)
    return out_p, raw_props, hits
