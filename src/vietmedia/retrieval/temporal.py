"""Canonical video moment retrieval, temporal NMS, local aggregation, and sequential event DP."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.vietmedia.retrieval.hybrid import rrf_fuse_rankings


@dataclass(frozen=True)
class TemporalProposal:
    """Localized temporal video moment proposal."""

    video_id: str
    start_ms: int
    end_ms: int
    score: float
    segment_id: str
    modality: str
    keyframe_ms: int | None = None


def temporal_iou(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    """Compute 1D temporal Intersection-over-Union in [0, 1]."""
    inter = max(0, min(a_end, b_end) - max(a_start, b_start))
    union = max(a_end, b_end) - min(a_start, b_start)
    return float(inter / union) if union > 0 else 0.0


def temporal_nms(
    proposals: list[TemporalProposal],
    *,
    iou_threshold: float = 0.5,
    top_k: int = 10,
) -> list[TemporalProposal]:
    """Suppress overlapping lower-scoring proposals within the same video."""
    ordered = sorted(proposals, key=lambda p: (-p.score, p.video_id, p.start_ms))
    kept: list[TemporalProposal] = []
    for cand in ordered:
        if len(kept) >= top_k:
            break
        suppressed = any(
            k.video_id == cand.video_id
            and temporal_iou(k.start_ms, k.end_ms, cand.start_ms, cand.end_ms) >= iou_threshold
            for k in kept
        )
        if not suppressed:
            kept.append(cand)
    return kept


def local_temporal_aggregate(
    scores: np.ndarray,
    timestamps_ms: list[int],
    *,
    window_ms: int = 4000,
) -> np.ndarray:
    """Smooth frame scores with a Gaussian kernel inside window_ms to suppress single-frame noise."""
    arr: np.ndarray = np.asarray(scores, dtype=np.float32)
    if arr.size <= 1 or len(timestamps_ms) != arr.size or window_ms <= 0:
        copied: np.ndarray = arr.copy()
        return copied
    sigma = max(1.0, window_ms * 0.5)
    out: np.ndarray = np.zeros_like(arr)
    for i, ti in enumerate(timestamps_ms):
        w_sum = 0.0
        val = 0.0
        for j, tj in enumerate(timestamps_ms):
            dist = abs(ti - tj)
            if dist <= window_ms:
                w = math.exp(-0.5 * (dist / sigma) ** 2)
                w_sum += w
                val += w * float(arr[j])
        out[i] = val / max(w_sum, 1e-6)
    return out


def _refine_span_around_peak(
    peak_idx: int,
    scores: np.ndarray,
    timestamps_ms: list[int],
    duration_ms: int,
    *,
    ratio: float = 0.85,
) -> tuple[int, int]:
    thresh = float(scores[peak_idx]) * ratio
    left = peak_idx
    while left > 0 and float(scores[left - 1]) >= thresh:
        left -= 1
    right = peak_idx
    while right + 1 < len(scores) and float(scores[right + 1]) >= thresh:
        right += 1
    pad = max(500, int(round((timestamps_ms[right] - timestamps_ms[left]) * 0.1))) if right > left else 2000
    start_ms = max(0, timestamps_ms[left] - pad)
    end_ms = min(max(duration_ms, start_ms + 1000), timestamps_ms[right] + pad)
    return start_ms, end_ms


def _proposals_from_keyframes(
    video_id: str,
    scores: np.ndarray,
    timestamps_ms: list[int],
    duration_ms: int,
    *,
    half_win_ms: int = 2500,
    refine: bool = False,
    modality: str = "keyframe",
) -> list[TemporalProposal]:
    out: list[TemporalProposal] = []
    for idx, ts in enumerate(timestamps_ms):
        if refine:
            s_ms, e_ms = _refine_span_around_peak(idx, scores, timestamps_ms, duration_ms)
        else:
            s_ms = max(0, ts - half_win_ms)
            e_ms = min(max(duration_ms, s_ms + 1000), ts + half_win_ms)
        out.append(TemporalProposal(video_id, s_ms, e_ms, float(scores[idx]), f"{video_id}::kf_{idx}", modality, ts))
    return out


def _proposals_from_shots(
    video_id: str, shot_scores: np.ndarray, shots: list[tuple[int, int]], *, modality: str = "shot"
) -> list[TemporalProposal]:
    return [
        TemporalProposal(video_id, s, e, float(shot_scores[i]), f"{video_id}::shot_{i}", modality, (s + e) // 2)
        for i, (s, e) in enumerate(shots)
    ]


def _fused_lex_item(p: TemporalProposal, score: float, matched_lex: set[str]) -> TemporalProposal:
    mod = "hybrid_moment" if p.segment_id in matched_lex else p.modality
    return TemporalProposal(p.video_id, p.start_ms, p.end_ms, score, p.segment_id, mod, p.keyframe_ms)


def _apply_lexical_rrf(
    proposals: list[TemporalProposal],
    ocr_ranked: list[str] | None,
    asr_ranked: list[str] | None,
    *,
    rrf_k: int = 60,
) -> list[TemporalProposal]:
    rankings = [[p.segment_id for p in sorted(proposals, key=lambda x: -x.score)]]
    rankings.extend(r for r in (ocr_ranked, asr_ranked) if r)
    if len(rankings) == 1:
        return proposals
    fused = rrf_fuse_rankings(rankings, k=rrf_k, top_n=len(proposals))
    by_id = {p.segment_id: p for p in proposals}
    matched = set(ocr_ranked or ()) | set(asr_ranked or ())
    return [_fused_lex_item(by_id[sid], sc, matched) for sid, sc in fused if sid in by_id]


def _build_hierarchical_proposals(
    video_id: str,
    duration_ms: int,
    global_score: float,
    kf_scores: np.ndarray,
    kf_pts: list[int],
    shot_scores: np.ndarray,
    shot_spans: list[tuple[int, int]],
    refine: bool,
) -> list[TemporalProposal]:
    smoothed = local_temporal_aggregate(kf_scores, kf_pts)
    kf_props = _proposals_from_keyframes(video_id, smoothed, kf_pts, duration_ms, refine=refine, modality="hier_kf")
    blended = [
        TemporalProposal(
            p.video_id,
            p.start_ms,
            p.end_ms,
            0.75 * p.score + 0.25 * global_score,
            p.segment_id,
            p.modality,
            p.keyframe_ms,
        )
        for p in kf_props
    ]
    return [
        *blended,
        *_proposals_from_shots(video_id, 0.7 * shot_scores + 0.3 * global_score, shot_spans, modality="hier_shot"),
    ]


def _dispatch_moment_mode(
    video_id: str,
    duration_ms: int,
    global_score: float,
    kf_scores: np.ndarray,
    kf_pts: list[int],
    shot_scores: np.ndarray,
    shot_spans: list[tuple[int, int]],
    ocr_ids: list[str] | None,
    asr_ids: list[str] | None,
    mode: str,
) -> list[TemporalProposal]:
    if mode == "V1":
        return _proposals_from_keyframes(video_id, kf_scores, kf_pts, duration_ms)
    if mode == "V2":
        return _proposals_from_shots(video_id, shot_scores, shot_spans)
    props = _build_hierarchical_proposals(
        video_id, duration_ms, global_score, kf_scores, kf_pts, shot_scores, shot_spans, mode == "V5"
    )
    return _apply_lexical_rrf(props, ocr_ids, asr_ids) if mode in ("V4", "V5") else props


def retrieve_video_moments(
    *,
    video_id: str,
    duration_ms: int,
    global_score: float,
    keyframe_scores: np.ndarray,
    keyframe_pts_ms: list[int],
    shot_scores: np.ndarray,
    shot_spans_ms: list[tuple[int, int]],
    ocr_ranked_ids: list[str] | None = None,
    asr_ranked_ids: list[str] | None = None,
    mode: str = "V3",
    iou_threshold: float = 0.5,
    top_k: int = 5,
) -> list[TemporalProposal]:
    """Canonical video moment retriever covering V0-V5 ablation modes."""
    if mode not in ("V0", "V1", "V2", "V3", "V4", "V5"):
        raise ValueError(f"Unsupported video moment mode: {mode!r}")
    if mode == "V0":
        return [
            TemporalProposal(video_id, 0, max(1, duration_ms), float(global_score), f"{video_id}::global", "global")
        ]
    props = _dispatch_moment_mode(
        video_id,
        duration_ms,
        float(global_score),
        keyframe_scores,
        keyframe_pts_ms,
        shot_scores,
        shot_spans_ms,
        ocr_ranked_ids,
        asr_ranked_ids,
        mode,
    )
    return temporal_nms(props, iou_threshold=iou_threshold, top_k=top_k)


def _best_prev_state(
    prev_dp: list[float],
    timestamps_ms: list[int],
    cur_idx: int,
    min_gap_ms: int,
    max_gap_ms: int,
) -> tuple[float, int]:
    best_val = -1e9
    best_prev = -1
    t_cur = timestamps_ms[cur_idx]
    for p_idx in range(cur_idx):
        gap = t_cur - timestamps_ms[p_idx]
        if min_gap_ms <= gap <= max_gap_ms and prev_dp[p_idx] > best_val:
            best_val, best_prev = prev_dp[p_idx], p_idx
    return best_val, best_prev


def _fill_dp_table(
    scores: list[np.ndarray], ts: list[int], min_gap_ms: int, max_gap_ms: int
) -> tuple[list[list[float]], list[list[int]]]:
    m, n = len(scores), len(ts)
    dp: list[list[float]] = [[-1e9] * n for _ in range(m)]
    back: list[list[int]] = [[-1] * n for _ in range(m)]
    dp[0] = [float(scores[0][j]) for j in range(n)]
    for step in range(1, m):
        for j in range(step, n):
            prev_val, prev_idx = _best_prev_state(dp[step - 1], ts, j, min_gap_ms, max_gap_ms)
            if prev_idx >= 0:
                dp[step][j], back[step][j] = prev_val + float(scores[step][j]), prev_idx
    return dp, back


def search_sequential_events(
    event_score_rows: list[np.ndarray],
    timestamps_ms: list[int],
    *,
    min_gap_ms: int = 500,
    max_gap_ms: int = 30000,
) -> list[tuple[list[int], float]]:
    """Find ordered multi-event timeline chains t_1 < t_2 < ... < t_m via deterministic DP."""
    m, n = len(event_score_rows), len(timestamps_ms)
    if m == 0 or n < m:
        return []
    dp, back = _fill_dp_table(event_score_rows, timestamps_ms, min_gap_ms, max_gap_ms)
    best_end = max(range(n), key=lambda j: dp[m - 1][j])
    if dp[m - 1][best_end] <= -1e8:
        return []
    chain: list[int] = []
    cur = best_end
    for step in range(m - 1, -1, -1):
        chain.append(timestamps_ms[cur])
        cur = back[step][cur]
    chain.reverse()
    return [(chain, round(dp[m - 1][best_end] / m, 6))]
