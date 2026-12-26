"""Reusable embedding cache and locked MSVD-Vi regression helpers for V3.1 video evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation.multimodal.moment_data import load_msvd_locked_split
from offline.evaluation.retrieval_metrics import compute_similarity_matrix, evaluate_rankings
from src.vietmedia.perception import build_video_hierarchy
from src.vietmedia.retrieval import (
    SiglipRetrievalEncoder,
    VietnameseBM25Index,
    aggregate_frame_embeddings,
    compute_oracle_proposal_recall,
    temporal_iou,
)


def try_load_msvd_cache(doc_ids: list[str], cache_npz: Path | None, split: str) -> np.ndarray | None:
    if cache_npz is None or not cache_npz.is_file():
        return None
    id_key, emb_key = ("ms_test_ids", "ms_test_embs") if split == "test" else ("ms_dev_ids", "ms_dev_embs")
    z = np.load(cache_npz, allow_pickle=False)
    if id_key not in z.files or emb_key not in z.files:
        return None
    c_map = {str(k): i for i, k in enumerate(z[id_key])}
    if not all(d in c_map for d in doc_ids):
        return None
    arr: np.ndarray = np.asarray(z[emb_key][[c_map[d] for d in doc_ids]], dtype=np.float32)
    return arr


def audit_msvd_coverage(video_paths: list[Path], sample_limit: int = 20) -> dict[str, Any]:
    existing = [vp for vp in video_paths if vp.is_file()][:sample_limit]
    cov_ratios: list[float] = []
    complete_n = total_shots = 0
    for vp in existing:
        hier = build_video_hierarchy(
            vp, vp.stem, sample_fps=1.0, max_scan_frames=None, dedup_delta=0.0, uniform_stride_s=2.0
        )
        total_shots += len(hier.shots)
        if hier.coverage is not None:
            cov_ratios.append(hier.coverage.coverage_ratio)
            complete_n += int(hier.coverage.is_complete)
    return {
        "audited_clips": len(existing),
        "mean_coverage_ratio": round(float(np.mean(cov_ratios)), 4) if cov_ratios else None,
        "complete_clips": complete_n,
        "total_shots_retained": total_shots,
    }


def run_msvd_locked_eval(
    enc: SiglipRetrievalEncoder, msvd_dir: Path | None, cache_npz: Path | None, *, split: str = "test"
) -> dict[str, Any]:
    if msvd_dir is None or not (msvd_dir / "rows.json").is_file():
        return {"status": "blocked", "reason": f"missing_msvd_rows_json_under_{msvd_dir}"}
    doc_ids, vpaths, qids, qtexts, qrels = load_msvd_locked_split(msvd_dir, split=split)
    cached = try_load_msvd_cache(doc_ids, cache_npz, split)
    g_vecs = (
        cached
        if cached is not None
        else np.stack(
            [aggregate_frame_embeddings(enc.encode_videos([vp], num_frames=4)[0], method="mean") for vp in vpaths],
            axis=0,
        )
    )
    summary, _ = evaluate_rankings(
        compute_similarity_matrix(enc.encode_texts(qtexts, batch_size=32), g_vecs), qids, doc_ids, qrels, ks=(1, 5, 10)
    )
    return {
        "status": "ok",
        "split": split,
        "num_videos": len(doc_ids),
        "num_queries": len(qids),
        "global_cache_reused": cached is not None,
        "coverage_audit": audit_msvd_coverage(vpaths),
        "metrics": summary,
    }


def _load_timeline_npz(cache_file: Path) -> tuple[Any, ...]:
    z = np.load(cache_file, allow_pickle=False)
    return (
        z["frame_embs"].astype(np.float32),
        z["pts_ms"].astype(np.int64).tolist(),
        int(z["duration_ms"]),
        float(z["coverage_ratio"]),
        bool(int(z["is_complete"])),
        z["global_emb"].astype(np.float32),
        [tuple(map(int, r)) for r in z["shot_spans"].tolist()],
        True,
    )


def encode_video_timeline(
    enc: SiglipRetrievalEncoder, vp: Path, vid: str, sample_fps: float, cache_dir: Path | None
) -> tuple[Any, ...]:
    """Encode full-coverage keyframe timeline once per video and cache compressed float16 embeddings."""
    cache_file = (cache_dir / f"{vid}_fps{sample_fps:.2f}.npz") if cache_dir else None
    if cache_file is not None and cache_file.is_file():
        return _load_timeline_npz(cache_file)
    hier = build_video_hierarchy(
        vp, vid, sample_fps=sample_fps, max_scan_frames=None, dedup_delta=0.0, uniform_stride_s=2.0
    )
    kf_vecs = enc.encode_pil_images([k.image for k in hier.keyframes], batch_size=32)
    kf_pts = [int(k.timestamp_ms) for k in hier.keyframes]
    g_emb = aggregate_frame_embeddings(enc.encode_pil_images(hier.global_frames, batch_size=16), method="mean")
    shot_spans = [(int(s.start_ms), int(s.end_ms)) for s in hier.shots]
    cov_r = hier.coverage.coverage_ratio if hier.coverage else 0.0
    is_c = hier.coverage.is_complete if hier.coverage else False
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_file,
            frame_embs=kf_vecs.astype(np.float16),
            pts_ms=np.asarray(kf_pts, dtype=np.int64),
            duration_ms=np.asarray(hier.duration_ms, dtype=np.int64),
            coverage_ratio=np.asarray(cov_r, dtype=np.float32),
            is_complete=np.asarray(int(is_c), dtype=np.int32),
            global_emb=g_emb.astype(np.float16),
            shot_spans=np.asarray(shot_spans, dtype=np.int64),
        )
    return kf_vecs, kf_pts, hier.duration_ms, cov_r, is_c, g_emb, shot_spans, False


def lexical_rank(proposals: list[Any], texts_by_id: dict[str, str] | None, query: str) -> list[str] | None:
    if not texts_by_id:
        return None
    doc_ids = [p.segment_id for p in proposals if texts_by_id.get(p.segment_id)]
    if not doc_ids:
        return None
    idx = VietnameseBM25Index(doc_ids, [texts_by_id[d] for d in doc_ids])
    return [d for d, _sc in idx.search(query, top_k=len(doc_ids))]


def best_multi_iou(pred_s: int, pred_e: int, gt_windows: list[tuple[int, int]]) -> tuple[float, int]:
    best, best_err, pred_mid = 0.0, 10**9, (pred_s + pred_e) // 2
    for gs, ge in gt_windows:
        iou = temporal_iou(pred_s, pred_e, gs, ge)
        if iou > best or (iou == best and abs(pred_mid - (gs + ge) // 2) < best_err):
            best, best_err = iou, abs(pred_mid - (gs + ge) // 2)
    return best, (best_err if best_err < 10**9 else 0)


def record_mode_stats(
    bucket: dict[str, list[Any]], props: list[Any], raw_props: list[Any], gt_wins: list[tuple[int, int]], dur_ms: int
) -> dict[str, Any]:
    ious_errs = [best_multi_iou(p.start_ms, p.end_ms, gt_wins) for p in props]
    ious = [x[0] for x in ious_errs]
    best_t1 = ious[0] if ious else 0.0
    bucket["t1"].append(best_t1)
    bucket["err"].append(ious_errs[0][1] if ious_errs else dur_ms)
    for thr, rk1, rk5 in ((0.3, "r1_03", "r5_03"), (0.5, "r1_05", "r5_05"), (0.7, "r1_07", "r5_07")):
        bucket[rk1].append(float(best_t1 >= thr))
        bucket[rk5].append(float(any(x >= thr for x in ious[:5])))
    or_rec = compute_oracle_proposal_recall(raw_props, gt_wins)
    bucket["or_05"].append(or_rec["oracle_R@0.5"])
    bucket["or_best"].append(or_rec["best_iou"])
    return {
        "top1_ms": [props[0].start_ms, props[0].end_ms] if props else [],
        "top1_iou": round(best_t1, 4),
        "r5_05": float(any(x >= 0.5 for x in ious[:5])),
    }


def summarize_bucket(b: dict[str, list[Any]]) -> dict[str, float]:
    keys = (
        ("mIoU", "t1"),
        ("R@1@IoU=0.3", "r1_03"),
        ("R@1@IoU=0.5", "r1_05"),
        ("R@1@IoU=0.7", "r1_07"),
        ("R@5@IoU=0.3", "r5_03"),
        ("R@5@IoU=0.5", "r5_05"),
        ("R@5@IoU=0.7", "r5_07"),
        ("oracle_proposal_R@0.5", "or_05"),
        ("oracle_best_mIoU", "or_best"),
    )
    out = {lbl: round(float(np.mean(b[k])), 6) for lbl, k in keys}
    out["mean_center_err_ms"] = round(float(np.mean(b["err"])), 1)
    return out
