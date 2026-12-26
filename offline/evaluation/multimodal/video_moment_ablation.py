"""GATE V3-3 ablation: MSVD-Vi clip regression (.avi/.mp4) + V0-V5 real timestamped moment retrieval."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation.multimodal.common import paired_bootstrap_ci, peak_vram_mb, write_v3_report
from offline.evaluation.multimodal.moment_data import (
    VIDEO_EXTS,
    download_moment_assets,
    index_msvd_captions,
    load_local_moment_assets,
    probe_moment_dataset,
    resolve_moment_targets,
)
from offline.evaluation.retrieval_metrics import compute_similarity_matrix, evaluate_rankings
from src.vietmedia.config import ReleaseLock
from src.vietmedia.perception import build_video_hierarchy
from src.vietmedia.retrieval import (
    SiglipRetrievalEncoder,
    aggregate_frame_embeddings,
    retrieve_video_moments,
    temporal_iou,
)

_MOMENT_MODES = ("V0", "V1", "V2", "V3", "V4", "V5")


def _collect_videos(root: Path, limit: int) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)[:limit]


def _encode_msvd_videos(
    enc: SiglipRetrievalEncoder, vids: list[Path], cap_by_vid: dict[str, list[str]]
) -> tuple[list[str], list[np.ndarray], list[str], dict[str, set[str]], int, bool]:
    doc_ids, global_vecs, queries, qrels = [], [], [], {}
    shots_total, zero_drops = 0, True
    for vp in vids:
        caps = cap_by_vid.get(vp.stem, [])
        if not caps:
            continue
        hier = build_video_hierarchy(vp, vp.stem, sample_fps=1.0, max_scan_frames=32, global_num_frames=4)
        shots_total += len(hier.shots)
        zero_drops = zero_drops and bool(hier.shots)
        global_vecs.append(aggregate_frame_embeddings(enc.encode_pil_images(hier.global_frames), method="mean"))
        doc_ids.append(vp.stem)
        for cap in caps[:5]:
            qrels[f"q_{len(queries)}"] = {vp.stem}
            queries.append(cap)
    return doc_ids, global_vecs, queries, qrels, shots_total, zero_drops


def _run_msvd_regression(
    enc: SiglipRetrievalEncoder, work_dir: Path, msvd_dir: Path | None, max_videos: int
) -> dict[str, Any]:
    if msvd_dir is None or not msvd_dir.is_dir():
        from huggingface_hub import snapshot_download

        msvd_dir = work_dir / "msvd_vi"
        snapshot_download(
            repo_id="NTQAI/MSVD-Video-Captioning-Vi",
            repo_type="dataset",
            revision="aebe0f58168ce426ead23bb41c87dee3e6e1dd37",
            local_dir=str(msvd_dir),
        )
    vids = _collect_videos(msvd_dir, max_videos)
    ann_files = sorted(p for p in msvd_dir.rglob("*.json") if p.name in ("rows.json", "annotations.json")) or sorted(
        msvd_dir.rglob("*.json")
    )
    if not vids or not ann_files:
        return {"status": "blocked", "reason": f"videos={len(vids)} anns={len(ann_files)}"}
    cap_by_vid = index_msvd_captions(ann_files[0])
    doc_ids, g_vecs, queries, qrels, shots_total, zero_drops = _encode_msvd_videos(enc, vids, cap_by_vid)
    if not doc_ids:
        return {"status": "blocked", "reason": "no_matched_msvd_annotations"}
    sim = compute_similarity_matrix(enc.encode_texts(queries, batch_size=32), np.stack(g_vecs, axis=0))
    summary, _ = evaluate_rankings(sim, [f"q_{i}" for i in range(len(queries))], doc_ids, qrels, ks=(1, 5, 10))
    return {
        "status": "ok",
        "num_videos": len(doc_ids),
        "num_queries": len(queries),
        "total_shots_retained": shots_total,
        "zero_dropped_shots": zero_drops,
        "metrics": summary,
    }


def _compute_shot_scores(hier: Any, kf_vecs: np.ndarray, q_vec: np.ndarray) -> np.ndarray:
    kf_pos = {kf.unit_key: i for i, kf in enumerate(hier.keyframes)}
    shot_vecs = [
        aggregate_frame_embeddings(
            kf_vecs[[kf_pos[k.unit_key] for k in hier.keyframes if k.shot_unit_key == f"shot_{si}"]], method="mean"
        )
        for si in range(len(hier.shots))
    ]
    return np.asarray(np.stack(shot_vecs, axis=0) @ q_vec, dtype=np.float32)


def _score_single_moment_video(
    enc: SiglipRetrievalEncoder, vp: Path, vid: str, query: str
) -> dict[str, list[tuple[int, int]]]:
    hier = build_video_hierarchy(vp, vid, sample_fps=1.0, max_scan_frames=60)
    q_vec = enc.encode_texts([query])[0]
    g_vec = aggregate_frame_embeddings(enc.encode_pil_images(hier.global_frames), method="mean")
    kf_vecs = enc.encode_pil_images([kf.image for kf in hier.keyframes])
    shot_scores = _compute_shot_scores(hier, kf_vecs, q_vec)
    kf_scores = kf_vecs @ q_vec
    kf_pts = [k.timestamp_ms for k in hier.keyframes]
    shot_spans = [(s.start_ms, s.end_ms) for s in hier.shots]
    return {
        mode: [
            (p.start_ms, p.end_ms)
            for p in retrieve_video_moments(
                video_id=vid,
                duration_ms=hier.duration_ms,
                global_score=float(g_vec @ q_vec),
                keyframe_scores=kf_scores,
                keyframe_pts_ms=kf_pts,
                shot_scores=shot_scores,
                shot_spans_ms=shot_spans,
                mode=mode,
                top_k=5,
            )
        ]
        for mode in _MOMENT_MODES
    }


def _summarize_moment_modes(top1_ious: dict[str, list[float]], r5_hits: dict[str, list[float]]) -> dict[str, Any]:
    return {
        m: {
            "mIoU": round(float(np.mean(top1_ious[m])), 6),
            "R@1@IoU=0.5": round(float(np.mean([x >= 0.5 for x in top1_ious[m]])), 6),
            "R@5@IoU=0.5": round(float(np.mean(r5_hits[m])), 6),
        }
        for m in _MOMENT_MODES
    }


def _eval_moment_modes(enc: SiglipRetrievalEncoder, items: list[dict[str, Any]], video_dir: Path) -> dict[str, Any]:
    targets = resolve_moment_targets(items, video_dir)
    if not targets:
        return {
            "status": "blocked",
            "reason": "no_raw_video_matched_timestamp_annotations",
            "ocr_hits": 0,
            "asr_hits": 0,
        }
    top1_ious: dict[str, list[float]] = {m: [] for m in _MOMENT_MODES}
    r5_hits: dict[str, list[float]] = {m: [] for m in _MOMENT_MODES}
    for vp, vid, query, gt_s, gt_e in targets:
        by_mode = _score_single_moment_video(enc, vp, vid, query)
        for m in _MOMENT_MODES:
            ious = [temporal_iou(s, e, gt_s, gt_e) for s, e in by_mode[m]]
            top1_ious[m].append(ious[0] if ious else 0.0)
            r5_hits[m].append(1.0 if any(x >= 0.5 for x in ious[:5]) else 0.0)
    return {
        "status": "ok",
        "num_queries": len(targets),
        "modes": _summarize_moment_modes(top1_ious, r5_hits),
        "ocr_hits": 0,
        "asr_hits": 0,
        "paired_ci_miou_V3_vs_V0": paired_bootstrap_ci(top1_ious["V0"], top1_ious["V3"]),
        "paired_ci_miou_V5_vs_V0": paired_bootstrap_ci(top1_ious["V0"], top1_ious["V5"]),
    }


def run_v3_video_ablation(
    lock_path: Path,
    base_dir: Path,
    out_dir: Path,
    *,
    msvd_dir: Path | None = None,
    moments_dir: Path | None = None,
    max_videos: int = 80,
) -> dict[str, Any]:
    """Run MSVD-Vi clip regression + V0-V5 moment retrieval ablation with honest raw-video gating."""
    import torch

    t0 = time.perf_counter()
    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=base_dir)
    probe, items, vdir = (
        load_local_moment_assets(moments_dir, 50)
        if (moments_dir is not None and moments_dir.is_dir())
        else ((p := probe_moment_dataset()), *download_moment_assets(p, out_dir / "data", 50))
    )
    enc = SiglipRetrievalEncoder(lock.retrieval, device="cuda")
    enc.load(base_dir=base_dir)
    try:
        msvd_res = _run_msvd_regression(enc, out_dir / "data", msvd_dir, max_videos=max_videos)
        moment_res = _eval_moment_modes(enc, items, vdir)
    finally:
        enc.unload()
    payload = {
        "gate": "V3-3",
        "msvd_vi_clip_regression": msvd_res,
        "moment_dataset_probe": probe,
        "moment_retrieval_ablation": moment_res,
        "peak_vram": peak_vram_mb(torch),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    write_v3_report(out_dir, "v3_video_ablation.json", payload)
    return payload
