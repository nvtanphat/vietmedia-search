"""GATE V3-3 Kaggle T4 ablation: MSVD-Vi clip regression + real timestamped moment retrieval."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation.retrieval_metrics import compute_similarity_matrix, evaluate_rankings
from offline.evaluation.v3.common import paired_bootstrap_ci, peak_vram_mb, write_v3_report
from src.vietmedia.config import ReleaseLock
from src.vietmedia.perception import build_video_hierarchy
from src.vietmedia.retrieval import (
    SiglipRetrievalEncoder,
    aggregate_frame_embeddings,
    retrieve_video_moments,
    temporal_iou,
)


def _probe_moment_dataset() -> dict[str, Any]:
    from huggingface_hub import HfApi

    api = HfApi()
    last_err = "none"
    for repo_id, sub in [
        ("yeliudev/VideoMind-Dataset", "charades_sta"),
        ("yeliudev/VideoMind-Dataset", "didemo"),
        ("VLM2Vec/QVHighlight", ""),
    ]:
        try:
            files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
            matched = [
                f
                for f in files
                if (not sub or sub in f.lower()) and f.endswith((".json", ".jsonl", ".tar.gz", ".zip", ".parquet"))
            ]
            if matched:
                return {"status": "available", "repo_id": repo_id, "subset": sub, "sample_files": matched[:10]}
        except Exception as exc:
            last_err = str(exc)[:160]
    return {"status": "blocked", "reason": f"No accessible moment dataset found (last_err={last_err})"}


def _index_msvd_captions(ann_path: Path) -> dict[str, list[str]]:
    raw = json.loads(ann_path.read_text(encoding="utf-8"))
    records = raw if isinstance(raw, list) else raw.get("annotations", [])
    cap_by_vid: dict[str, list[str]] = {}
    for rec in records:
        if not isinstance(rec, dict):
            continue
        vid = str(rec.get("video_id") or rec.get("id") or "")
        cap = str(rec.get("caption_vi") or rec.get("caption") or "").strip()
        if vid and cap:
            cap_by_vid.setdefault(vid, []).append(cap)
    return cap_by_vid


def _encode_msvd_videos(
    enc: SiglipRetrievalEncoder, mp4s: list[Path], cap_by_vid: dict[str, list[str]]
) -> tuple[list[str], list[np.ndarray], list[str], dict[str, set[str]], int, bool]:
    doc_ids, global_vecs, queries, qrels = [], [], [], {}
    shots_total, zero_drops = 0, True
    for mp4 in mp4s:
        caps = cap_by_vid.get(mp4.stem, [])
        if not caps:
            continue
        hier = build_video_hierarchy(mp4, mp4.stem, sample_fps=1.0, max_scan_frames=32, global_num_frames=4)
        shots_total += len(hier.shots)
        zero_drops = zero_drops and bool(hier.shots)
        global_vecs.append(aggregate_frame_embeddings(enc.encode_pil_images(hier.global_frames), method="mean"))
        doc_ids.append(mp4.stem)
        for cap in caps[:3]:
            qrels[f"q_{len(queries)}"] = {mp4.stem}
            queries.append(cap)
    return doc_ids, global_vecs, queries, qrels, shots_total, zero_drops


def _run_msvd_regression(enc: SiglipRetrievalEncoder, work_dir: Path, max_videos: int) -> dict[str, Any]:
    from huggingface_hub import snapshot_download

    msvd_dir = work_dir / "msvd_vi"
    snapshot_download(
        repo_id="NTQAI/MSVD-Video-Captioning-Vi",
        repo_type="dataset",
        revision="aebe0f58168ce426ead23bb41c87dee3e6e1dd37",
        local_dir=str(msvd_dir),
    )
    mp4s = sorted(msvd_dir.rglob("*.mp4"))[:max_videos]
    ann_files = sorted(msvd_dir.rglob("*.json"))
    if not mp4s or not ann_files:
        return {"status": "blocked", "reason": f"mp4s={len(mp4s)} anns={len(ann_files)}"}
    cap_by_vid = _index_msvd_captions(ann_files[0])
    doc_ids, g_vecs, queries, qrels, shots_total, zero_drops = _encode_msvd_videos(enc, mp4s, cap_by_vid)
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


def _has_moment_fields(item: Any) -> bool:
    return (
        isinstance(item, dict)
        and bool(item.get("query"))
        and bool(item.get("relevant_windows") or item.get("timestamps") or item.get("span"))
    )


def _parse_raw_moment_items(ann_path: Path, limit: int) -> list[Any]:
    text = ann_path.read_text(encoding="utf-8")
    if ann_path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines()[:limit] if line.strip()]
    return list(json.loads(text)[:limit])


def _download_moment_sample(probe: dict[str, Any], work_dir: Path, max_clips: int) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    if probe.get("status") != "available":
        return []
    ann_name = next((f for f in list(probe.get("sample_files") or []) if f.endswith((".json", ".jsonl"))), None)
    if ann_name is None:
        return []
    ann_path = Path(
        hf_hub_download(
            repo_id=str(probe["repo_id"]), repo_type="dataset", filename=ann_name, local_dir=str(work_dir / "moments")
        )
    )
    return [it for it in _parse_raw_moment_items(ann_path, max_clips * 3) if _has_moment_fields(it)][:max_clips]


def _resolve_moment_targets(items: list[dict[str, Any]], video_dir: Path) -> list[tuple[Path, str, str, int, int]]:
    targets: list[tuple[Path, str, str, int, int]] = []
    for item in items:
        vid = str(item.get("vid") or item.get("video") or item.get("video_id") or "")
        mp4 = next(iter(video_dir.rglob(f"{vid}.mp4")), None) if vid else None
        if mp4 is None:
            continue
        wins = item.get("relevant_windows") or item.get("timestamps") or [item.get("span")]
        targets.append((mp4, vid, str(item["query"]), int(float(wins[0][0]) * 1000), int(float(wins[0][1]) * 1000)))
    return targets


def _compute_shot_scores(hier: Any, kf_vecs: np.ndarray, q_vec: np.ndarray) -> np.ndarray:
    kf_pos = {kf.unit_key: i for i, kf in enumerate(hier.keyframes)}
    shot_vecs = []
    for si in range(len(hier.shots)):
        idxs = [kf_pos[k.unit_key] for k in hier.keyframes if k.shot_unit_key == f"shot_{si}"]
        shot_vecs.append(aggregate_frame_embeddings(kf_vecs[idxs], method="mean"))
    return np.asarray(np.stack(shot_vecs, axis=0) @ q_vec, dtype=np.float32)


def _score_single_moment_video(enc: SiglipRetrievalEncoder, mp4: Path, vid: str, query: str) -> dict[str, float]:
    hier = build_video_hierarchy(mp4, vid, sample_fps=1.0, max_scan_frames=60)
    q_vec = enc.encode_texts([query])[0]
    g_vec = aggregate_frame_embeddings(enc.encode_pil_images(hier.global_frames), method="mean")
    kf_vecs = enc.encode_pil_images([kf.image for kf in hier.keyframes])
    shot_scores = _compute_shot_scores(hier, kf_vecs, q_vec)
    kf_scores = kf_vecs @ q_vec
    kf_pts = [k.timestamp_ms for k in hier.keyframes]
    shot_spans = [(s.start_ms, s.end_ms) for s in hier.shots]
    out: dict[str, float] = {}
    for mode in ("V0", "V1", "V2", "V3"):
        props = retrieve_video_moments(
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
        out[mode] = float(props[0].start_ms) if props else -1.0
        out[f"{mode}_end"] = float(props[0].end_ms) if props else -1.0
    return out


def _eval_moment_modes_if_videos(
    enc: SiglipRetrievalEncoder, items: list[dict[str, Any]], video_dir: Path
) -> dict[str, Any]:
    targets = _resolve_moment_targets(items, video_dir)
    if not targets:
        return {"status": "blocked", "reason": "annotations_found_but_raw_mp4_unavailable_locally"}
    mode_ious: dict[str, list[float]] = {m: [] for m in ("V0", "V1", "V2", "V3")}
    for mp4, vid, query, gt_s, gt_e in targets:
        spans = _score_single_moment_video(enc, mp4, vid, query)
        for m in ("V0", "V1", "V2", "V3"):
            iou = temporal_iou(int(spans[m]), int(spans[f"{m}_end"]), gt_s, gt_e) if spans[m] >= 0 else 0.0
            mode_ious[m].append(iou)
    summary = {
        m: {"mIoU": round(float(np.mean(v)), 6), "R@1@IoU=0.5": round(float(np.mean([x >= 0.5 for x in v])), 6)}
        for m, v in mode_ious.items()
    }
    return {
        "status": "ok",
        "num_queries": len(targets),
        "modes": summary,
        "paired_ci_miou_V3_vs_V0": paired_bootstrap_ci(mode_ious["V0"], mode_ious["V3"]),
    }


def run_v3_video_ablation(lock_path: Path, base_dir: Path, out_dir: Path, *, max_videos: int = 80) -> dict[str, Any]:
    """Run MSVD-Vi regression + honest timestamped video moment benchmark probe."""
    import torch

    t0 = time.perf_counter()
    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=base_dir)
    probe = _probe_moment_dataset()
    items = _download_moment_sample(probe, out_dir / "data", max_clips=50)
    enc = SiglipRetrievalEncoder(lock.retrieval, device="cuda")
    enc.load(base_dir=base_dir)
    try:
        msvd_res = _run_msvd_regression(enc, out_dir / "data", max_videos=max_videos)
        moment_res = _eval_moment_modes_if_videos(enc, items, out_dir / "data" / "moments")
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
