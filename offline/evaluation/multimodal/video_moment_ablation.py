"""V3.1 video benchmark: locked MSVD-Vi clip regression + full-coverage multi-scale V0/V1/V2 moments."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation.multimodal.common import paired_bootstrap_ci, peak_vram_mb, write_v3_report
from offline.evaluation.multimodal.moment_data import (
    MomentEvalTarget,
    download_moment_assets,
    load_local_moment_assets,
    probe_moment_dataset,
    resolve_moment_eval_targets,
)
from offline.evaluation.multimodal.video_cache import (
    encode_video_timeline,
    lexical_rank,
    record_mode_stats,
    run_msvd_locked_eval,
    summarize_bucket,
)
from src.vietmedia.config import ReleaseLock
from src.vietmedia.retrieval import (
    DEFAULT_WINDOW_SCALES_MS,
    SiglipRetrievalEncoder,
    generate_multiscale_windows,
    retrieve_multiscale_moments,
    route_multimodal_query,
)

_V31_MODES = ("V0", "V1", "V2")
_BUCKET_KEYS = ("t1", "r1_03", "r1_05", "r1_07", "r5_03", "r5_05", "r5_07", "err", "or_05", "or_best")


def _v2_lexical_opts(
    tgt: MomentEvalTarget,
    dur_ms: int,
    kf_pts: list[int],
    kf_sc: np.ndarray,
    shot_spans: list[tuple[int, int]],
    shot_sc: np.ndarray,
    scales_ms: tuple[int, ...],
    pool_method: str,
) -> dict[str, Any]:
    cands = generate_multiscale_windows(
        tgt.video_id,
        dur_ms,
        kf_pts,
        kf_sc,
        scales_ms=scales_ms,
        pool_method=pool_method,
        shot_spans_ms=shot_spans,
        shot_scores=shot_sc,
    )
    return {
        "ocr_ranked_ids": lexical_rank(cands, tgt.ocr_by_seg, tgt.query),
        "asr_ranked_ids": lexical_rank(cands, tgt.asr_by_seg, tgt.query),
        "branch_weights": route_multimodal_query(tgt.query, target_kind="video").branch_weights,
    }


def _score_one_mode(
    tgt: MomentEvalTarget,
    tl: tuple[Any, ...],
    q_vec: np.ndarray,
    mode: str,
    scales_ms: tuple[int, ...],
    pool_method: str,
) -> tuple[list[Any], list[Any], dict[str, int]]:
    kf_vecs, kf_pts, dur_ms, _cov_r, _is_c, g_emb, shot_spans, _hit = tl
    kf_sc, g_sc = kf_vecs @ q_vec, float(g_emb @ q_vec)
    shot_sc = np.array([g_sc] * len(shot_spans), dtype=np.float32)
    lex_opts = (
        _v2_lexical_opts(tgt, dur_ms, kf_pts, kf_sc, shot_spans, shot_sc, scales_ms, pool_method)
        if mode == "V2"
        else {}
    )
    return retrieve_multiscale_moments(
        video_id=tgt.video_id,
        duration_ms=dur_ms,
        global_score=g_sc,
        frame_scores=kf_sc,
        frame_pts_ms=kf_pts,
        mode=mode,
        top_k=5,
        shot_spans_ms=shot_spans,
        shot_scores=shot_sc,
        scales_ms=scales_ms,
        pool_method=pool_method,
        **lex_opts,
    )


def _assemble_moment_report(
    targets: list[MomentEvalTarget],
    vid_cache: dict[str, Any],
    cache_hits: int,
    cov_ratios: list[float],
    complete_flags: list[int],
    scales_ms: tuple[int, ...],
    pool_method: str,
    per_mode: dict[str, dict[str, list[Any]]],
    hits_total: dict[str, int],
    per_query: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "status": "ok",
        "num_queries": len(targets),
        "unique_videos": len(vid_cache),
        "video_cache_hits": cache_hits,
        "mean_coverage_ratio": round(float(np.mean(cov_ratios)), 6),
        "complete_video_ratio": round(float(np.mean(complete_flags)), 6),
        "scales_ms": list(scales_ms),
        "pool_method": pool_method,
        "modes": {m: summarize_bucket(per_mode[m]) for m in _V31_MODES},
        "modality_hits": hits_total,
        "paired_ci_miou_V1_vs_V0": paired_bootstrap_ci(per_mode["V0"]["t1"], per_mode["V1"]["t1"]),
        "paired_ci_miou_V2_vs_V0": paired_bootstrap_ci(per_mode["V0"]["t1"], per_mode["V2"]["t1"]),
        "paired_ci_miou_V2_vs_V1": paired_bootstrap_ci(per_mode["V1"]["t1"], per_mode["V2"]["t1"]),
        "per_query": per_query,
    }


def _score_target_row(
    tgt: MomentEvalTarget,
    tl: tuple[Any, ...],
    q_vec: np.ndarray,
    scales_ms: tuple[int, ...],
    pool_method: str,
    per_mode: dict[str, dict[str, list[Any]]],
    hits_total: dict[str, int],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "video_id": tgt.video_id,
        "query": tgt.query,
        "gt_windows_ms": tgt.gt_windows_ms,
        "coverage_ratio": tl[3],
    }
    for mode in _V31_MODES:
        props, raw_props, m_hits = _score_one_mode(tgt, tl, q_vec, mode, scales_ms, pool_method)
        for k in hits_total:
            hits_total[k] += m_hits[k]
        row[mode] = record_mode_stats(per_mode[mode], props, raw_props, tgt.gt_windows_ms, tl[2])
    return row


def _evaluate_targets_v31(
    enc: SiglipRetrievalEncoder,
    targets: list[MomentEvalTarget],
    sample_fps: float,
    scales_ms: tuple[int, ...],
    pool_method: str,
    cache_dir: Path | None,
) -> dict[str, Any]:
    vid_cache: dict[str, tuple[Any, ...]] = {}
    q_vecs = enc.encode_texts([t.query for t in targets], batch_size=32)
    per_mode = {m: {k: [] for k in _BUCKET_KEYS} for m in _V31_MODES}
    cov_ratios, complete_flags, cache_hits = [], [], 0
    hits_total = {"ocr_hits": 0, "asr_hits": 0, "clap_hits": 0}
    per_query: list[dict[str, Any]] = []
    for t_idx, tgt in enumerate(targets):
        if tgt.video_id not in vid_cache:
            vid_cache[tgt.video_id] = encode_video_timeline(enc, tgt.video_path, tgt.video_id, sample_fps, cache_dir)
            cache_hits += int(vid_cache[tgt.video_id][-1])
        tl = vid_cache[tgt.video_id]
        cov_ratios.append(tl[3])
        complete_flags.append(int(tl[4]))
        per_query.append(_score_target_row(tgt, tl, q_vecs[t_idx], scales_ms, pool_method, per_mode, hits_total))
    return _assemble_moment_report(
        targets,
        vid_cache,
        cache_hits,
        cov_ratios,
        complete_flags,
        scales_ms,
        pool_method,
        per_mode,
        hits_total,
        per_query,
    )


def _resolve_moment_inputs(
    moments_dir: Path | None, out_dir: Path, moment_split: str, max_queries: int | None
) -> tuple[dict[str, Any], list[MomentEvalTarget]]:
    probe, items, vdir = (
        load_local_moment_assets(moments_dir, max_queries, split=moment_split)
        if (moments_dir is not None and moments_dir.is_dir())
        else (
            (p := probe_moment_dataset(split=moment_split)),
            *download_moment_assets(p, out_dir / "data", max_queries),
        )
    )
    return probe, resolve_moment_eval_targets(items, vdir)


def _write_video_outputs(out_dir: Path, split: str, payload: dict[str, Any], moment_res: dict[str, Any]) -> None:
    write_v3_report(out_dir, f"v31_video_{split}.json", payload)
    if "per_query" in moment_res:
        (out_dir / f"v31_video_{split}_preds.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in moment_res["per_query"]) + "\n", encoding="utf-8"
        )


def _execute_video_eval(
    lock: ReleaseLock,
    base_dir: Path,
    msvd_dir: Path | None,
    cache_npz: Path | None,
    msvd_split: str,
    targets: list[MomentEvalTarget],
    sample_fps: float,
    scales_ms: tuple[int, ...],
    pool_method: str,
    timeline_cache_dir: Path | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    enc = SiglipRetrievalEncoder(lock.retrieval, device="cuda")
    enc.load(base_dir=base_dir)
    try:
        msvd_res = run_msvd_locked_eval(enc, msvd_dir, cache_npz, split=msvd_split)
        mom_res = (
            _evaluate_targets_v31(enc, targets, sample_fps, scales_ms, pool_method, timeline_cache_dir)
            if targets
            else {"status": "blocked", "reason": "no_matched_raw_video_moment_targets"}
        )
        return msvd_res, mom_res
    finally:
        enc.unload()


def run_v3_video_ablation(lock_path: Path, base_dir: Path, out_dir: Path, **opts: Any) -> dict[str, Any]:
    """Run locked MSVD-Vi clip regression + V3.1 full-coverage multi-scale V0/V1/V2 moment benchmark."""
    import torch

    t0 = time.perf_counter()
    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=base_dir)
    split = str(opts.get("moment_split", "test"))
    probe, targets = _resolve_moment_inputs(opts.get("moments_dir"), out_dir, split, opts.get("max_queries"))
    msvd_res, mom_res = _execute_video_eval(
        lock,
        base_dir,
        opts.get("msvd_dir"),
        opts.get("cache_npz"),
        str(opts.get("msvd_split", "test")),
        targets,
        float(opts.get("sample_fps", 0.5)),
        opts.get("scales_ms", DEFAULT_WINDOW_SCALES_MS),
        str(opts.get("pool_method", "top_m")),
        opts.get("timeline_cache_dir"),
    )
    payload = {
        "gate": "V3.1-VIDEO",
        "moment_split": split,
        "msvd_vi_clip_regression": msvd_res,
        "moment_dataset_probe": probe,
        "moment_retrieval_ablation": {k: v for k, v in mom_res.items() if k != "per_query"},
        "peak_vram": peak_vram_mb(torch),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    _write_video_outputs(out_dir, split, payload, mom_res)
    return payload
