"""Baseline E0 evaluation and vision-cache export for infographic retrieval."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from offline.training.infographic.eval_ops import (
    encode_images,
    encode_texts,
    encode_videos,
    eval_all_dev,
    mine_semantic_hard_negatives,
    save_mining_cache,
)

from offline.evaluation import (
    compute_similarity_matrix,
    evaluate_rankings,
    load_msvd_queries,
    load_openviic_split,
    write_json,
)
from offline.evaluation.validation import find_input_file
from offline.training.infographic.runner_io import write_info_manifest


def _eval_e0_frozen_retrieval(model: Any, processor: Any, device: str) -> tuple[Any, ...]:
    ov_t_root = find_input_file("test.json", "vms-openviic-test").parent
    ov_t_ids, ov_t_paths, ov_t_qids, ov_t_qtexts, ov_t_t2i, ov_t_i2t = load_openviic_split(
        ov_t_root / "test.json", ov_t_root / "images"
    )
    ov_t_img = encode_images(model, processor, ov_t_paths, device)
    ov_t_sim = compute_similarity_matrix(encode_texts(model, processor, ov_t_qtexts, device), ov_t_img)
    ov_t_t2i_m, _ = evaluate_rankings(ov_t_sim, ov_t_qids, ov_t_ids, ov_t_t2i)
    ov_t_i2t_m, _ = evaluate_rankings(ov_t_sim.T, ov_t_ids, ov_t_qids, ov_t_i2t)
    ms_t_root = find_input_file("test_rows.json", "vms-msvd-vi-test").parent
    ms_t_ids, ms_t_qids, ms_t_qtexts, ms_t_qrels = load_msvd_queries(
        json.loads((ms_t_root / "test_rows.json").read_text(encoding="utf-8")), max_captions_per_clip=5
    )
    ms_t_paths = [ms_t_root / cid if (ms_t_root / cid).is_file() else ms_t_root / "videos" / cid for cid in ms_t_ids]
    ms_t_clip = encode_videos(model, processor, ms_t_paths, device)
    ms_t_m, _ = evaluate_rankings(
        compute_similarity_matrix(encode_texts(model, processor, ms_t_qtexts, device), ms_t_clip),
        ms_t_qids,
        ms_t_ids,
        ms_t_qrels,
    )
    return ov_t_ids, ov_t_img, ov_t_t2i_m, ov_t_i2t_m, ms_t_ids, ms_t_clip, ms_t_m


def _save_e0_vision_cache(cache_p: Path, vision: tuple[Any, ...], test_vecs: tuple[Any, ...]) -> None:
    (
        _,
        elig_ids,
        elig_embs,
        ms_tr_ids,
        ms_tr_embs,
        ov_dev_ids,
        ov_dev_embs,
        ms_dev_ids,
        ms_dev_embs,
        v300_ids,
        v300_embs,
    ) = vision
    ov_t_ids, ov_t_img, ms_t_ids, ms_t_clip = test_vecs
    np.savez_compressed(
        cache_p,
        elig_ids=np.array(elig_ids),
        elig_embs=elig_embs.astype(np.float16),
        ms_tr_ids=np.array(ms_tr_ids),
        ms_tr_embs=ms_tr_embs.astype(np.float16),
        ov_dev_ids=np.array(ov_dev_ids),
        ov_dev_embs=ov_dev_embs.astype(np.float16),
        ms_dev_ids=np.array(ms_dev_ids),
        ms_dev_embs=ms_dev_embs.astype(np.float16),
        v300_ids=np.array(v300_ids),
        v300_embs=v300_embs.astype(np.float16),
        ov_test_ids=np.array(ov_t_ids),
        ov_test_embs=ov_t_img.astype(np.float16),
        ms_test_ids=np.array(ms_t_ids),
        ms_test_embs=ms_t_clip.astype(np.float16),
    )


def _write_e0_report(
    out: Path,
    meta: tuple[str, str, str],
    adapter_sha: str,
    audit_info: tuple[dict[str, Any], list[list[str]]],
    mine_sha: str,
    e0_dev: dict[str, Any],
    test_m: tuple[Any, Any, Any],
    extra_files: list[Path],
    t0: float,
) -> None:
    run_id, stage, source_sha = meta
    audit, dup_groups = audit_info
    ov_t_t2i_m, ov_t_i2t_m, ms_t_m = test_m
    rp = out / "baseline_e0_report.json"
    report = {
        "schema_version": 1,
        "mode": "baseline_e0",
        "run_id": run_id,
        "r2_adapter_sha256": adapter_sha,
        "audit": audit,
        "dup_groups": dup_groups,
        "semantic_neg_cache_sha256": mine_sha,
        "dev": e0_dev,
        "test_reproduced": {"openviic_test_t2i": ov_t_t2i_m, "openviic_test_i2t": ov_t_i2t_m, "msvd_test_t2v": ms_t_m},
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    write_json(rp, report)
    write_info_manifest(out, "infographic_retrieval_baseline_e0", stage, run_id, source_sha, [rp, *extra_files])


def _mine_and_save_e0_sem_negs(
    out: Path,
    model: Any,
    processor: Any,
    anchors: list[Any],
    elig_embs: np.ndarray,
    elig_ids: list[str],
    adapter_sha: str,
    ds_hash: str,
    device: str,
) -> tuple[Path, str]:
    q_embs = encode_texts(model, processor, [a.question for a in anchors], device)
    sem_negs = mine_semantic_hard_negatives(q_embs, elig_embs, elig_ids, anchors)
    mine_path = out / "semantic_neg_cache.json"
    mine_sha = save_mining_cache(
        mine_path,
        kind="e0_semantic_hard_negatives",
        model_adapter_sha256=adapter_sha,
        data_hash=ds_hash,
        semantic_neg_map=sem_negs,
        lexical_neg_map={},
        meta={"num_anchors": len(anchors), "num_canon_images": len(elig_ids)},
    )
    return mine_path, mine_sha


def run_baseline_e0_stage(
    model: Any,
    processor: Any,
    lock: Any,
    device: str,
    meta: tuple[Path, str, str, str, str],
    dev_kw: dict[str, Any],
    audit_info: tuple[dict[str, Any], list[list[str]]],
    vision: tuple[Any, ...],
    t0: float,
) -> None:
    """Evaluate E0 baseline, mine semantic negatives, cache vision embeddings, and write manifest."""
    out, run_id, stage, source_sha, ds_hash = meta
    anchors, elig_ids, elig_embs = vision[0], vision[1], vision[2]
    e0_dev = eval_all_dev(model, processor, device, **dev_kw)
    mine_path, mine_sha = _mine_and_save_e0_sem_negs(
        out, model, processor, anchors, elig_embs, elig_ids, lock.retrieval.adapter.sha256, ds_hash, device
    )
    ov_t_ids, ov_t_img, ov_t_t2i_m, ov_t_i2t_m, ms_t_ids, ms_t_clip, ms_t_m = _eval_e0_frozen_retrieval(
        model, processor, device
    )
    cache_p = out / "e0_vision_cache.npz"
    _save_e0_vision_cache(cache_p, vision, (ov_t_ids, ov_t_img, ms_t_ids, ms_t_clip))
    _write_e0_report(
        out,
        (run_id, stage, source_sha),
        lock.retrieval.adapter.sha256,
        audit_info,
        mine_sha,
        e0_dev,
        (ov_t_t2i_m, ov_t_i2t_m, ms_t_m),
        [mine_path, cache_p],
        t0,
    )
