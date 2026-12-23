"""Policy fail-closed checks and retrieval/activation evaluation helpers for E0 vs E2 parity."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation import compute_similarity_matrix, evaluate_rankings, write_json
from offline.evaluation.infographic_eval import eval_viinfo_split
from src.vietmedia.config import ReleaseLock, RuntimePolicy
from src.vietmedia.retrieval import (
    aggregate_frame_embeddings,
    chunked_exact_topk,
    normalize_query_vi,
    sample_uniform_frames_with_timestamps,
    validate_and_normalize_embeddings,
)
from src.vietmedia.serving.runtime import AIRuntime, ServingSettings, TextEmbeddingCache


def min_cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.min(np.sum(a * b, axis=-1)))


def mean_cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.sum(a * b, axis=-1)))


def check_policy_fail_closed(
    lock: ReleaseLock, lock_path: Path, base_dir: Path, pol_e2_path: Path, tmp_dir: Path
) -> dict[str, bool]:
    """Verify invalid or missing runtime policies fail closed during AIRuntime startup."""
    out: dict[str, bool] = {}
    try:
        bad_raw = json.loads(pol_e2_path.read_text(encoding="utf-8"))
        bad_raw["retrieval"].pop("effective_adapter_path", None)
        bp = tmp_dir / "bad_override.json"
        write_json(bp, bad_raw)
        RuntimePolicy.from_file(bp).validate(release_lock=lock)
        out["override_sha_without_path_rejected"] = False
    except ValueError:
        out["override_sha_without_path_rejected"] = True

    try:
        bad_raw = json.loads(pol_e2_path.read_text(encoding="utf-8"))
        bad_raw["retrieval"]["effective_adapter_sha256"] = "0" * 64
        bp = tmp_dir / "bad_e2_sha.json"
        write_json(bp, bad_raw)
        AIRuntime(
            ServingSettings(
                release_lock_path=lock_path,
                runtime_policy_path=bp,
                release_base_dir=base_dir,
                ai_verify_adapter_files=True,
            )
        ).shutdown()
        out["tampered_e2_sha_rejected"] = False
    except ValueError:
        out["tampered_e2_sha_rejected"] = True

    try:
        AIRuntime(
            ServingSettings(
                release_lock_path=lock_path, runtime_policy_path=tmp_dir / "missing.json", release_base_dir=base_dir
            )
        ).shutdown()
        out["missing_policy_rejected"] = False
    except FileNotFoundError:
        out["missing_policy_rejected"] = True
    return out


def mk_parity_settings(lock_path: Path, pol_path: Path, base_dir: Path) -> ServingSettings:
    """Build standard single-T4 AIRuntime settings for E0/E2 parity checks."""
    return ServingSettings(
        release_lock_path=lock_path,
        runtime_policy_path=pol_path,
        release_base_dir=base_dir,
        ai_device="cuda",
        ai_enable_local_load=True,
        ai_verify_adapter_files=True,
        ai_gpu_concurrency=1,
        ai_queue_max_size=8,
        ai_inference_timeout_s=60.0,
    )


def eval_e0_galleries(
    rt_e0: AIRuntime,
    lock: ReleaseLock,
    probe_texts: list[str],
    ov_ids: list[str],
    ov_paths: list[Path],
    ov_qids: list[str],
    ov_qtexts: list[str],
    ov_t2i_q: Any,
    ov_i2t_q: Any,
    ms_ids: list[str],
    ms_paths: list[Path],
    ms_qids: list[str],
    ms_qtexts: list[str],
    ms_qrels: Any,
    vi_root: Path,
    d60_ids: list[str],
    dev60_items: list[dict[str, Any]],
    f50_all: list[Path],
    f50_ids: list[str],
    f50_items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Encode frozen vision galleries once with E0 and evaluate E0 retrieval baselines."""
    t_r0 = time.perf_counter()
    enc = rt_e0.retrieval_encoder()
    ret_cold_s = round(time.perf_counter() - t_r0, 2)
    meta, gen = rt_e0.metadata(), rt_e0.active_generation
    probe_t = enc.encode_texts(probe_texts)
    probe_i = enc.encode_images([ov_paths[i] for i in range(16)])
    ov_img = validate_and_normalize_embeddings(enc.encode_images(ov_paths), expected_dim=rt_e0.embedding_dim)
    ov_sim = compute_similarity_matrix(
        validate_and_normalize_embeddings(enc.encode_texts(ov_qtexts), expected_dim=rt_e0.embedding_dim), ov_img
    )
    ov_t2i, ov_t2i_rows = evaluate_rankings(ov_sim, ov_qids, ov_ids, ov_t2i_q)
    ov_i2t, ov_i2t_rows = evaluate_rankings(ov_sim.T, ov_ids, ov_qids, ov_i2t_q)
    ms_clip = validate_and_normalize_embeddings(
        np.stack(
            [
                aggregate_frame_embeddings(
                    rt_e0.encode_pil_images(
                        sample_uniform_frames_with_timestamps(vp, num_frames=lock.retrieval.num_video_frames)[0]
                    ),
                    method=lock.retrieval.video_pooling,
                )
                for vp in ms_paths
            ],
            axis=0,
        ),
        expected_dim=rt_e0.embedding_dim,
    )
    ms_t2v, ms_rows = evaluate_rankings(
        compute_similarity_matrix(
            validate_and_normalize_embeddings(enc.encode_texts(ms_qtexts), expected_dim=rt_e0.embedding_dim), ms_clip
        ),
        ms_qids,
        ms_ids,
        ms_qrels,
    )
    d60_img = validate_and_normalize_embeddings(
        enc.encode_images([vi_root / r for r in d60_ids]), expected_dim=rt_e0.embedding_dim
    )
    d60_txt = validate_and_normalize_embeddings(
        enc.encode_texts([it["question"] for it in dev60_items]), expected_dim=rt_e0.embedding_dim
    )
    d60_m, d60_pq = eval_viinfo_split(d60_txt, d60_img, d60_ids, dev60_items)
    f50_img = validate_and_normalize_embeddings(enc.encode_images(f50_all), expected_dim=rt_e0.embedding_dim)
    f50_txt = validate_and_normalize_embeddings(
        enc.encode_texts([it["question"] for it in f50_items]), expected_dim=rt_e0.embedding_dim
    )
    f50_m, f50_pq = eval_viinfo_split(f50_txt, f50_img, f50_ids, f50_items)
    cache_first_hit = bool(rt_e0.encode_query_text(probe_texts[0], use_cache=True)[1])
    cache_key = TextEmbeddingCache.make_key(gen, normalize_query_vi(probe_texts[0], lowercase=lock.retrieval.lowercase))
    return {
        "ret_cold_s": ret_cold_s,
        "meta": meta,
        "gen": gen,
        "probe_t": probe_t,
        "probe_i": probe_i,
        "ov_img": ov_img,
        "ov_t2i": ov_t2i,
        "ov_t2i_rows": ov_t2i_rows,
        "ov_i2t": ov_i2t,
        "ov_i2t_rows": ov_i2t_rows,
        "ms_clip": ms_clip,
        "ms_t2v": ms_t2v,
        "ms_rows": ms_rows,
        "d60_img": d60_img,
        "d60_txt": d60_txt,
        "d60_m": d60_m,
        "d60_pq": d60_pq,
        "f50_img": f50_img,
        "f50_txt": f50_txt,
        "f50_m": f50_m,
        "f50_pq": f50_pq,
        "cache_first_hit": cache_first_hit,
        "cache_key": cache_key,
    }


def measure_retrieval_cache_latency(
    rt_e2: AIRuntime, ov_qtexts: list[str], ov_img: np.ndarray, ov_ids: list[str]
) -> tuple[list[float], list[float]]:
    """Measure uncached and warm-cache query latency against exact top-k retrieval."""
    uncached_ms, warm_ms = [], []
    for q in ov_qtexts[1:51]:
        tq = time.perf_counter()
        qv, _ = rt_e2.encode_query_text(q, use_cache=True)
        chunked_exact_topk(qv.reshape(1, -1), ov_img, ov_ids, top_k=10)
        uncached_ms.append((time.perf_counter() - tq) * 1000.0)
    for q in ov_qtexts[1:51]:
        tq = time.perf_counter()
        qv, hit = rt_e2.encode_query_text(q, use_cache=True)
        chunked_exact_topk(qv.reshape(1, -1), ov_img, ov_ids, top_k=10)
        if hit:
            warm_ms.append((time.perf_counter() - tq) * 1000.0)
    return uncached_ms, warm_ms
