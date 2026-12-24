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


def _check_override_rejected(lock: ReleaseLock, pol_e2_path: Path, tmp_dir: Path) -> bool:
    try:
        bad_raw = json.loads(pol_e2_path.read_text(encoding="utf-8"))
        bad_raw["retrieval"].pop("effective_adapter_path", None)
        bp = tmp_dir / "bad_override.json"
        write_json(bp, bad_raw)
        RuntimePolicy.from_file(bp).validate(release_lock=lock)
        return False
    except ValueError:
        return True


def _check_tampered_sha_rejected(lock_path: Path, base_dir: Path, pol_e2_path: Path, tmp_dir: Path) -> bool:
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
        return False
    except ValueError:
        return True


def _check_missing_policy_rejected(lock_path: Path, base_dir: Path, tmp_dir: Path) -> bool:
    try:
        AIRuntime(
            ServingSettings(
                release_lock_path=lock_path, runtime_policy_path=tmp_dir / "missing.json", release_base_dir=base_dir
            )
        ).shutdown()
        return False
    except FileNotFoundError:
        return True


def check_policy_fail_closed(
    lock: ReleaseLock, lock_path: Path, base_dir: Path, pol_e2_path: Path, tmp_dir: Path
) -> dict[str, bool]:
    """Verify invalid or missing runtime policies fail closed during AIRuntime startup."""
    return {
        "override_sha_without_path_rejected": _check_override_rejected(lock, pol_e2_path, tmp_dir),
        "tampered_e2_sha_rejected": _check_tampered_sha_rejected(lock_path, base_dir, pol_e2_path, tmp_dir),
        "missing_policy_rejected": _check_missing_policy_rejected(lock_path, base_dir, tmp_dir),
    }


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


def _encode_msvd_clips(rt_e0: AIRuntime, lock: ReleaseLock, ms_paths: list[Path]) -> np.ndarray:
    clips = [
        aggregate_frame_embeddings(
            rt_e0.encode_pil_images(
                sample_uniform_frames_with_timestamps(vp, num_frames=lock.retrieval.num_video_frames)[0]
            ),
            method=lock.retrieval.video_pooling,
        )
        for vp in ms_paths
    ]
    return validate_and_normalize_embeddings(np.stack(clips, axis=0), expected_dim=rt_e0.embedding_dim)


def _eval_viinfo_gallery(
    rt_e0: AIRuntime, enc: Any, img_paths: list[Path], img_ids: list[str], items: list[dict[str, Any]]
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], list[dict[str, Any]]]:
    img_emb = validate_and_normalize_embeddings(enc.encode_images(img_paths), expected_dim=rt_e0.embedding_dim)
    txt_emb = validate_and_normalize_embeddings(
        enc.encode_texts([it["question"] for it in items]), expected_dim=rt_e0.embedding_dim
    )
    metrics, per_query = eval_viinfo_split(txt_emb, img_emb, img_ids, items)
    return img_emb, txt_emb, metrics, per_query


def _eval_e0_ov_and_ms(
    rt_e0: AIRuntime, enc: Any, lock: ReleaseLock, ov: tuple[Any, ...], ms: tuple[Any, ...]
) -> dict[str, Any]:
    ov_ids, ov_paths, ov_qids, ov_qtexts, ov_t2i_q, ov_i2t_q = ov
    ms_ids, ms_paths, ms_qids, ms_qtexts, ms_qrels = ms
    ov_img = validate_and_normalize_embeddings(enc.encode_images(ov_paths), expected_dim=rt_e0.embedding_dim)
    ov_txt = validate_and_normalize_embeddings(enc.encode_texts(ov_qtexts), expected_dim=rt_e0.embedding_dim)
    ov_sim = compute_similarity_matrix(ov_txt, ov_img)
    ov_t2i, ov_t2i_rows = evaluate_rankings(ov_sim, ov_qids, ov_ids, ov_t2i_q)
    ov_i2t, ov_i2t_rows = evaluate_rankings(ov_sim.T, ov_ids, ov_qids, ov_i2t_q)
    ms_clip = _encode_msvd_clips(rt_e0, lock, ms_paths)
    ms_txt = validate_and_normalize_embeddings(enc.encode_texts(ms_qtexts), expected_dim=rt_e0.embedding_dim)
    ms_t2v, ms_rows = evaluate_rankings(compute_similarity_matrix(ms_txt, ms_clip), ms_qids, ms_ids, ms_qrels)
    return {
        "ov_img": ov_img,
        "ov_t2i": ov_t2i,
        "ov_t2i_rows": ov_t2i_rows,
        "ov_i2t": ov_i2t,
        "ov_i2t_rows": ov_i2t_rows,
        "ms_clip": ms_clip,
        "ms_t2v": ms_t2v,
        "ms_rows": ms_rows,
    }


def _eval_e0_viinfo_pair(
    rt_e0: AIRuntime,
    enc: Any,
    vi_root: Path,
    d60_ids: list[str],
    dev60_items: list[dict[str, Any]],
    f50_all: list[Path],
    f50_ids: list[str],
    f50_items: list[dict[str, Any]],
) -> dict[str, Any]:
    d60_img, d60_txt, d60_m, d60_pq = _eval_viinfo_gallery(
        rt_e0, enc, [vi_root / r for r in d60_ids], d60_ids, dev60_items
    )
    f50_img, f50_txt, f50_m, f50_pq = _eval_viinfo_gallery(rt_e0, enc, f50_all, f50_ids, f50_items)
    return {
        "d60_img": d60_img,
        "d60_txt": d60_txt,
        "d60_m": d60_m,
        "d60_pq": d60_pq,
        "f50_img": f50_img,
        "f50_txt": f50_txt,
        "f50_m": f50_m,
        "f50_pq": f50_pq,
    }


def eval_e0_galleries(
    rt_e0: AIRuntime, lock: ReleaseLock, probe_texts: list[str], *args: Any, **kwargs: Any
) -> dict[str, Any]:
    """Encode frozen vision galleries once with E0 and evaluate E0 retrieval baselines."""
    if kwargs:
        raise TypeError(f"Unexpected keyword arguments: {sorted(kwargs)}")
    ov, ms = args[:6], args[6:11]
    vi_root, d60_ids, dev60_items, f50_all, f50_ids, f50_items = args[11:17]
    t_r0 = time.perf_counter()
    enc = rt_e0.retrieval_encoder()
    ret_cold_s, meta, gen = round(time.perf_counter() - t_r0, 2), rt_e0.metadata(), rt_e0.active_generation
    probe_t, probe_i = enc.encode_texts(probe_texts), enc.encode_images([ov[1][i] for i in range(16)])
    base = _eval_e0_ov_and_ms(rt_e0, enc, lock, ov, ms)
    vi = _eval_e0_viinfo_pair(rt_e0, enc, vi_root, d60_ids, dev60_items, f50_all, f50_ids, f50_items)
    cache_first_hit = bool(rt_e0.encode_query_text(probe_texts[0], use_cache=True)[1])
    cache_key = TextEmbeddingCache.make_key(gen, normalize_query_vi(probe_texts[0], lowercase=lock.retrieval.lowercase))
    return {
        **base,
        **vi,
        "ret_cold_s": ret_cold_s,
        "meta": meta,
        "gen": gen,
        "probe_t": probe_t,
        "probe_i": probe_i,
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
