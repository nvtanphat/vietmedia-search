"""Full-corpus frozen retrieval validation (OpenViIC 2,001/10,000 + MSVD-Vi 175/875)."""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

from offline.evaluation import compute_similarity_matrix, evaluate_rankings, load_msvd_queries, load_openviic_split
from offline.training import collect_per_device_vram
from src.vietmedia.config import ReleaseLock
from src.vietmedia.retrieval import (
    aggregate_frame_embeddings,
    chunked_exact_topk,
    sample_uniform_frames_with_timestamps,
    validate_and_normalize_embeddings,
)
from src.vietmedia.serving.runtime import AIRuntime

from .common import G4_REF, THRESHOLDS, find_input_file, gate, latency_stats, sha256_file


def run_full_retrieval(
    rt: AIRuntime,
    torch_mod: Any,
    lock: ReleaseLock,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    """Run official OpenViIC + MSVD-Vi frozen retrieval tests using locked SigLIP-2 adapter."""
    ov_json = find_input_file("test.json", "vms-openviic-test")
    ms_json = find_input_file("test_rows.json", "vms-msvd-vi-test")
    ds_hashes = {
        "openviic_test_json": sha256_file(ov_json),
        "msvd_test_rows_json": sha256_file(ms_json),
    }

    t_c0 = time.perf_counter()
    loaded_ret_sha = rt.retrieval_encoder().loaded_adapter_sha256
    ret_cold_s = round(time.perf_counter() - t_c0, 2)
    if loaded_ret_sha != lock.retrieval.adapter.sha256:
        raise RuntimeError(f"Retrieval adapter SHA mismatch: {loaded_ret_sha}")

    # Full official UIT-OpenViIC frozen test (2,001 images / 10,000 queries)
    ov_ids, ov_paths, ov_qids, ov_qtexts, ov_t2i_q, ov_i2t_q = load_openviic_split(ov_json, ov_json.parent / "images")
    t_oi0 = time.perf_counter()
    ov_img = validate_and_normalize_embeddings(
        rt.retrieval_encoder().encode_images(ov_paths), expected_dim=rt.embedding_dim
    )
    ov_img_s = time.perf_counter() - t_oi0
    t_ot0 = time.perf_counter()
    ov_txt = validate_and_normalize_embeddings(
        rt.retrieval_encoder().encode_texts(ov_qtexts), expected_dim=rt.embedding_dim
    )
    ov_txt_s = time.perf_counter() - t_ot0
    ov_sim = compute_similarity_matrix(ov_txt, ov_img)
    ov_t2i, ov_t2i_rows = evaluate_rankings(ov_sim, ov_qids, ov_ids, ov_t2i_q)
    ov_i2t, _ = evaluate_rankings(ov_sim.T, ov_ids, ov_qids, ov_i2t_q)

    # Warm & uncached single-query latency P50/P95/P99 over full 2,001 gallery
    warm_ms: list[float] = []
    cache_miss_ms: list[float] = []
    for txt in ov_qtexts[:100]:
        tq0 = time.perf_counter()
        qv, _ = rt.encode_query_text(txt, use_cache=True)
        chunked_exact_topk(qv.reshape(1, -1), ov_img, ov_ids, top_k=10)
        cache_miss_ms.append((time.perf_counter() - tq0) * 1000.0)
    for txt in ov_qtexts[:100]:
        tq0 = time.perf_counter()
        qv, hit = rt.encode_query_text(txt, use_cache=True)
        chunked_exact_topk(qv.reshape(1, -1), ov_img, ov_ids, top_k=10)
        if hit:
            warm_ms.append((time.perf_counter() - tq0) * 1000.0)

    # Full MSVD-Vi frozen test (175 clips / 875 queries)
    ms_rows = json.loads(ms_json.read_text(encoding="utf-8"))
    ms_ids, ms_qids, ms_qtexts, ms_qrels = load_msvd_queries(ms_rows, max_captions_per_clip=5)
    ms_paths = [
        ms_json.parent / cid if (ms_json.parent / cid).is_file() else ms_json.parent / "videos" / cid for cid in ms_ids
    ]
    clip_vecs = []
    dec_ms: list[float] = []
    enc_ms: list[float] = []
    pts_ok = True
    for vp in ms_paths:
        td0 = time.perf_counter()
        frames, pts = sample_uniform_frames_with_timestamps(vp, num_frames=rt.lock_spec.retrieval.num_video_frames)
        dec_ms.append((time.perf_counter() - td0) * 1000.0)
        if len(pts) != rt.lock_spec.retrieval.num_video_frames or any(pts[i] > pts[i + 1] for i in range(len(pts) - 1)):
            pts_ok = False
        te0 = time.perf_counter()
        f_emb = rt.encode_pil_images(frames)
        clip_vecs.append(aggregate_frame_embeddings(f_emb, method=rt.lock_spec.retrieval.video_pooling))
        enc_ms.append((time.perf_counter() - te0) * 1000.0)
    ms_clip = validate_and_normalize_embeddings(np.stack(clip_vecs, axis=0), expected_dim=rt.embedding_dim)
    t_mt0 = time.perf_counter()
    ms_txt = validate_and_normalize_embeddings(
        rt.retrieval_encoder().encode_texts(ms_qtexts), expected_dim=rt.embedding_dim
    )
    ms_txt_s = time.perf_counter() - t_mt0
    ms_sim = compute_similarity_matrix(ms_txt, ms_clip)
    ms_t2v, ms_t2v_rows = evaluate_rankings(ms_sim, ms_qids, ms_ids, ms_qrels)

    warm_stats = latency_stats(warm_ms)
    uncached_stats = latency_stats(cache_miss_ms)
    gates = [
        gate(
            "openviic_t2i_r1_vs_g4",
            ov_t2i["Recall@1"] >= G4_REF["openviic_t2i_r1"] - THRESHOLDS["max_r1_drop_pp"],
            ov_t2i["Recall@1"],
            round(G4_REF["openviic_t2i_r1"] - THRESHOLDS["max_r1_drop_pp"], 6),
        ),
        gate(
            "openviic_i2t_hit1_vs_g4",
            ov_i2t["Hit@1"] >= G4_REF["openviic_i2t_hit1"] - THRESHOLDS["max_r1_drop_pp"],
            ov_i2t["Hit@1"],
            round(G4_REF["openviic_i2t_hit1"] - THRESHOLDS["max_r1_drop_pp"], 6),
            note=f"Any-of-5 Hit@1 (standard Recall@1={ov_i2t['Recall@1']} is capped at 0.20 for 5 captions/image).",
        ),
        gate(
            "msvd_t2v_r1_vs_g4",
            ms_t2v["Recall@1"] >= G4_REF["msvd_t2v_r1"] - THRESHOLDS["max_r1_drop_pp"],
            ms_t2v["Recall@1"],
            round(G4_REF["msvd_t2v_r1"] - THRESHOLDS["max_r1_drop_pp"], 6),
        ),
        gate(
            "warm_query_p95_ms",
            warm_stats["p95_ms"] <= THRESHOLDS["warm_query_p95_ms_max"] and bool(warm_ms),
            warm_stats["p95_ms"],
            THRESHOLDS["warm_query_p95_ms_max"],
        ),
        gate(
            "uncached_query_p95_ms",
            uncached_stats["p95_ms"] <= THRESHOLDS["warm_query_p95_ms_max"],
            uncached_stats["p95_ms"],
            THRESHOLDS["warm_query_p95_ms_max"],
        ),
        gate("msvd_pts_monotonic", pts_ok, pts_ok, True),
        gate(
            "ann_recall10_vs_exact",
            None,
            None,
            THRESHOLDS["ann_recall10_vs_exact_min"],
            note="Live Qdrant HNSW ANN requires G6 Docker service; runtime offline path uses exact cosine.",
        ),
    ]
    report = {
        "openviic_test": {"docs": len(ov_ids), "queries": len(ov_qids), "t2i": ov_t2i, "i2t": ov_i2t},
        "msvd_vi_test": {"clips": len(ms_ids), "queries": len(ms_qids), "t2v": ms_t2v, "pts_monotonic_all": pts_ok},
        "loaded_retrieval_adapter_sha256": loaded_ret_sha,
    }
    perf = {
        "cold_start_siglip2_s": ret_cold_s,
        "openviic_image_encode_s": round(ov_img_s, 2),
        "openviic_image_throughput_ips": round(len(ov_ids) / max(ov_img_s, 1e-6), 2),
        "openviic_text_encode_s": round(ov_txt_s, 2),
        "openviic_text_throughput_qps": round(len(ov_qids) / max(ov_txt_s, 1e-6), 2),
        "openviic_warm_query_latency": warm_stats,
        "openviic_uncached_query_latency": uncached_stats,
        "msvd_decode_latency": latency_stats(dec_ms),
        "msvd_encode_latency": latency_stats(enc_ms),
        "msvd_clip_throughput_cps": round(len(ms_ids) / max((sum(dec_ms) + sum(enc_ms)) / 1000.0, 1e-6), 2),
        "msvd_text_encode_s": round(ms_txt_s, 2),
        "peak_vram": collect_per_device_vram(torch_mod),
    }
    sample_preds = [{"dataset": "openviic_t2i", **r} for r in ov_t2i_rows[:200]] + [
        {"dataset": "msvd_vi_t2v", **r} for r in ms_t2v_rows
    ]
    return {"section": report, "gates": gates}, perf, sample_preds, ds_hashes
