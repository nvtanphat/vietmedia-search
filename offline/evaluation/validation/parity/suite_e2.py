"""Dataset loading, E2 gallery evaluation, and summary builders for E0 vs E2 parity."""

from __future__ import annotations

import json
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any

from offline.evaluation import (
    compute_similarity_matrix,
    evaluate_rankings,
    load_msvd_queries,
    load_openviic_split,
    normalize_qa_items,
)
from offline.evaluation.infographic_eval import eval_viinfo_split
from src.vietmedia.config import ReleaseLock
from src.vietmedia.retrieval import SiglipRetrievalEncoder, normalize_query_vi, validate_and_normalize_embeddings
from src.vietmedia.serving.runtime import AIRuntime, TextEmbeddingCache

from ..common import compute_paired_bootstrap_ci, find_input_file, latency_stats, sha256_file
from .checks import min_cos


def _load_msvd_paths(ms_json: Path, ms_ids: list[str]) -> list[Path]:
    return [
        ms_json.parent / cid if (ms_json.parent / cid).is_file() else ms_json.parent / "videos" / cid for cid in ms_ids
    ]


def _list_image_relpaths(f50_root: Path) -> tuple[list[Path], list[str]]:
    f50_all = sorted(
        p
        for p in (f50_root / "images").rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    return f50_all, [p.relative_to(f50_root).as_posix() for p in f50_all]


def _build_parity_ds_hashes(
    lock_path: Path,
    base_policy_path: Path,
    ov_json: Path,
    ms_json: Path,
    dev60_p: Path,
    frozen_qa_p: Path,
    e0_sha: str,
    e2_sha: str,
) -> dict[str, str]:
    return {
        "release_lock_json": sha256_file(lock_path),
        "runtime_policy_json": sha256_file(base_policy_path),
        "openviic_test_json": sha256_file(ov_json),
        "msvd_test_rows_json": sha256_file(ms_json),
        "dev_60_jsonl": sha256_file(dev60_p),
        "frozen_qa_json": sha256_file(frozen_qa_p),
        "e0_adapter_sha256": e0_sha,
        "e2_adapter_sha256": e2_sha,
    }


def _load_vi_and_msvd_raw(lock: ReleaseLock, ms_json: Path) -> tuple[Path, tuple[Any, ...]]:
    from huggingface_hub import snapshot_download

    vi_root = Path(
        snapshot_download(
            repo_id="duytranus/ViInfographicVQA",
            repo_type="dataset",
            revision=lock.dataset_revisions["viinfographicvqa"],
        )
    )
    ms_ids, ms_qids, ms_qtexts, ms_qrels = load_msvd_queries(
        json.loads(ms_json.read_text(encoding="utf-8")), max_captions_per_clip=5
    )
    return vi_root, (ms_ids, _load_msvd_paths(ms_json, ms_ids), ms_qids, ms_qtexts, ms_qrels)


def load_parity_inputs(
    lock: ReleaseLock, lock_path: Path, base_policy_path: Path, e0_sha: str, e2_sha: str
) -> dict[str, Any]:
    """Load frozen test and dev_60 inputs along with SHA-256 dataset provenance."""
    ov_json, ms_json = (
        find_input_file("test.json", "vms-openviic-test"),
        find_input_file("test_rows.json", "vms-msvd-vi-test"),
    )
    dev60_p = find_input_file("canonical_manifest.json", "vms-info-splits-private").parent / "dev_60.jsonl"
    frozen_qa_p = find_input_file("frozen_qa.json", "vms-viinfographic-test")
    dev60_items = normalize_qa_items(
        [json.loads(ln) for ln in dev60_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    )
    f50_items = normalize_qa_items(json.loads(frozen_qa_p.read_text(encoding="utf-8")))
    vi_root, ms_tuple = _load_vi_and_msvd_raw(lock, ms_json)
    f50_all, f50_ids = _list_image_relpaths(frozen_qa_p.parent)
    ds_hashes = _build_parity_ds_hashes(
        lock_path, base_policy_path, ov_json, ms_json, dev60_p, frozen_qa_p, e0_sha, e2_sha
    )
    return {
        "vi_root": vi_root,
        "f50_root": frozen_qa_p.parent,
        "dev60_items": dev60_items,
        "f50_items": f50_items,
        "ov": load_openviic_split(ov_json, ov_json.parent / "images"),
        "ms": ms_tuple,
        "d60_ids": sorted({p for it in dev60_items for p in it["image_paths"]}),
        "f50_all": f50_all,
        "f50_ids": f50_ids,
        "ds_hashes": ds_hashes,
    }


def _check_e2_parity_and_cache(
    rt_e2: AIRuntime, enc_e2: Any, lock: ReleaseLock, base_dir: Path, probe_texts: list[str], e0: dict[str, Any]
) -> tuple[Any, float, bool]:
    e2_probe_t = enc_e2.encode_texts(probe_texts)
    dir_enc = SiglipRetrievalEncoder(rt_e2.effective_retrieval_config, device="cuda")
    dir_enc.load(base_dir=base_dir)
    rt_vs_direct_min_cos = min_cos(e2_probe_t, dir_enc.encode_texts(probe_texts))
    dir_enc.unload()
    del dir_enc
    e2_cache_key = TextEmbeddingCache.make_key(
        rt_e2.active_generation, normalize_query_vi(probe_texts[0], lowercase=lock.retrieval.lowercase)
    )
    e2_first_hit = bool(rt_e2.encode_query_text(probe_texts[0], use_cache=True)[1])
    e2_second_hit = bool(rt_e2.encode_query_text(probe_texts[0], use_cache=True)[1])
    cache_isolated = (
        e0["gen"] != rt_e2.active_generation
        and e0["cache_key"] != e2_cache_key
        and not e2_first_hit
        and e2_second_hit
        and rt_e2._text_cache.get(e0["cache_key"]) is None
    )
    return e2_probe_t, rt_vs_direct_min_cos, cache_isolated


def _eval_e2_viinfo_splits(
    enc_e2: Any, dim: int, inputs: dict[str, Any], e0: dict[str, Any]
) -> tuple[Any, dict[str, Any], list[dict[str, Any]], Any, dict[str, Any], list[dict[str, Any]]]:
    d60_txt_e2 = validate_and_normalize_embeddings(
        enc_e2.encode_texts([it["question"] for it in inputs["dev60_items"]]), expected_dim=dim
    )
    d60_m_e2, d60_pq_e2 = eval_viinfo_split(d60_txt_e2, e0["d60_img"], inputs["d60_ids"], inputs["dev60_items"])
    f50_txt_e2 = validate_and_normalize_embeddings(
        enc_e2.encode_texts([it["question"] for it in inputs["f50_items"]]), expected_dim=dim
    )
    f50_m_e2, f50_pq_e2 = eval_viinfo_split(f50_txt_e2, e0["f50_img"], inputs["f50_ids"], inputs["f50_items"])
    return d60_txt_e2, d60_m_e2, d60_pq_e2, f50_txt_e2, f50_m_e2, f50_pq_e2


def _eval_ov_ms_e2(enc_e2: Any, dim: int, inputs: dict[str, Any], e0: dict[str, Any]) -> tuple[Any, ...]:
    ov_ids, _, ov_qids, ov_qtexts, ov_t2i_q, ov_i2t_q = inputs["ov"]
    ms_ids, _, ms_qids, ms_qtexts, ms_qrels = inputs["ms"]
    ov_sim_e2 = compute_similarity_matrix(
        validate_and_normalize_embeddings(enc_e2.encode_texts(ov_qtexts), expected_dim=dim), e0["ov_img"]
    )
    ov_t2i_e2, ov_t2i_rows_e2 = evaluate_rankings(ov_sim_e2, ov_qids, ov_ids, ov_t2i_q)
    ov_i2t_e2, ov_i2t_rows_e2 = evaluate_rankings(ov_sim_e2.T, ov_ids, ov_qids, ov_i2t_q)
    ms_txt = validate_and_normalize_embeddings(enc_e2.encode_texts(ms_qtexts), expected_dim=dim)
    ms_t2v_e2, ms_rows_e2 = evaluate_rankings(
        compute_similarity_matrix(ms_txt, e0["ms_clip"]), ms_qids, ms_ids, ms_qrels
    )
    return ov_t2i_e2, ov_t2i_rows_e2, ov_i2t_e2, ov_i2t_rows_e2, ms_t2v_e2, ms_rows_e2


def eval_e2_retrieval_and_isolation(
    rt_e2: AIRuntime,
    lock: ReleaseLock,
    base_dir: Path,
    probe_texts: list[str],
    inputs: dict[str, Any],
    e0: dict[str, Any],
) -> dict[str, Any]:
    """Run E2 text encoding parity, cache isolation, and retrieval evaluation across all 3 benchmarks."""
    ov_paths = inputs["ov"][1]
    enc_e2, dim = rt_e2.retrieval_encoder(), rt_e2.embedding_dim
    e2_probe_t, rt_vs_direct_min_cos, cache_isolated = _check_e2_parity_and_cache(
        rt_e2, enc_e2, lock, base_dir, probe_texts, e0
    )
    ov_t2i_e2, ov_t2i_rows_e2, ov_i2t_e2, ov_i2t_rows_e2, ms_t2v_e2, ms_rows_e2 = _eval_ov_ms_e2(
        enc_e2, dim, inputs, e0
    )
    d60_txt_e2, d60_m_e2, d60_pq_e2, f50_txt_e2, f50_m_e2, f50_pq_e2 = _eval_e2_viinfo_splits(enc_e2, dim, inputs, e0)
    return {
        "e2_meta": rt_e2.metadata(),
        "e2_gen": rt_e2.active_generation,
        "e2_probe_t": e2_probe_t,
        "e2_probe_i": enc_e2.encode_images([ov_paths[i] for i in range(16)]),
        "rt_vs_direct_min_cos": rt_vs_direct_min_cos,
        "cache_isolated": cache_isolated,
        "ov_t2i_e2": ov_t2i_e2,
        "ov_t2i_rows_e2": ov_t2i_rows_e2,
        "ov_i2t_e2": ov_i2t_e2,
        "ov_i2t_rows_e2": ov_i2t_rows_e2,
        "ms_t2v_e2": ms_t2v_e2,
        "ms_rows_e2": ms_rows_e2,
        "d60_txt_e2": d60_txt_e2,
        "d60_m_e2": d60_m_e2,
        "d60_pq_e2": d60_pq_e2,
        "f50_txt_e2": f50_txt_e2,
        "f50_m_e2": f50_m_e2,
        "f50_pq_e2": f50_pq_e2,
    }


def build_paired_bootstrap_summary(
    e0: dict[str, Any], e2_ret: dict[str, Any], qa: dict[str, Any], seed: int
) -> dict[str, Any]:
    """Compute paired bootstrap confidence intervals for E2 minus E0 across retrieval and RAG."""
    specs = [
        ("openviic_test_t2i_recall_1", e2_ret["ov_t2i_rows_e2"], e0["ov_t2i_rows"], "recall_1"),
        ("openviic_test_i2t_hit_1", e2_ret["ov_i2t_rows_e2"], e0["ov_i2t_rows"], "hit_1"),
        ("msvd_test_t2v_recall_1", e2_ret["ms_rows_e2"], e0["ms_rows"], "recall_1"),
        ("viinfo_dev60_recall_5", e2_ret["d60_pq_e2"], e0["d60_pq"], "recall_5"),
        ("viinfo_frozen50_recall_5", e2_ret["f50_pq_e2"], e0["f50_pq"], "recall_5"),
        ("viinfo_dev60_rrf_rag_anls", qa["d60_by"]["R2_rrf_E2_k3"], qa["d60_by"]["R2_rrf_E0_k3"], "anls"),
        ("viinfo_frozen50_rrf_rag_anls", qa["f50_by"]["R2_rrf_E2_k3"], qa["f50_by"]["R2_rrf_E0_k3"], "anls"),
    ]
    return {
        name: compute_paired_bootstrap_ci([r[key] for r in a], [r[key] for r in b], seed=seed)
        for name, a, b, key in specs
    }


def build_parity_perf_summary(
    e0: dict[str, Any],
    ret_cold_e2_s: float,
    qa: dict[str, Any],
    uncached_ms: list[float],
    warm_ms: list[float],
    peak_res_ratio: float,
    total_mb: float,
    cleanup: dict[str, Any],
    elapsed_s: float,
) -> dict[str, Any]:
    """Assemble cold-start, retrieval latency, QA latency, VRAM, and cleanup metrics."""
    return {
        "cold_start": {"siglip2_e0_s": e0["ret_cold_s"], "siglip2_e2_s": ret_cold_e2_s, "qwen3_vl_s": qa["qa_cold_s"]},
        "retrieval_uncached_latency_ms": latency_stats(uncached_ms),
        "retrieval_warm_latency_ms": latency_stats(warm_ms),
        "qa_f50_rrf_e2_latency_ms": {
            "avg_ms": qa["f50_rag"]["R2_rrf_E2_k3"]["avg_latency_ms"],
            "p50_ms": qa["f50_rag"]["R2_rrf_E2_k3"]["p50_latency_ms"],
            "p95_ms": qa["f50_rag"]["R2_rrf_E2_k3"]["p95_latency_ms"],
        },
        "peak_reserved_ratio": peak_res_ratio,
        "gpu_total_mb": total_mb,
        **cleanup,
        "elapsed_s": round(elapsed_s, 2),
    }


def encode_base_probe_texts(lock: ReleaseLock, base_dir: Path, probe_texts: list[str], torch_mod: Any) -> Any:
    """Encode probe texts with base SigLIP 2 (no adapter) for activation contrast verification."""
    import gc

    base_enc = SiglipRetrievalEncoder(dc_replace(lock.retrieval, adapter=None), device="cuda")
    base_enc.load(base_dir=base_dir)
    base_probe_t = base_enc.encode_texts(probe_texts)
    base_enc.unload()
    del base_enc
    gc.collect()
    torch_mod.cuda.empty_cache()
    return base_probe_t
