"""E0 vs E2 production-parity validation suite executed strictly through AIRuntime & serving API."""

from __future__ import annotations

import gc
import json
import shutil
import tempfile
import time
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any

from offline.evaluation import (
    compute_similarity_matrix,
    evaluate_rankings,
    load_msvd_queries,
    load_openviic_split,
    normalize_qa_items,
    write_json,
)
from offline.evaluation.infographic_eval import eval_viinfo_split
from src.vietmedia.config import ReleaseLock
from src.vietmedia.retrieval import SiglipRetrievalEncoder, normalize_query_vi, validate_and_normalize_embeddings
from src.vietmedia.serving.runtime import AIRuntime, TextEmbeddingCache

from ..common import (
    check_adapter_corruption_guards,
    check_invalid_inputs,
    compute_paired_bootstrap_ci,
    find_input_file,
    latency_stats,
    sha256_file,
)
from ..profiling import alloc_gpu_mem_mb, measure_shutdown_cleanup, total_gpu_mem_mb
from .audit_ops import E2_EXPECTED_SHA256, find_e2_adapter_weights, write_candidate_policy
from .checks import (
    check_policy_fail_closed,
    eval_e0_galleries,
    mean_cos,
    measure_retrieval_cache_latency,
    min_cos,
    mk_parity_settings,
)
from .qa_audit import build_parity_gates, run_e2_qa_and_selective_audit
from .selective_audit import check_serving_api_contract


def run_e0_vs_e2_parity_suite(
    base_policy_path: Path,
    lock_path: Path,
    torch_mod: Any,
    out_dir: Path,
    *,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    """Execute full E0 vs E2 parity & regression suite strictly via AIRuntime and serving API."""
    t0 = time.perf_counter()
    base_dir = lock_path.parent
    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=base_dir)
    base_pol_raw = json.loads(base_policy_path.read_text(encoding="utf-8"))
    e0_ad_path, e0_sha = lock.retrieval.adapter.verify_on_disk(base_dir), lock.retrieval.adapter.sha256
    e2_ad_path = find_e2_adapter_weights()
    e2_sha = sha256_file(e2_ad_path)
    if e2_sha != E2_EXPECTED_SHA256:
        raise RuntimeError(f"Unexpected E2 adapter SHA-256: {e2_sha} != {E2_EXPECTED_SHA256}")

    ov_json = find_input_file("test.json", "vms-openviic-test")
    ms_json = find_input_file("test_rows.json", "vms-msvd-vi-test")
    splits_dir = find_input_file("canonical_manifest.json", "vms-info-splits-private").parent
    frozen_qa_p = find_input_file("frozen_qa.json", "vms-viinfographic-test")
    dev60_p = splits_dir / "dev_60.jsonl"
    dev60_items = normalize_qa_items(
        [json.loads(ln) for ln in dev60_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    )
    f50_items = normalize_qa_items(json.loads(frozen_qa_p.read_text(encoding="utf-8")))
    f50_root = frozen_qa_p.parent

    from huggingface_hub import snapshot_download

    vi_root = Path(
        snapshot_download(
            repo_id="duytranus/ViInfographicVQA",
            repo_type="dataset",
            revision=lock.dataset_revisions["viinfographicvqa"],
        )
    )
    ds_hashes = {
        "release_lock_json": sha256_file(lock_path),
        "runtime_policy_json": sha256_file(base_policy_path),
        "openviic_test_json": sha256_file(ov_json),
        "msvd_test_rows_json": sha256_file(ms_json),
        "dev_60_jsonl": sha256_file(dev60_p),
        "frozen_qa_json": sha256_file(frozen_qa_p),
        "e0_adapter_sha256": e0_sha,
        "e2_adapter_sha256": e2_sha,
    }

    tmp_dir = Path(tempfile.mkdtemp(prefix="vms_parity_pol_"))
    try:
        pol_e0_path = write_candidate_policy(
            base_pol_raw,
            tmp_dir / "policy_e0.json",
            policy_id="parity-e0-locked",
            adapter_path=e0_ad_path,
            adapter_sha256=e0_sha,
            generation_tag="siglip2_r2_e0_ba3d0cee",
        )
        pol_e2_path = write_candidate_policy(
            base_pol_raw,
            tmp_dir / "policy_e2.json",
            policy_id="parity-e2-candidate",
            adapter_path=e2_ad_path,
            adapter_sha256=e2_sha,
            generation_tag="siglip2_r2_info_e2_88334f52",
        )
        fail_closed = check_policy_fail_closed(lock, lock_path, base_dir, pol_e2_path, tmp_dir)
        cg, ic = check_adapter_corruption_guards(lock, base_dir), check_invalid_inputs()

        ov_ids, ov_paths, ov_qids, ov_qtexts, ov_t2i_q, ov_i2t_q = load_openviic_split(
            ov_json, ov_json.parent / "images"
        )
        ms_ids, ms_qids, ms_qtexts, ms_qrels = load_msvd_queries(
            json.loads(ms_json.read_text(encoding="utf-8")), max_captions_per_clip=5
        )
        ms_paths = [
            ms_json.parent / cid if (ms_json.parent / cid).is_file() else ms_json.parent / "videos" / cid
            for cid in ms_ids
        ]
        d60_ids = sorted({p for it in dev60_items for p in it["image_paths"]})
        f50_all = sorted(
            p
            for p in (f50_root / "images").rglob("*")
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        f50_ids = [p.relative_to(f50_root).as_posix() for p in f50_all]

        base_enc = SiglipRetrievalEncoder(dc_replace(lock.retrieval, adapter=None), device="cuda")
        base_enc.load(base_dir=base_dir)
        probe_texts = ov_qtexts[:16]
        base_probe_t = base_enc.encode_texts(probe_texts)
        base_enc.unload()
        del base_enc
        gc.collect()
        torch_mod.cuda.empty_cache()

        rt_e0 = AIRuntime(mk_parity_settings(lock_path, pol_e0_path, base_dir))
        e0 = eval_e0_galleries(
            rt_e0,
            lock,
            probe_texts,
            ov_ids,
            ov_paths,
            ov_qids,
            ov_qtexts,
            ov_t2i_q,
            ov_i2t_q,
            ms_ids,
            ms_paths,
            ms_qids,
            ms_qtexts,
            ms_qrels,
            vi_root,
            d60_ids,
            dev60_items,
            f50_all,
            f50_ids,
            f50_items,
        )
        rt_e0.shutdown()
        del rt_e0
        gc.collect()
        torch_mod.cuda.empty_cache()

        rt_e2 = AIRuntime(mk_parity_settings(lock_path, pol_e2_path, base_dir))
        t_r2 = time.perf_counter()
        enc_e2 = rt_e2.retrieval_encoder()
        ret_cold_e2_s = round(time.perf_counter() - t_r2, 2)
        e2_meta, e2_gen = rt_e2.metadata(), rt_e2.active_generation
        e2_probe_t = enc_e2.encode_texts(probe_texts)
        e2_probe_i = enc_e2.encode_images([ov_paths[i] for i in range(16)])

        dir_enc = SiglipRetrievalEncoder(rt_e2.effective_retrieval_config, device="cuda")
        dir_enc.load(base_dir=base_dir)
        rt_vs_direct_min_cos = min_cos(e2_probe_t, dir_enc.encode_texts(probe_texts))
        dir_enc.unload()
        del dir_enc

        e2_cache_key = TextEmbeddingCache.make_key(
            e2_gen, normalize_query_vi(probe_texts[0], lowercase=lock.retrieval.lowercase)
        )
        e2_first_hit = bool(rt_e2.encode_query_text(probe_texts[0], use_cache=True)[1])
        e2_second_hit = bool(rt_e2.encode_query_text(probe_texts[0], use_cache=True)[1])
        cache_isolated = (
            (e0["gen"] != e2_gen)
            and (e0["cache_key"] != e2_cache_key)
            and (not e2_first_hit)
            and e2_second_hit
            and (rt_e2._text_cache.get(e0["cache_key"]) is None)
        )
        uncached_ms, warm_ms = measure_retrieval_cache_latency(rt_e2, ov_qtexts, e0["ov_img"], ov_ids)

        ov_sim_e2 = compute_similarity_matrix(
            validate_and_normalize_embeddings(enc_e2.encode_texts(ov_qtexts), expected_dim=rt_e2.embedding_dim),
            e0["ov_img"],
        )
        ov_t2i_e2, ov_t2i_rows_e2 = evaluate_rankings(ov_sim_e2, ov_qids, ov_ids, ov_t2i_q)
        ov_i2t_e2, ov_i2t_rows_e2 = evaluate_rankings(ov_sim_e2.T, ov_ids, ov_qids, ov_i2t_q)
        ms_t2v_e2, ms_rows_e2 = evaluate_rankings(
            compute_similarity_matrix(
                validate_and_normalize_embeddings(enc_e2.encode_texts(ms_qtexts), expected_dim=rt_e2.embedding_dim),
                e0["ms_clip"],
            ),
            ms_qids,
            ms_ids,
            ms_qrels,
        )
        d60_txt_e2 = validate_and_normalize_embeddings(
            enc_e2.encode_texts([it["question"] for it in dev60_items]), expected_dim=rt_e2.embedding_dim
        )
        d60_m_e2, d60_pq_e2 = eval_viinfo_split(d60_txt_e2, e0["d60_img"], d60_ids, dev60_items)
        f50_txt_e2 = validate_and_normalize_embeddings(
            enc_e2.encode_texts([it["question"] for it in f50_items]), expected_dim=rt_e2.embedding_dim
        )
        f50_m_e2, f50_pq_e2 = eval_viinfo_split(f50_txt_e2, e0["f50_img"], f50_ids, f50_items)

        activation = {
            "e0_loaded_sha": e0["meta"]["loaded_retrieval_adapter_sha256"],
            "e0_effective_sha": e0["meta"]["effective_retrieval_adapter_sha256"],
            "e0_adapter_active": e0["meta"]["retrieval_adapter_active"],
            "e2_loaded_sha": e2_meta["loaded_retrieval_adapter_sha256"],
            "e2_effective_sha": e2_meta["effective_retrieval_adapter_sha256"],
            "e2_adapter_active": e2_meta["retrieval_adapter_active"],
            "base_vs_e0_text_mean_cos": round(mean_cos(base_probe_t, e0["probe_t"]), 6),
            "base_vs_e2_text_mean_cos": round(mean_cos(base_probe_t, e2_probe_t), 6),
            "e0_vs_e2_text_mean_cos": round(mean_cos(e0["probe_t"], e2_probe_t), 6),
            "e0_vs_e2_image_min_cos": round(min_cos(e0["probe_i"], e2_probe_i), 6),
            "airuntime_vs_direct_e2_text_min_cos": round(rt_vs_direct_min_cos, 6),
            "e0_active_generation": e0["gen"],
            "e2_active_generation": e2_gen,
            "cache_isolated": cache_isolated,
            "e0_cache_first_hit": e0["cache_first_hit"],
        }

        qa = run_e2_qa_and_selective_audit(
            rt_e2,
            dev60_items=dev60_items,
            f50_items=f50_items,
            d60_ids=d60_ids,
            f50_ids=f50_ids,
            vi_root=vi_root,
            f50_root=f50_root,
            e0=e0,
            d60_txt_e2=d60_txt_e2,
            d60_pq_e2=d60_pq_e2,
            f50_txt_e2=f50_txt_e2,
            f50_pq_e2=f50_pq_e2,
            seed=seed,
        )
        dual_alloc_mb, total_mb = alloc_gpu_mem_mb(torch_mod)["cuda:0"], total_gpu_mem_mb(torch_mod)["cuda:0"]
        peak_res_ratio = round((torch_mod.cuda.max_memory_reserved(0) / (1024 * 1024)) / max(total_mb, 1.0), 4)
        api_contract = check_serving_api_contract(
            rt_e2,
            lock_path=lock_path,
            policy_path=pol_e2_path,
            base_dir=base_dir,
            probe_text=probe_texts[0],
            probe_image_path=ov_paths[0],
            sample_item=f50_items[0],
            sample_root=f50_root,
            sample_ocr=qa["ocr_f50"].get(f50_items[0]["image_paths"][0], ""),
        )
        cleanup = measure_shutdown_cleanup(rt_e2, torch_mod, dual_alloc_mb)
        paired_cis = {
            "openviic_test_t2i_recall_1": compute_paired_bootstrap_ci(
                [r["recall_1"] for r in ov_t2i_rows_e2], [r["recall_1"] for r in e0["ov_t2i_rows"]], seed=seed
            ),
            "openviic_test_i2t_hit_1": compute_paired_bootstrap_ci(
                [r["hit_1"] for r in ov_i2t_rows_e2], [r["hit_1"] for r in e0["ov_i2t_rows"]], seed=seed
            ),
            "msvd_test_t2v_recall_1": compute_paired_bootstrap_ci(
                [r["recall_1"] for r in ms_rows_e2], [r["recall_1"] for r in e0["ms_rows"]], seed=seed
            ),
            "viinfo_dev60_recall_5": compute_paired_bootstrap_ci(
                [r["recall_5"] for r in d60_pq_e2], [r["recall_5"] for r in e0["d60_pq"]], seed=seed
            ),
            "viinfo_frozen50_recall_5": compute_paired_bootstrap_ci(
                [r["recall_5"] for r in f50_pq_e2], [r["recall_5"] for r in e0["f50_pq"]], seed=seed
            ),
            "viinfo_dev60_rrf_rag_anls": compute_paired_bootstrap_ci(
                [r["anls"] for r in qa["d60_by"]["R2_rrf_E2_k3"]],
                [r["anls"] for r in qa["d60_by"]["R2_rrf_E0_k3"]],
                seed=seed,
            ),
            "viinfo_frozen50_rrf_rag_anls": compute_paired_bootstrap_ci(
                [r["anls"] for r in qa["f50_by"]["R2_rrf_E2_k3"]],
                [r["anls"] for r in qa["f50_by"]["R2_rrf_E0_k3"]],
                seed=seed,
            ),
        }
        gates = build_parity_gates(
            fail_closed,
            cg,
            ic,
            activation,
            e0_sha,
            e2_sha,
            qa["e2_meta"],
            lock,
            rt_vs_direct_min_cos,
            cache_isolated,
            api_contract,
            e2_gen,
            ov_t2i_e2,
            ov_i2t_e2,
            ms_t2v_e2,
            qa["f50_rag"],
            f50_m_e2,
            peak_res_ratio,
            cleanup,
        )
        section = {
            "fail_closed_guards": fail_closed,
            "corruption_guards": cg,
            "invalid_inputs": ic,
            "activation_and_parity": activation,
            "api_contract": api_contract,
            "openviic_test": {
                "E0": {"t2i": e0["ov_t2i"], "i2t": e0["ov_i2t"]},
                "E2": {"t2i": ov_t2i_e2, "i2t": ov_i2t_e2},
            },
            "msvd_vi_test": {"E0": e0["ms_t2v"], "E2": ms_t2v_e2},
            "viinfo_dev60_visual_retrieval": {"E0": e0["d60_m"], "E2": d60_m_e2},
            "viinfo_frozen50_visual_retrieval": {"E0": e0["f50_m"], "E2": f50_m_e2},
            "viinfo_dev60_rag": qa["d60_rag"],
            "viinfo_frozen50_rag": qa["f50_rag"],
            "selective_dev60": qa["d60_sel"],
            "selective_frozen50": qa["f50_sel"],
            "paired_bootstrap_e2_minus_e0": paired_cis,
            "cleanup": cleanup,
        }
        perf = {
            "cold_start": {
                "siglip2_e0_s": e0["ret_cold_s"],
                "siglip2_e2_s": ret_cold_e2_s,
                "qwen3_vl_s": qa["qa_cold_s"],
            },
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
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        write_json(
            out_dir / "retrieval_per_query_e0_e2.json",
            {
                "viinfo_dev60": {"E0": e0["d60_pq"], "E2": d60_pq_e2},
                "viinfo_frozen50": {"E0": e0["f50_pq"], "E2": f50_pq_e2},
            },
        )
        return {"section": section, "gates": gates}, perf, qa["d60_preds"] + qa["f50_preds"], ds_hashes
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
