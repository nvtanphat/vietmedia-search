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

import numpy as np

from offline.evaluation import (
    compute_similarity_matrix,
    evaluate_rankings,
    load_msvd_queries,
    load_openviic_split,
    normalize_qa_items,
    write_json,
)
from offline.evaluation.infographic_eval import eval_viinfo_split
from src.vietmedia.config import ReleaseLock, RuntimePolicy, canonical_json_sha256
from src.vietmedia.qa import SelectiveAnswerPolicy, build_ocr_bm25_index, compute_ece_and_brier, compute_risk_coverage
from src.vietmedia.retrieval import (
    SiglipRetrievalEncoder,
    aggregate_frame_embeddings,
    chunked_exact_topk,
    normalize_query_vi,
    sample_uniform_frames_with_timestamps,
    validate_and_normalize_embeddings,
)
from src.vietmedia.serving.runtime import AIRuntime, ServingSettings, TextEmbeddingCache

from .common import (
    G4_REF,
    THRESHOLDS,
    build_connected_component_splits,
    check_adapter_corruption_guards,
    check_invalid_inputs,
    compute_paired_bootstrap_ci,
    find_input_file,
    gate,
    latency_stats,
    sha256_file,
)
from .parity_helpers import (
    E2_EXPECTED_SHA256,
    FULL_SELECTIVE_KEYS,
    audit_selective_e0_vs_e2,
    build_verified_neg_pairs,
    check_serving_api_contract,
    eval_split_rag_cached,
    find_e2_adapter_weights,
    load_or_extract_ocr,
    write_candidate_policy,
)
from .profiling import alloc_gpu_mem_mb, measure_shutdown_cleanup, total_gpu_mem_mb


def _min_cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.min(np.sum(a * b, axis=-1)))


def _mean_cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.sum(a * b, axis=-1)))


def _check_policy_fail_closed(
    lock: ReleaseLock, lock_path: Path, base_dir: Path, pol_e2_path: Path, tmp_dir: Path
) -> dict[str, bool]:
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
    e0_ad_path = lock.retrieval.adapter.verify_on_disk(base_dir)
    e0_sha = lock.retrieval.adapter.sha256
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
        fail_closed = _check_policy_fail_closed(lock, lock_path, base_dir, pol_e2_path, tmp_dir)
        cg = check_adapter_corruption_guards(lock, base_dir)
        ic = check_invalid_inputs()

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

        # Base reference (no adapter) to prove E0/E2 actually shift text embeddings.
        base_enc = SiglipRetrievalEncoder(dc_replace(lock.retrieval, adapter=None), device="cuda")
        base_enc.load(base_dir=base_dir)
        probe_texts = ov_qtexts[:16]
        base_probe_t = base_enc.encode_texts(probe_texts)
        base_enc.unload()
        del base_enc
        gc.collect()
        torch_mod.cuda.empty_cache()

        def _mk_settings(pol_path: Path) -> ServingSettings:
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

        # Boot E0 runtime & encode frozen vision galleries once.
        rt_e0 = AIRuntime(_mk_settings(pol_e0_path))
        t_r0 = time.perf_counter()
        enc_e0 = rt_e0.retrieval_encoder()
        ret_cold_e0_s = round(time.perf_counter() - t_r0, 2)
        e0_meta, e0_gen = rt_e0.metadata(), rt_e0.active_generation
        e0_probe_t, e0_probe_i = (
            enc_e0.encode_texts(probe_texts),
            enc_e0.encode_images([ov_paths[i] for i in range(16)]),
        )
        ov_img = validate_and_normalize_embeddings(enc_e0.encode_images(ov_paths), expected_dim=rt_e0.embedding_dim)
        ov_sim_e0 = compute_similarity_matrix(
            validate_and_normalize_embeddings(enc_e0.encode_texts(ov_qtexts), expected_dim=rt_e0.embedding_dim), ov_img
        )
        ov_t2i_e0, ov_t2i_rows_e0 = evaluate_rankings(ov_sim_e0, ov_qids, ov_ids, ov_t2i_q)
        ov_i2t_e0, ov_i2t_rows_e0 = evaluate_rankings(ov_sim_e0.T, ov_ids, ov_qids, ov_i2t_q)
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
        ms_t2v_e0, ms_rows_e0 = evaluate_rankings(
            compute_similarity_matrix(
                validate_and_normalize_embeddings(enc_e0.encode_texts(ms_qtexts), expected_dim=rt_e0.embedding_dim),
                ms_clip,
            ),
            ms_qids,
            ms_ids,
            ms_qrels,
        )
        d60_img = validate_and_normalize_embeddings(
            enc_e0.encode_images([vi_root / r for r in d60_ids]), expected_dim=rt_e0.embedding_dim
        )
        d60_txt_e0 = validate_and_normalize_embeddings(
            enc_e0.encode_texts([it["question"] for it in dev60_items]), expected_dim=rt_e0.embedding_dim
        )
        d60_m_e0, d60_pq_e0 = eval_viinfo_split(d60_txt_e0, d60_img, d60_ids, dev60_items)
        f50_img = validate_and_normalize_embeddings(enc_e0.encode_images(f50_all), expected_dim=rt_e0.embedding_dim)
        f50_txt_e0 = validate_and_normalize_embeddings(
            enc_e0.encode_texts([it["question"] for it in f50_items]), expected_dim=rt_e0.embedding_dim
        )
        f50_m_e0, f50_pq_e0 = eval_viinfo_split(f50_txt_e0, f50_img, f50_ids, f50_items)
        e0_cache_first_hit = bool(rt_e0.encode_query_text(probe_texts[0], use_cache=True)[1])
        e0_cache_key = TextEmbeddingCache.make_key(
            e0_gen, normalize_query_vi(probe_texts[0], lowercase=lock.retrieval.lowercase)
        )
        rt_e0.shutdown()
        del rt_e0, enc_e0
        gc.collect()
        torch_mod.cuda.empty_cache()

        # Boot E2 runtime & check activation, parity, cache isolation, and retrieval metrics.
        rt_e2 = AIRuntime(_mk_settings(pol_e2_path))
        t_r2 = time.perf_counter()
        enc_e2 = rt_e2.retrieval_encoder()
        ret_cold_e2_s = round(time.perf_counter() - t_r2, 2)
        e2_meta, e2_gen = rt_e2.metadata(), rt_e2.active_generation
        e2_probe_t, e2_probe_i = (
            enc_e2.encode_texts(probe_texts),
            enc_e2.encode_images([ov_paths[i] for i in range(16)]),
        )

        dir_enc = SiglipRetrievalEncoder(rt_e2.effective_retrieval_config, device="cuda")
        dir_enc.load(base_dir=base_dir)
        rt_vs_direct_min_cos = _min_cos(e2_probe_t, dir_enc.encode_texts(probe_texts))
        dir_enc.unload()
        del dir_enc

        e2_cache_key = TextEmbeddingCache.make_key(
            e2_gen, normalize_query_vi(probe_texts[0], lowercase=lock.retrieval.lowercase)
        )
        e2_first_hit = bool(rt_e2.encode_query_text(probe_texts[0], use_cache=True)[1])
        e2_second_hit = bool(rt_e2.encode_query_text(probe_texts[0], use_cache=True)[1])
        cache_isolated = (
            (e0_gen != e2_gen)
            and (e0_cache_key != e2_cache_key)
            and (not e2_first_hit)
            and e2_second_hit
            and (rt_e2._text_cache.get(e0_cache_key) is None)
        )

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

        ov_sim_e2 = compute_similarity_matrix(
            validate_and_normalize_embeddings(enc_e2.encode_texts(ov_qtexts), expected_dim=rt_e2.embedding_dim), ov_img
        )
        ov_t2i_e2, ov_t2i_rows_e2 = evaluate_rankings(ov_sim_e2, ov_qids, ov_ids, ov_t2i_q)
        ov_i2t_e2, ov_i2t_rows_e2 = evaluate_rankings(ov_sim_e2.T, ov_ids, ov_qids, ov_i2t_q)
        ms_t2v_e2, ms_rows_e2 = evaluate_rankings(
            compute_similarity_matrix(
                validate_and_normalize_embeddings(enc_e2.encode_texts(ms_qtexts), expected_dim=rt_e2.embedding_dim),
                ms_clip,
            ),
            ms_qids,
            ms_ids,
            ms_qrels,
        )
        d60_txt_e2 = validate_and_normalize_embeddings(
            enc_e2.encode_texts([it["question"] for it in dev60_items]), expected_dim=rt_e2.embedding_dim
        )
        d60_m_e2, d60_pq_e2 = eval_viinfo_split(d60_txt_e2, d60_img, d60_ids, dev60_items)
        f50_txt_e2 = validate_and_normalize_embeddings(
            enc_e2.encode_texts([it["question"] for it in f50_items]), expected_dim=rt_e2.embedding_dim
        )
        f50_m_e2, f50_pq_e2 = eval_viinfo_split(f50_txt_e2, f50_img, f50_ids, f50_items)

        activation = {
            "e0_loaded_sha": e0_meta["loaded_retrieval_adapter_sha256"],
            "e0_effective_sha": e0_meta["effective_retrieval_adapter_sha256"],
            "e0_adapter_active": e0_meta["retrieval_adapter_active"],
            "e2_loaded_sha": e2_meta["loaded_retrieval_adapter_sha256"],
            "e2_effective_sha": e2_meta["effective_retrieval_adapter_sha256"],
            "e2_adapter_active": e2_meta["retrieval_adapter_active"],
            "base_vs_e0_text_mean_cos": round(_mean_cos(base_probe_t, e0_probe_t), 6),
            "base_vs_e2_text_mean_cos": round(_mean_cos(base_probe_t, e2_probe_t), 6),
            "e0_vs_e2_text_mean_cos": round(_mean_cos(e0_probe_t, e2_probe_t), 6),
            "e0_vs_e2_image_min_cos": round(_min_cos(e0_probe_i, e2_probe_i), 6),
            "airuntime_vs_direct_e2_text_min_cos": round(rt_vs_direct_min_cos, 6),
            "e0_active_generation": e0_gen,
            "e2_active_generation": e2_gen,
            "cache_isolated": cache_isolated,
            "e0_cache_first_hit": e0_cache_first_hit,
        }

        # Load Qwen3-VL once inside AIRuntime(E2) for RAG, Oracle QA, selective audit & API contract.
        t_q0 = time.perf_counter()
        rt_e2.qa_adapter()
        qa_cold_s = round(time.perf_counter() - t_q0, 2)
        e2_meta = rt_e2.metadata()
        ocr_cfg = rt_e2.runtime_policy.ocr if rt_e2.runtime_policy else {}
        ocr_d60 = load_or_extract_ocr(
            d60_ids,
            vi_root,
            str(ocr_cfg.get("backend", "easyocr")),
            float(ocr_cfg.get("min_confidence", 0.25)),
            int(ocr_cfg.get("max_chars", 2400)),
        )
        ocr_f50 = load_or_extract_ocr(
            f50_ids,
            f50_root,
            str(ocr_cfg.get("backend", "easyocr")),
            float(ocr_cfg.get("min_confidence", 0.25)),
            int(ocr_cfg.get("max_chars", 2400)),
        )
        bm25_d60, bm25_f50 = build_ocr_bm25_index(ocr_d60), build_ocr_bm25_index(ocr_f50)

        d60_rag, d60_preds, d60_by = eval_split_rag_cached(
            rt_e2, "dev_60", dev60_items, vi_root, ocr_d60, bm25_d60, d60_pq_e0, d60_pq_e2
        )
        f50_rag, f50_preds, f50_by = eval_split_rag_cached(
            rt_e2, "frozen_50", f50_items, f50_root, ocr_f50, bm25_f50, f50_pq_e0, f50_pq_e2
        )
        d60_negs = build_verified_neg_pairs(dev60_items, d60_ids, ocr_d60, bm25_d60, limit=16)
        f50_negs = build_verified_neg_pairs(f50_items, f50_ids, ocr_f50, bm25_f50, limit=10)
        d60_sel_raw, d60_sel = audit_selective_e0_vs_e2(
            rt_e2,
            dev60_items,
            vi_root,
            ocr_d60,
            bm25_d60,
            compute_similarity_matrix(d60_txt_e0, d60_img),
            compute_similarity_matrix(d60_txt_e2, d60_img),
            d60_by["R1_ocr_bm25_k3"],
            d60_negs,
        )
        _f50_raw, f50_sel = audit_selective_e0_vs_e2(
            rt_e2,
            f50_items,
            f50_root,
            ocr_f50,
            bm25_f50,
            compute_similarity_matrix(f50_txt_e0, f50_img),
            compute_similarity_matrix(f50_txt_e2, f50_img),
            f50_by["R1_ocr_bm25_k3"],
            f50_negs,
        )

        fit_idx, cal_idx, eval_idx = build_connected_component_splits(dev60_items, fractions=(0.4, 0.3, 0.3), seed=seed)
        ho_idx = cal_idx + eval_idx
        n_neg_half = max(1, len(d60_sel_raw["neg"]["E2"]) // 2)
        refit_e2 = SelectiveAnswerPolicy.fit_logistic_calibrated(
            [d60_sel_raw["pos"]["E2"][i] for i in fit_idx] + d60_sel_raw["neg"]["E2"][:n_neg_half],
            [d60_sel_raw["labels"][i] for i in fit_idx] + [0] * n_neg_half,
            feature_keys=FULL_SELECTIVE_KEYS,
        )
        ho_sigs = [d60_sel_raw["pos"]["E2"][i] for i in ho_idx] + d60_sel_raw["neg"]["E2"][n_neg_half:]
        ho_p = [refit_e2.score(s) for s in ho_sigs]
        ho_n = len(ho_idx)
        d60_sel["refit_a2_e2_dev60_holdout"] = {
            "threshold": refit_e2.threshold,
            "answerable_coverage": round(sum(1 for p in ho_p[:ho_n] if p >= refit_e2.threshold) / max(ho_n, 1), 4),
            "verified_neg_refusal": round(
                sum(1 for p in ho_p[ho_n:] if p < refit_e2.threshold) / max(len(ho_p) - ho_n, 1), 4
            ),
            "aurc": compute_risk_coverage(
                ho_p, [d60_sel_raw["losses"][i] for i in ho_idx] + [1.0] * (len(ho_sigs) - ho_n)
            )["aurc"],
            **compute_ece_and_brier(ho_p, [d60_sel_raw["labels"][i] for i in ho_idx] + [0] * (len(ho_sigs) - ho_n)),
            "policy_sha256": canonical_json_sha256(
                {"weights": refit_e2.weights, "bias": refit_e2.bias, "threshold": refit_e2.threshold}
            ),
        }

        dual_alloc_mb = alloc_gpu_mem_mb(torch_mod)["cuda:0"]
        total_mb = total_gpu_mem_mb(torch_mod)["cuda:0"]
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
            sample_ocr=ocr_f50.get(f50_items[0]["image_paths"][0], ""),
        )
        cleanup = measure_shutdown_cleanup(rt_e2, torch_mod, dual_alloc_mb)

        paired_cis = {
            "openviic_test_t2i_recall_1": compute_paired_bootstrap_ci(
                [r["recall_1"] for r in ov_t2i_rows_e2], [r["recall_1"] for r in ov_t2i_rows_e0], seed=seed
            ),
            "openviic_test_i2t_hit_1": compute_paired_bootstrap_ci(
                [r["hit_1"] for r in ov_i2t_rows_e2], [r["hit_1"] for r in ov_i2t_rows_e0], seed=seed
            ),
            "msvd_test_t2v_recall_1": compute_paired_bootstrap_ci(
                [r["recall_1"] for r in ms_rows_e2], [r["recall_1"] for r in ms_rows_e0], seed=seed
            ),
            "viinfo_dev60_recall_5": compute_paired_bootstrap_ci(
                [r["recall_5"] for r in d60_pq_e2], [r["recall_5"] for r in d60_pq_e0], seed=seed
            ),
            "viinfo_frozen50_recall_5": compute_paired_bootstrap_ci(
                [r["recall_5"] for r in f50_pq_e2], [r["recall_5"] for r in f50_pq_e0], seed=seed
            ),
            "viinfo_dev60_rrf_rag_anls": compute_paired_bootstrap_ci(
                [r["anls"] for r in d60_by["R2_rrf_E2_k3"]], [r["anls"] for r in d60_by["R2_rrf_E0_k3"]], seed=seed
            ),
            "viinfo_frozen50_rrf_rag_anls": compute_paired_bootstrap_ci(
                [r["anls"] for r in f50_by["R2_rrf_E2_k3"]], [r["anls"] for r in f50_by["R2_rrf_E0_k3"]], seed=seed
            ),
        }

        ad_ok = (
            all(fail_closed.values())
            and all(cg.values())
            and all(ic.values())
            and activation["e0_loaded_sha"] == e0_sha
            and activation["e0_adapter_active"]
            and activation["e2_loaded_sha"] == e2_sha
            and activation["e2_adapter_active"]
            and activation["e0_vs_e2_text_mean_cos"] < 0.99999
            and activation["base_vs_e2_text_mean_cos"] < 0.9999
            and activation["e0_vs_e2_image_min_cos"] >= 0.99999
            and e2_meta["loaded_qa_adapter_sha256"] == lock.qa.adapter.sha256
            and e2_meta["qa_adapter_active"]
        )
        par_ok = (
            rt_vs_direct_min_cos >= 0.9999
            and cache_isolated
            and api_contract["ready_ok"]
            and api_contract["ready_active_generation"] == e2_gen
            and api_contract["ready_loaded_retrieval_sha"] == e2_sha
            and api_contract["ready_retrieval_active"]
            and api_contract["qa_mean_logprob_present"]
        )
        gates = [
            gate(
                "adapter_integrity_and_e2_activation",
                ad_ok,
                activation,
                "E0/E2 active, E2!=E0 text, frozen vision, fail-closed",
            ),
            gate(
                "embedding_parity_and_gen_isolation",
                par_ok,
                {"min_cos": rt_vs_direct_min_cos, "cache_isolated": cache_isolated, "api": api_contract},
                True,
            ),
            gate(
                "openviic_t2i_r1_no_regression",
                ov_t2i_e2["Recall@1"] >= G4_REF["openviic_t2i_r1"] - THRESHOLDS["max_r1_drop_pp"],
                ov_t2i_e2["Recall@1"],
                round(G4_REF["openviic_t2i_r1"] - THRESHOLDS["max_r1_drop_pp"], 6),
            ),
            gate(
                "openviic_i2t_hit1_no_regression",
                ov_i2t_e2["Hit@1"] >= G4_REF["openviic_i2t_hit1"] - THRESHOLDS["max_r1_drop_pp"],
                ov_i2t_e2["Hit@1"],
                round(G4_REF["openviic_i2t_hit1"] - THRESHOLDS["max_r1_drop_pp"], 6),
            ),
            gate(
                "msvd_t2v_r1_no_regression",
                ms_t2v_e2["Recall@1"] >= G4_REF["msvd_t2v_r1"] - THRESHOLDS["max_r1_drop_pp"],
                ms_t2v_e2["Recall@1"],
                round(G4_REF["msvd_t2v_r1"] - THRESHOLDS["max_r1_drop_pp"], 6),
            ),
            gate(
                "oracle_qa_no_regression",
                f50_rag["oracle"]["ANLS"] >= G4_REF["oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"],
                f50_rag["oracle"]["ANLS"],
                round(G4_REF["oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"], 6),
            ),
            gate(
                "viinfo_frozen50_e2_evidence_recall5",
                f50_m_e2["Recall@5"] >= THRESHOLDS["evidence_recall5_min"],
                f50_m_e2["Recall@5"],
                THRESHOLDS["evidence_recall5_min"],
                note="Strict immutable gate; E2 remains unpromoted candidate if FAIL.",
            ),
            gate(
                "viinfo_frozen50_e2_rrf_rag_anls",
                f50_rag["R2_rrf_E2_k3"]["ANLS"] >= THRESHOLDS["rag_anls_min"],
                f50_rag["R2_rrf_E2_k3"]["ANLS"],
                THRESHOLDS["rag_anls_min"],
                note="Strict immutable gate; E2 remains unpromoted candidate if FAIL.",
            ),
            gate(
                "single_gpu_peak_vram_reserved_ratio",
                peak_res_ratio <= THRESHOLDS["peak_vram_reserved_ratio_max"],
                peak_res_ratio,
                THRESHOLDS["peak_vram_reserved_ratio_max"],
            ),
            gate(
                "shutdown_freed_ratio",
                cleanup["shutdown_freed_ratio"] >= THRESHOLDS["shutdown_freed_ratio_min"],
                cleanup["shutdown_freed_ratio"],
                THRESHOLDS["shutdown_freed_ratio_min"],
            ),
        ]
        section = {
            "fail_closed_guards": fail_closed,
            "corruption_guards": cg,
            "invalid_inputs": ic,
            "activation_and_parity": activation,
            "api_contract": api_contract,
            "openviic_test": {"E0": {"t2i": ov_t2i_e0, "i2t": ov_i2t_e0}, "E2": {"t2i": ov_t2i_e2, "i2t": ov_i2t_e2}},
            "msvd_vi_test": {"E0": ms_t2v_e0, "E2": ms_t2v_e2},
            "viinfo_dev60_visual_retrieval": {"E0": d60_m_e0, "E2": d60_m_e2},
            "viinfo_frozen50_visual_retrieval": {"E0": f50_m_e0, "E2": f50_m_e2},
            "viinfo_dev60_rag": d60_rag,
            "viinfo_frozen50_rag": f50_rag,
            "selective_dev60": d60_sel,
            "selective_frozen50": f50_sel,
            "paired_bootstrap_e2_minus_e0": paired_cis,
            "cleanup": cleanup,
        }
        perf = {
            "cold_start": {"siglip2_e0_s": ret_cold_e0_s, "siglip2_e2_s": ret_cold_e2_s, "qwen3_vl_s": qa_cold_s},
            "retrieval_uncached_latency_ms": latency_stats(uncached_ms),
            "retrieval_warm_latency_ms": latency_stats(warm_ms),
            "qa_f50_rrf_e2_latency_ms": {
                "avg_ms": f50_rag["R2_rrf_E2_k3"]["avg_latency_ms"],
                "p50_ms": f50_rag["R2_rrf_E2_k3"]["p50_latency_ms"],
                "p95_ms": f50_rag["R2_rrf_E2_k3"]["p95_latency_ms"],
            },
            "peak_reserved_ratio": peak_res_ratio,
            "gpu_total_mb": total_mb,
            **cleanup,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        write_json(
            out_dir / "retrieval_per_query_e0_e2.json",
            {"viinfo_dev60": {"E0": d60_pq_e0, "E2": d60_pq_e2}, "viinfo_frozen50": {"E0": f50_pq_e0, "E2": f50_pq_e2}},
        )
        return {"section": section, "gates": gates}, perf, d60_preds + f50_preds, ds_hashes
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
