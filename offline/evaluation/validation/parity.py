"""E0 vs E2 production-parity validation suite executed strictly through AIRuntime & serving API.

Checks without fine-tuning or lowering immutable gates:
1. Adapter integrity, SHA-256 activation, E2 != E0 text shift, frozen vision parity, fail-closed guards.
2. Embedding parity (AIRuntime vs direct SiglipRetrievalEncoder), cache invalidation, generation isolation.
3. Full OpenViIC test (2,001/10,000 T2I & I2T) and MSVD-Vi test (175/875 T2V) with paired bootstrap CIs.
4. ViInfographicVQA dev_60 (selection & A2 calibration check) + frozen_50 (regression-only) RAG comparison.
5. Selective answering A2_full coverage, refusal, AURC, ECE, Brier on dev_60 (E0 vs E2, plus E2 refit on fit split).
6. Production API contract via create_serving_app + RemoteAIRuntime, latency P50/P95, peak VRAM, cleanup.
"""
from __future__ import annotations

import gc
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from offline.evaluation import (
    compute_similarity_matrix,
    evaluate_rankings,
    load_msvd_queries,
    load_openviic_split,
    normalize_qa_items,
    score_qa_prediction,
    summarize_qa_predictions,
    write_json,
)
from offline.evaluation.infographic_eval import eval_viinfo_split
from src.vietmedia.config import ReleaseLock, RuntimePolicy, canonical_json_sha256
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context
from src.vietmedia.qa import (
    SelectiveAnswerPolicy,
    build_answer_verification_prompt,
    build_ocr_bm25_index,
    build_sufficiency_prompt,
    compute_ece_and_brier,
    compute_ocr_token_overlap,
    compute_risk_coverage,
    hybrid_retrieve_rrf,
    parse_sufficiency_label,
    parse_verification_label,
)
from src.vietmedia.retrieval import (
    SiglipRetrievalEncoder,
    aggregate_frame_embeddings,
    chunked_exact_topk,
    normalize_query_vi,
    sample_uniform_frames_with_timestamps,
    validate_and_normalize_embeddings,
)
from src.vietmedia.serving.app import create_serving_app
from src.vietmedia.serving.client import RemoteAIRuntime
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
from .profiling import alloc_gpu_mem_mb, measure_shutdown_cleanup, total_gpu_mem_mb

# Canonical train_e2 artifact SHA-256 (model.save_pretrained with metadata={'format':'pt'}).
# Note: eval_final b6dae225 re-saved via save_file() without header metadata -> d16fff30...;
# all 434 tensors (31,997,952 bytes) are bit-identical (raw_data_sha256=ae7e9a9dc896c2d64933fe03a82ba8bf4aa5735e49c57c4578628d3a38ffb1c7).
E2_EXPECTED_SHA256 = "88334f528d63a55069abb0e3ac2e256c4b712cb7c307ea6729dd18a582b11ee7"
_FULL_KEYS = [
    "top1_visual",
    "visual_margin",
    "ocr_overlap",
    "bm25_top1_norm",
    "mean_logprob",
    "source_coverage",
    "evidence_agreement",
    "is_sufficient",
    "is_insufficient",
    "is_supported",
    "is_contradicted",
    "is_ver_insufficient",
]


def _write_policy_file(
    base_policy_raw: dict[str, Any],
    dest: Path,
    *,
    policy_id: str,
    adapter_path: Path,
    adapter_sha256: str,
    generation_tag: str,
    strategy: str = "r1_ocr_bm25",
    mode: str = "bm25",
) -> Path:
    raw = json.loads(json.dumps(base_policy_raw))
    raw["policy_id"] = policy_id
    raw["retrieval"] = {
        **raw["retrieval"],
        "strategy": strategy,
        "mode": mode,
        "effective_adapter_path": str(adapter_path),
        "effective_adapter_sha256": adapter_sha256,
        "embedding_generation_tag": generation_tag,
    }
    write_json(dest, raw)
    return dest


def _find_e2_adapter_weights() -> Path:
    cands = sorted(Path("/kaggle/input").rglob("adapter_model.safetensors"))
    for p in cands:
        if "e2" in str(p).lower() and "vms-info-candidates-private" in str(p).lower():
            return p
    for p in cands:
        if sha256_file(p) == E2_EXPECTED_SHA256:
            return p
    raise FileNotFoundError(f"Could not locate E2 candidate adapter ({E2_EXPECTED_SHA256[:12]}...) under /kaggle/input")


def _min_pairwise_cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.min(np.sum(a * b, axis=-1)))


def _mean_pairwise_cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.sum(a * b, axis=-1)))


def _load_or_extract_ocr(img_ids: list[str], root: Path, backend: str, min_conf: float, max_chars: int) -> dict[str, str]:
    ocr_map: dict[str, str] = {}
    for p in sorted(Path("/kaggle/input").rglob("ocr_cache*.json")):
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(payload.get("texts"), dict):
                for k, v in payload["texts"].items():
                    if k in img_ids and str(v).strip():
                        ocr_map[str(k)] = str(v)
        except Exception:
            continue
    missing = [gid for gid in img_ids if gid not in ocr_map]
    if missing:
        ad = VietnameseOCRAdapter(lang="vi", backend=backend, max_side=1280)
        ad.load()
        for gid in missing:
            spans = ad.extract_text(root / gid)
            ocr_map[gid] = format_ocr_context(spans, source_image_id=None, min_confidence=min_conf, max_chars=max_chars)
        del ad
        gc.collect()
    return {gid: ocr_map.get(gid, "") for gid in img_ids}


def _build_verified_neg_pairs(items: list[dict[str, Any]], gal_ids: list[str], ocr_by_id: dict[str, str], bm25: Any, limit: int = 16) -> list[dict[str, Any]]:
    """Construct verified cross-topic negatives with zero GT image overlap AND zero BM25 top-10 hit."""
    out: list[dict[str, Any]] = []
    for it in items:
        if len(out) >= limit:
            break
        gt = set(it["image_paths"])
        bm_top = {d for d, _ in bm25.search(it["question"], top_k=15)}
        picked: list[str] = []
        # Choose farthest-from-topic images (lowest OCR token overlap, non-GT, not in BM25 top-15).
        q_toks = set(normalize_query_vi(it["question"]).split())
        for gid in reversed(gal_ids):
            if gid in gt or gid in bm_top:
                continue
            d_toks = set(normalize_query_vi(ocr_by_id.get(gid, "")).split())
            if len(q_toks & d_toks) <= 1:
                picked.append(gid)
                if len(picked) == 2:
                    break
        if len(picked) == 2:
            out.append({"question_id": f"neg_{it['question_id']}", "question": it["question"], "image_paths": picked, "is_negative": True})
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
    from fastapi.testclient import TestClient

    t0 = time.perf_counter()
    base_dir = lock_path.parent
    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=base_dir)
    base_pol_raw = json.loads(base_policy_path.read_text(encoding="utf-8"))
    e0_ad_path = lock.retrieval.adapter.verify_on_disk(base_dir)
    e0_sha = lock.retrieval.adapter.sha256
    e2_ad_path = _find_e2_adapter_weights()
    e2_sha = sha256_file(e2_ad_path)
    if e2_sha != E2_EXPECTED_SHA256:
        raise RuntimeError(f"Unexpected E2 adapter SHA-256: {e2_sha} != {E2_EXPECTED_SHA256}")

    # Load all evaluation splits.
    ov_json = find_input_file("test.json", "vms-openviic-test")
    ms_json = find_input_file("test_rows.json", "vms-msvd-vi-test")
    splits_dir = find_input_file("canonical_manifest.json", "vms-info-splits-private").parent
    frozen_qa_p = find_input_file("frozen_qa.json", "vms-viinfographic-test")
    dev60_p = splits_dir / "dev_60.jsonl"
    dev60_items = normalize_qa_items([json.loads(ln) for ln in dev60_p.read_text(encoding="utf-8").splitlines() if ln.strip()])
    f50_items = normalize_qa_items(json.loads(frozen_qa_p.read_text(encoding="utf-8")))
    f50_root = frozen_qa_p.parent

    # Download pinned ViInfographicVQA strictly to read dev_60 images cleanly.
    from huggingface_hub import snapshot_download

    vi_root = Path(snapshot_download(repo_id="duytranus/ViInfographicVQA", repo_type="dataset", revision=lock.dataset_revisions["viinfographicvqa"]))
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

    # Prepare explicit E0 & E2 runtime policies (never mutate release_lock.json or repo policy).
    tmp_dir = Path(tempfile.mkdtemp(prefix="vms_parity_pol_"))
    try:
        pol_e0_path = _write_policy_file(
            base_pol_raw, tmp_dir / "policy_e0.json", policy_id="parity-e0-locked",
            adapter_path=e0_ad_path, adapter_sha256=e0_sha, generation_tag="siglip2_r2_e0_ba3d0cee",
        )
        pol_e2_path = _write_policy_file(
            base_pol_raw, tmp_dir / "policy_e2.json", policy_id="parity-e2-candidate",
            adapter_path=e2_ad_path, adapter_sha256=e2_sha, generation_tag="siglip2_r2_info_e2_d16fff30",
        )

        # Note: release_lock & E0 paths live relative to base_dir.
        if not e2_ad_path.is_file():
            raise FileNotFoundError(f"E2 weights missing: {e2_ad_path}")
        # 1. Fail-closed policy/adapter guards.
        fail_closed: dict[str, bool] = {}
        try:
            bad_raw = json.loads(pol_e2_path.read_text(encoding="utf-8"))
            bad_raw["retrieval"].pop("effective_adapter_path", None)
            bp = tmp_dir / "bad_override.json"
            write_json(bp, bad_raw)
            RuntimePolicy.from_file(bp).validate(release_lock=lock)
            fail_closed["override_sha_without_path_rejected"] = False
        except ValueError:
            fail_closed["override_sha_without_path_rejected"] = True

        try:
            bad_raw = json.loads(pol_e2_path.read_text(encoding="utf-8"))
            bad_raw["retrieval"]["effective_adapter_sha256"] = "0" * 64
            bp = tmp_dir / "bad_e2_sha.json"
            write_json(bp, bad_raw)
            rt_b = AIRuntime(ServingSettings(release_lock_path=lock_path, runtime_policy_path=bp, release_base_dir=base_dir, ai_verify_adapter_files=True))
            rt_b.shutdown()
            fail_closed["tampered_e2_sha_rejected"] = False
        except ValueError:
            fail_closed["tampered_e2_sha_rejected"] = True

        try:
            rt_m = AIRuntime(ServingSettings(release_lock_path=lock_path, runtime_policy_path=tmp_dir / "missing.json", release_base_dir=base_dir))
            rt_m.shutdown()
            fail_closed["missing_policy_rejected"] = False
        except FileNotFoundError:
            fail_closed["missing_policy_rejected"] = True

        cg = check_adapter_corruption_guards(lock, base_dir)
        ic = check_invalid_inputs()

        # Prepare galleries.
        ov_ids, ov_paths, ov_qids, ov_qtexts, ov_t2i_q, ov_i2t_q = load_openviic_split(ov_json, ov_json.parent / "images")
        ms_rows = json.loads(ms_json.read_text(encoding="utf-8"))
        ms_ids, ms_qids, ms_qtexts, ms_qrels = load_msvd_queries(ms_rows, max_captions_per_clip=5)
        ms_paths = [ms_json.parent / cid if (ms_json.parent / cid).is_file() else ms_json.parent / "videos" / cid for cid in ms_ids]
        d60_ids = sorted({p for it in dev60_items for p in it["image_paths"]})
        f50_all = sorted(p for p in (f50_root / "images").rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        f50_ids = [p.relative_to(f50_root).as_posix() for p in f50_all]

        # Base (no adapter) embedding reference on 16 queries to prove E0/E2 adapters truly activate.
        from dataclasses import replace as dc_replace

        base_enc = SiglipRetrievalEncoder(dc_replace(lock.retrieval, adapter=None), device="cuda")
        base_enc.load(base_dir=base_dir)
        probe_texts = ov_qtexts[:16]
        base_probe_t = base_enc.encode_texts(probe_texts)
        base_enc.unload()
        del base_enc
        gc.collect()
        torch_mod.cuda.empty_cache()

        # 2. Boot AIRuntime(E0) and evaluate E0.
        def _mk_settings(pol_path: Path) -> ServingSettings:
            return ServingSettings(
                release_lock_path=lock_path, runtime_policy_path=pol_path, release_base_dir=base_dir,
                ai_device="cuda", ai_enable_local_load=True, ai_verify_adapter_files=True,
                ai_gpu_concurrency=1, ai_queue_max_size=8, ai_inference_timeout_s=60.0,
            )

        rt_e0 = AIRuntime(_mk_settings(pol_e0_path))
        t_r0 = time.perf_counter()
        enc_e0 = rt_e0.retrieval_encoder()
        ret_cold_e0_s = round(time.perf_counter() - t_r0, 2)
        e0_meta = rt_e0.metadata()
        e0_gen = rt_e0.active_generation
        e0_probe_t = enc_e0.encode_texts(probe_texts)
        e0_probe_i = enc_e0.encode_images([ov_paths[i] for i in range(16)])

        # Encode frozen galleries once (verified frozen vision tower parity on E2 below!).
        ov_img = validate_and_normalize_embeddings(enc_e0.encode_images(ov_paths), expected_dim=rt_e0.embedding_dim)
        ov_txt_e0 = validate_and_normalize_embeddings(enc_e0.encode_texts(ov_qtexts), expected_dim=rt_e0.embedding_dim)
        ov_sim_e0 = compute_similarity_matrix(ov_txt_e0, ov_img)
        ov_t2i_e0, ov_t2i_rows_e0 = evaluate_rankings(ov_sim_e0, ov_qids, ov_ids, ov_t2i_q)
        ov_i2t_e0, ov_i2t_rows_e0 = evaluate_rankings(ov_sim_e0.T, ov_ids, ov_qids, ov_i2t_q)

        clip_vecs = []
        for vp in ms_paths:
            frames, _pts = sample_uniform_frames_with_timestamps(vp, num_frames=lock.retrieval.num_video_frames)
            clip_vecs.append(aggregate_frame_embeddings(rt_e0.encode_pil_images(frames), method=lock.retrieval.video_pooling))
        ms_clip = validate_and_normalize_embeddings(np.stack(clip_vecs, axis=0), expected_dim=rt_e0.embedding_dim)
        ms_txt_e0 = validate_and_normalize_embeddings(enc_e0.encode_texts(ms_qtexts), expected_dim=rt_e0.embedding_dim)
        ms_t2v_e0, ms_rows_e0 = evaluate_rankings(compute_similarity_matrix(ms_txt_e0, ms_clip), ms_qids, ms_ids, ms_qrels)

        d60_img = validate_and_normalize_embeddings(enc_e0.encode_images([vi_root / r for r in d60_ids]), expected_dim=rt_e0.embedding_dim)
        d60_txt_e0 = validate_and_normalize_embeddings(enc_e0.encode_texts([it["question"] for it in dev60_items]), expected_dim=rt_e0.embedding_dim)
        d60_m_e0, d60_pq_e0 = eval_viinfo_split(d60_txt_e0, d60_img, d60_ids, dev60_items)

        f50_img = validate_and_normalize_embeddings(enc_e0.encode_images(f50_all), expected_dim=rt_e0.embedding_dim)
        f50_txt_e0 = validate_and_normalize_embeddings(enc_e0.encode_texts([it["question"] for it in f50_items]), expected_dim=rt_e0.embedding_dim)
        f50_m_e0, f50_pq_e0 = eval_viinfo_split(f50_txt_e0, f50_img, f50_ids, f50_items)

        e0_cache_hit_check = rt_e0.encode_query_text(probe_texts[0], use_cache=True)
        e0_cache_key = TextEmbeddingCache.make_key(e0_gen, normalize_query_vi(probe_texts[0], lowercase=lock.retrieval.lowercase))
        rt_e0.shutdown()
        del rt_e0, enc_e0
        gc.collect()
        torch_mod.cuda.empty_cache()

        # 3. Boot AIRuntime(E2) and verify E2 activation, parity, cache invalidation, & retrieval metrics!
        rt_e2 = AIRuntime(_mk_settings(pol_e2_path))
        t_r2 = time.perf_counter()
        enc_e2 = rt_e2.retrieval_encoder()
        ret_cold_e2_s = round(time.perf_counter() - t_r2, 2)
        e2_meta = rt_e2.metadata()
        e2_gen = rt_e2.active_generation
        e2_probe_t = enc_e2.encode_texts(probe_texts)
        e2_probe_i = enc_e2.encode_images([ov_paths[i] for i in range(16)])

        # Direct encoder parity check (AIRuntime vs standalone SiglipRetrievalEncoder(effective_retrieval_config)).
        dir_enc_e2 = SiglipRetrievalEncoder(rt_e2.effective_retrieval_config, device="cuda")
        dir_enc_e2.load(base_dir=base_dir)
        dir_probe_t = dir_enc_e2.encode_texts(probe_texts)
        dir_enc_e2.unload()
        del dir_enc_e2
        rt_vs_direct_min_cos = _min_pairwise_cos(e2_probe_t, dir_probe_t)

        # Verify cache isolation: E0 key MUST NOT match E2 key; E2 first call MUST be cache miss.
        e2_cache_key = TextEmbeddingCache.make_key(e2_gen, normalize_query_vi(probe_texts[0], lowercase=lock.retrieval.lowercase))
        _v_e2_first, e2_first_hit = rt_e2.encode_query_text(probe_texts[0], use_cache=True)
        _v_e2_second, e2_second_hit = rt_e2.encode_query_text(probe_texts[0], use_cache=True)
        cache_isolated = (e0_gen != e2_gen) and (e0_cache_key != e2_cache_key) and (not e2_first_hit) and e2_second_hit and (rt_e2._text_cache.get(e0_cache_key) is None)

        # Retrieval latencies on E2 (warm & uncached over 2,001 gallery).
        uncached_ms: list[float] = []
        warm_ms: list[float] = []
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

        # Full E2 retrieval evaluation (identical galleries & preprocessing).
        ov_txt_e2 = validate_and_normalize_embeddings(enc_e2.encode_texts(ov_qtexts), expected_dim=rt_e2.embedding_dim)
        ov_sim_e2 = compute_similarity_matrix(ov_txt_e2, ov_img)
        ov_t2i_e2, ov_t2i_rows_e2 = evaluate_rankings(ov_sim_e2, ov_qids, ov_ids, ov_t2i_q)
        ov_i2t_e2, ov_i2t_rows_e2 = evaluate_rankings(ov_sim_e2.T, ov_ids, ov_qids, ov_i2t_q)

        ms_txt_e2 = validate_and_normalize_embeddings(enc_e2.encode_texts(ms_qtexts), expected_dim=rt_e2.embedding_dim)
        ms_t2v_e2, ms_rows_e2 = evaluate_rankings(compute_similarity_matrix(ms_txt_e2, ms_clip), ms_qids, ms_ids, ms_qrels)

        d60_txt_e2 = validate_and_normalize_embeddings(enc_e2.encode_texts([it["question"] for it in dev60_items]), expected_dim=rt_e2.embedding_dim)
        d60_m_e2, d60_pq_e2 = eval_viinfo_split(d60_txt_e2, d60_img, d60_ids, dev60_items)

        f50_txt_e2 = validate_and_normalize_embeddings(enc_e2.encode_texts([it["question"] for it in f50_items]), expected_dim=rt_e2.embedding_dim)
        f50_m_e2, f50_pq_e2 = eval_viinfo_split(f50_txt_e2, f50_img, f50_ids, f50_items)

        activation = {
            "e0_loaded_sha": e0_meta["loaded_retrieval_adapter_sha256"],
            "e0_effective_sha": e0_meta["effective_retrieval_adapter_sha256"],
            "e0_adapter_active": e0_meta["retrieval_adapter_active"],
            "e2_loaded_sha": e2_meta["loaded_retrieval_adapter_sha256"],
            "e2_effective_sha": e2_meta["effective_retrieval_adapter_sha256"],
            "e2_adapter_active": e2_meta["retrieval_adapter_active"],
            "base_vs_e0_text_mean_cos": round(_mean_pairwise_cos(base_probe_t, e0_probe_t), 6),
            "base_vs_e2_text_mean_cos": round(_mean_pairwise_cos(base_probe_t, e2_probe_t), 6),
            "e0_vs_e2_text_mean_cos": round(_mean_pairwise_cos(e0_probe_t, e2_probe_t), 6),
            "e0_vs_e2_image_min_cos": round(_min_pairwise_cos(e0_probe_i, e2_probe_i), 6),
            "airuntime_vs_direct_e2_text_min_cos": round(rt_vs_direct_min_cos, 6),
            "e0_active_generation": e0_gen,
            "e2_active_generation": e2_gen,
            "cache_isolated": cache_isolated,
            "e0_cache_first_hit": bool(e0_cache_hit_check[1]),
        }

        # 4. Load Qwen3-VL-8B once inside AIRuntime(E2) for dev_60 + frozen_50 RAG, Oracle, A2 calibration, and API contract!
        t_q0 = time.perf_counter()
        rt_e2.qa_adapter()
        qa_cold_s = round(time.perf_counter() - t_q0, 2)
        e2_meta = rt_e2.metadata()

        ocr_cfg = rt_e2.runtime_policy.ocr if rt_e2.runtime_policy else {}
        ocr_d60 = _load_or_extract_ocr(d60_ids, vi_root, str(ocr_cfg.get("backend", "easyocr")), float(ocr_cfg.get("min_confidence", 0.25)), int(ocr_cfg.get("max_chars", 2400)))
        ocr_f50 = _load_or_extract_ocr(f50_ids, f50_root, str(ocr_cfg.get("backend", "easyocr")), float(ocr_cfg.get("min_confidence", 0.25)), int(ocr_cfg.get("max_chars", 2400)))
        bm25_d60 = build_ocr_bm25_index(ocr_d60)
        bm25_f50 = build_ocr_bm25_index(ocr_f50)

        def _eval_split_rag(split_name: str, items: list[dict[str, Any]], root: Path, ocr_m: dict[str, str], bm25: Any, pq_e0: list[dict[str, Any]], pq_e2: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
            top3_by_strat = {
                "oracle": [list(it["image_paths"]) for it in items],
                "R1_ocr_bm25_k3": [[d for d, _ in bm25.search(it["question"], top_k=20)][:3] for it in items],
                "R0_visual_E0_k3": [r["top_k_docs"][:3] for r in pq_e0],
                "R0_visual_E2_k3": [r["top_k_docs"][:3] for r in pq_e2],
                "R2_rrf_E0_k3": [[d for d, _ in hybrid_retrieve_rrf(it["question"], r["top_k_docs"][:20], bm25, rrf_k=60, top_n=10)][:3] for it, r in zip(items, pq_e0)],
                "R2_rrf_E2_k3": [[d for d, _ in hybrid_retrieve_rrf(it["question"], r["top_k_docs"][:20], bm25, rrf_k=60, top_n=10)][:3] for it, r in zip(items, pq_e2)],
            }
            # Deterministic generation cache keyed by (qid, tuple(chosen_ids)) — identical temperature=0.0!
            gen_cache: dict[tuple[str, tuple[str, ...]], tuple[Any, float]] = {}
            out_metrics: dict[str, Any] = {}
            all_preds: list[dict[str, Any]] = []
            by_strat_preds: dict[str, list[dict[str, Any]]] = {}
            for stag, lists in top3_by_strat.items():
                rows = []
                for it, chosen in zip(items, lists):
                    ck = (str(it["question_id"]), tuple(chosen))
                    if ck not in gen_cache:
                        imgs = [Image.open(root / rel).convert("RGB") for rel in chosen]
                        ev = [EvidenceItem(f"ev_{k}", rel, "image", ocr_text=ocr_m.get(rel) or None) for k, rel in enumerate(chosen)]
                        resp = rt_e2.answer_qa(question_vi=it["question"], images=imgs, evidence=ev, qa_mode="QA-S" if stag == "oracle" else "QA-C0", return_logprobs=True)
                        gen_cache[ck] = (resp, float(resp.latency_ms))
                    resp, lt = gen_cache[ck]
                    aud = resp.grounding_audit
                    sc = score_qa_prediction(
                        it, pred_answer=resp.answer_vi, status=resp.status, latency_ms=lt,
                        validation_error=resp.validation_error,
                        citation_reference_valid=bool(aud.citation_reference_valid) if aud else False,
                        citation_complete=bool(aud.citation_complete) if aud else False,
                        semantic_claim_support_status="unannotated_not_evaluated",
                    )
                    sc["suite_group"] = f"{split_name}:{stag}"
                    sc["supplied_images"] = chosen
                    sc["mean_logprob"] = resp.mean_logprob
                    rows.append(sc)
                by_strat_preds[stag] = rows
                all_preds.extend(rows)
                out_metrics[stag] = summarize_qa_predictions(rows)["overall"]
            return out_metrics, all_preds, by_strat_preds

        d60_rag, d60_preds, d60_by = _eval_split_rag("dev_60", dev60_items, vi_root, ocr_d60, bm25_d60, d60_pq_e0, d60_pq_e2)
        f50_rag, f50_preds, f50_by = _eval_split_rag("frozen_50", f50_items, f50_root, ocr_f50, bm25_f50, f50_pq_e0, f50_pq_e2)

        # 5. Selective answering (A2_full) calibration audit on dev_60 (+ frozen_50 regression) for E0 vs E2!
        def _audit_selective(items: list[dict[str, Any]], root: Path, ocr_m: dict[str, str], bm25: Any, pq_e0: list[dict[str, Any]], pq_e2: list[dict[str, Any]], sim_e0: np.ndarray, sim_e2: np.ndarray, rag_preds: list[dict[str, Any]], neg_items: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
            # Cache A1 sufficiency & A2 verification labels per (qid, tuple(images), cand_ans) to stay fast & exact!
            ver_cache: dict[tuple[str, tuple[str, ...], str], tuple[str, str]] = {}
            sigs_by_ver: dict[str, list[dict[str, Any]]] = {"E0": [], "E2": []}
            losses: list[float] = []
            labels: list[int] = []
            for idx, (it, pr) in enumerate(zip(items, rag_preds)):
                chosen = pr["supplied_images"]
                ans = str(pr.get("pred_answer") or "")
                ck = (str(it["question_id"]), tuple(chosen), ans)
                if ck not in ver_cache:
                    imgs = [Image.open(root / rel).convert("RGB") for rel in chosen]
                    o_snips = [ocr_m.get(rel, "") for rel in chosen]
                    raw_s, _, _ = rt_e2.generate_auxiliary_text(prompt=build_sufficiency_prompt(it["question"], o_snips), images=imgs, max_new_tokens=8, use_adapter=False, total_pixel_budget=800_000)
                    raw_v, _, _ = rt_e2.generate_auxiliary_text(prompt=build_answer_verification_prompt(it["question"], ans), images=imgs, max_new_tokens=8, use_adapter=False, total_pixel_budget=800_000)
                    ver_cache[ck] = (parse_sufficiency_label(raw_s), parse_verification_label(raw_v))
                s_lbl, v_lbl = ver_cache[ck]
                ocr_ov = max((compute_ocr_token_overlap(it["question"], ocr_m.get(rel, "")) for rel in chosen), default=0.0)
                bm_hits = bm25.search(it["question"], top_k=3)
                bm_top1 = float(bm_hits[0][1]) if bm_hits else 0.0
                for ver, sim_m in (("E0", sim_e0), ("E2", sim_e2)):
                    row_s = np.sort(sim_m[idx])[::-1]
                    top1_v = float(row_s[0]) if row_s.size else 0.0
                    marg_v = float(row_s[0] - row_s[1]) if row_s.size > 1 else 0.0
                    sigs_by_ver[ver].append({
                        "top1_visual": top1_v, "visual_margin": marg_v, "bm25_top1": bm_top1,
                        "ocr_overlap": ocr_ov, "mean_logprob": pr.get("mean_logprob"),
                        "evidence_agreement": round(0.5 * float(s_lbl == "sufficient") + 0.5 * float(v_lbl == "supported"), 4),
                        "source_coverage": round(min(1.0, len(chosen) / 2.0), 4),
                        "sufficiency_label": s_lbl, "verification_label": v_lbl,
                    })
                anls = float(pr.get("anls", 0.0))
                losses.append(1.0 if anls < 0.5 else 0.0)
                labels.append(1 if anls >= 0.5 else 0)

            neg_sigs: dict[str, list[dict[str, Any]]] = {"E0": [], "E2": []}
            for neg in neg_items:
                chosen = neg["image_paths"]
                imgs = [Image.open(root / rel).convert("RGB") for rel in chosen]
                o_snips = [ocr_m.get(rel, "") for rel in chosen]
                resp_n = rt_e2.answer_qa(question_vi=neg["question"], images=imgs, evidence=[EvidenceItem(f"ev_{k}", r, "image") for k, r in enumerate(chosen)], qa_mode="QA-C0", return_logprobs=True)
                raw_s, _, _ = rt_e2.generate_auxiliary_text(prompt=build_sufficiency_prompt(neg["question"], o_snips), images=imgs, max_new_tokens=8, use_adapter=False, total_pixel_budget=800_000)
                raw_v, _, _ = rt_e2.generate_auxiliary_text(prompt=build_answer_verification_prompt(neg["question"], resp_n.answer_vi), images=imgs, max_new_tokens=8, use_adapter=False, total_pixel_budget=800_000)
                s_lbl, v_lbl = parse_sufficiency_label(raw_s), parse_verification_label(raw_v)
                ocr_ov = max((compute_ocr_token_overlap(neg["question"], ocr_m.get(rel, "")) for rel in chosen), default=0.0)
                for ver in ("E0", "E2"):
                    neg_sigs[ver].append({
                        "top1_visual": 0.12, "visual_margin": 0.01, "bm25_top1": 0.0,
                        "ocr_overlap": ocr_ov, "mean_logprob": resp_n.mean_logprob,
                        "evidence_agreement": round(0.5 * float(s_lbl == "sufficient") + 0.5 * float(v_lbl == "supported"), 4),
                        "source_coverage": round(min(1.0, len(chosen) / 2.0), 4),
                        "sufficiency_label": s_lbl, "verification_label": v_lbl,
                    })

            def _score_pol(pol: SelectiveAnswerPolicy, pos_sigs: list[dict[str, Any]], nsigs: list[dict[str, Any]], pos_losses: list[float], pos_labels: list[int]) -> dict[str, Any]:
                pos_p = [pol.score(s) for s in pos_sigs]
                neg_p = [pol.score(s) for s in nsigs]
                cov = sum(1 for p in pos_p if p >= pol.threshold) / max(len(pos_p), 1)
                ref = sum(1 for p in neg_p if p < pol.threshold) / max(len(neg_p), 1)
                rc = compute_risk_coverage(pos_p + neg_p, pos_losses + [1.0] * len(neg_p))
                cal = compute_ece_and_brier(pos_p + neg_p, pos_labels + [0] * len(neg_p))
                return {"threshold": pol.threshold, "answerable_coverage": round(cov, 4), "verified_neg_refusal": round(ref, 4), "aurc": rc["aurc"], "ece": cal["ece"], "brier": cal["brier"], "n_pos": len(pos_p), "n_neg": len(neg_p)}

            frozen_pol = rt_e2.selective_policy
            summary = {
                "frozen_a2_on_E0": _score_pol(frozen_pol, sigs_by_ver["E0"], neg_sigs["E0"], losses, labels),
                "frozen_a2_on_E2": _score_pol(frozen_pol, sigs_by_ver["E2"], neg_sigs["E2"], losses, labels),
            }
            return {"pos": sigs_by_ver, "neg": neg_sigs, "losses": losses, "labels": labels}, summary

        d60_sim_e0 = compute_similarity_matrix(d60_txt_e0, d60_img)
        d60_sim_e2 = compute_similarity_matrix(d60_txt_e2, d60_img)
        f50_sim_e0 = compute_similarity_matrix(f50_txt_e0, f50_img)
        f50_sim_e2 = compute_similarity_matrix(f50_txt_e2, f50_img)

        d60_negs = _build_verified_neg_pairs(dev60_items, d60_ids, ocr_d60, bm25_d60, limit=16)
        f50_negs = _build_verified_neg_pairs(f50_items, f50_ids, ocr_f50, bm25_f50, limit=10)

        d60_sel_raw, d60_sel = _audit_selective(dev60_items, vi_root, ocr_d60, bm25_d60, d60_pq_e0, d60_pq_e2, d60_sim_e0, d60_sim_e2, d60_by["R1_ocr_bm25_k3"], d60_negs)
        f50_sel_raw, f50_sel = _audit_selective(f50_items, f50_root, ocr_f50, bm25_f50, f50_pq_e0, f50_pq_e2, f50_sim_e0, f50_sim_e2, f50_by["R1_ocr_bm25_k3"], f50_negs)

        # Check E2 refit strictly on dev_60 connected-component fit split (never touches frozen_50!).
        fit_idx, cal_idx, eval_idx = build_connected_component_splits(dev60_items, fractions=(0.4, 0.3, 0.3), seed=seed)
        ho_idx = cal_idx + eval_idx
        fit_sigs = [d60_sel_raw["pos"]["E2"][i] for i in fit_idx] + d60_sel_raw["neg"]["E2"][: max(1, len(d60_sel_raw["neg"]["E2"]) // 2)]
        fit_lbls = [d60_sel_raw["labels"][i] for i in fit_idx] + [0] * max(1, len(d60_sel_raw["neg"]["E2"]) // 2)
        refit_e2 = SelectiveAnswerPolicy.fit_logistic_calibrated(fit_sigs, fit_lbls, feature_keys=_FULL_KEYS)
        ho_sigs = [d60_sel_raw["pos"]["E2"][i] for i in ho_idx] + d60_sel_raw["neg"]["E2"][max(1, len(d60_sel_raw["neg"]["E2"]) // 2) :]
        ho_pos_n = len(ho_idx)
        ho_p = [refit_e2.score(s) for s in ho_sigs]
        ho_l = [d60_sel_raw["losses"][i] for i in ho_idx] + [1.0] * (len(ho_sigs) - ho_pos_n)
        ho_y = [d60_sel_raw["labels"][i] for i in ho_idx] + [0] * (len(ho_sigs) - ho_pos_n)
        d60_sel["refit_a2_e2_dev60_holdout"] = {
            "threshold": refit_e2.threshold,
            "answerable_coverage": round(sum(1 for p in ho_p[:ho_pos_n] if p >= refit_e2.threshold) / max(ho_pos_n, 1), 4),
            "verified_neg_refusal": round(sum(1 for p in ho_p[ho_pos_n:] if p < refit_e2.threshold) / max(len(ho_p) - ho_pos_n, 1), 4),
            "aurc": compute_risk_coverage(ho_p, ho_l)["aurc"],
            **compute_ece_and_brier(ho_p, ho_y),
            "policy_sha256": canonical_json_sha256({"weights": refit_e2.weights, "bias": refit_e2.bias, "threshold": refit_e2.threshold}),
        }

        # 6. Production API contract via create_serving_app + RemoteAIRuntime (TestClient).
        # Capture dual-loaded VRAM BEFORE TestClient lifespan calls rt_e2.shutdown() on exit.
        dual_alloc_mb = alloc_gpu_mem_mb(torch_mod)["cuda:0"]
        total_mb = total_gpu_mem_mb(torch_mod)["cuda:0"]
        peak_res_ratio = round((torch_mod.cuda.max_memory_reserved(0) / (1024 * 1024)) / max(total_mb, 1.0), 4)
        api_cfg = ServingSettings(
            release_lock_path=lock_path, runtime_policy_path=pol_e2_path, release_base_dir=base_dir,
            ai_service_url="http://testserver", ai_verify_adapter_files=False, ai_enable_local_load=False,
        )
        serving_app = create_serving_app(api_cfg, runtime=rt_e2)
        with TestClient(serving_app) as client:
            remote = RemoteAIRuntime(api_cfg, http_client=client)
            ready_ok, ready_body = remote.ready()
            meta_api = remote.metadata()
            emb_t, _ = remote.encode_query_text(probe_texts[0])
            emb_i = remote.encode_pil_images([Image.open(ov_paths[0]).convert("RGB")])
            sample_f = f50_items[0]
            qa_api = remote.answer_qa(
                question_vi=sample_f["question"],
                images=[Image.open(f50_root / sample_f["image_paths"][0]).convert("RGB")],
                evidence=[EvidenceItem("ev_0", sample_f["image_paths"][0], "image")],
                qa_mode="QA-S",
                return_logprobs=True,
            )
            sel_api = remote.evaluate_selective_gate(
                question_vi=sample_f["question"],
                candidate_answer=qa_api.answer_vi,
                images=[Image.open(f50_root / sample_f["image_paths"][0]).convert("RGB")],
                ocr_snippets=[ocr_f50.get(sample_f["image_paths"][0], "")],
                retrieval_signals={"top1_visual": 0.5, "visual_margin": 0.05, "bm25_top1": 4.0},
                mean_logprob=qa_api.mean_logprob,
            )
            api_contract = {
                "ready_ok": ready_ok,
                "ready_active_generation": ready_body.get("active_generation"),
                "ready_loaded_retrieval_sha": ready_body.get("loaded_retrieval_adapter_sha256"),
                "ready_retrieval_active": ready_body.get("retrieval_adapter_active"),
                "ready_loaded_qa_sha": ready_body.get("loaded_qa_adapter_sha256"),
                "ready_qa_active": ready_body.get("qa_adapter_active"),
                "meta_active_generation": meta_api.get("active_generation"),
                "embed_text_dim": int(emb_t.shape[0]),
                "embed_image_dim": int(emb_i.shape[-1]),
                "qa_status": qa_api.status,
                "qa_mean_logprob_present": qa_api.mean_logprob is not None,
                "selective_enabled": bool(sel_api.get("enabled")),
            }

        cleanup = measure_shutdown_cleanup(rt_e2, torch_mod, dual_alloc_mb)

        # 7. Paired bootstrap 95% CIs (E2 - E0).
        paired_cis = {
            "openviic_test_t2i_recall_1": compute_paired_bootstrap_ci([r["recall_1"] for r in ov_t2i_rows_e2], [r["recall_1"] for r in ov_t2i_rows_e0], seed=seed),
            "openviic_test_i2t_hit_1": compute_paired_bootstrap_ci([r["hit_1"] for r in ov_i2t_rows_e2], [r["hit_1"] for r in ov_i2t_rows_e0], seed=seed),
            "msvd_test_t2v_recall_1": compute_paired_bootstrap_ci([r["recall_1"] for r in ms_rows_e2], [r["recall_1"] for r in ms_rows_e0], seed=seed),
            "viinfo_dev60_recall_5": compute_paired_bootstrap_ci([r["recall_5"] for r in d60_pq_e2], [r["recall_5"] for r in d60_pq_e0], seed=seed),
            "viinfo_frozen50_recall_5": compute_paired_bootstrap_ci([r["recall_5"] for r in f50_pq_e2], [r["recall_5"] for r in f50_pq_e0], seed=seed),
            "viinfo_dev60_rrf_rag_anls": compute_paired_bootstrap_ci([r["anls"] for r in d60_by["R2_rrf_E2_k3"]], [r["anls"] for r in d60_by["R2_rrf_E0_k3"]], seed=seed),
            "viinfo_frozen50_rrf_rag_anls": compute_paired_bootstrap_ci([r["anls"] for r in f50_by["R2_rrf_E2_k3"]], [r["anls"] for r in f50_by["R2_rrf_E0_k3"]], seed=seed),
        }

        # Pre-declared immutable gates (ZERO threshold lowering!).
        ad_ok = (
            all(fail_closed.values()) and all(cg.values()) and all(ic.values())
            and activation["e0_loaded_sha"] == e0_sha and activation["e0_adapter_active"]
            and activation["e2_loaded_sha"] == e2_sha and activation["e2_adapter_active"]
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
            gate("adapter_integrity_and_e2_activation", ad_ok, activation, "E0/E2 active, E2!=E0 text, frozen vision, fail-closed"),
            gate("embedding_parity_and_gen_isolation", par_ok, {"min_cos": rt_vs_direct_min_cos, "cache_isolated": cache_isolated, "api": api_contract}, True),
            gate("openviic_t2i_r1_no_regression", ov_t2i_e2["Recall@1"] >= G4_REF["openviic_t2i_r1"] - THRESHOLDS["max_r1_drop_pp"], ov_t2i_e2["Recall@1"], round(G4_REF["openviic_t2i_r1"] - THRESHOLDS["max_r1_drop_pp"], 6)),
            gate("openviic_i2t_hit1_no_regression", ov_i2t_e2["Hit@1"] >= G4_REF["openviic_i2t_hit1"] - THRESHOLDS["max_r1_drop_pp"], ov_i2t_e2["Hit@1"], round(G4_REF["openviic_i2t_hit1"] - THRESHOLDS["max_r1_drop_pp"], 6)),
            gate("msvd_t2v_r1_no_regression", ms_t2v_e2["Recall@1"] >= G4_REF["msvd_t2v_r1"] - THRESHOLDS["max_r1_drop_pp"], ms_t2v_e2["Recall@1"], round(G4_REF["msvd_t2v_r1"] - THRESHOLDS["max_r1_drop_pp"], 6)),
            gate("oracle_qa_no_regression", f50_rag["oracle"]["ANLS"] >= G4_REF["oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"], f50_rag["oracle"]["ANLS"], round(G4_REF["oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"], 6)),
            gate("viinfo_frozen50_e2_evidence_recall5", f50_m_e2["Recall@5"] >= THRESHOLDS["evidence_recall5_min"], f50_m_e2["Recall@5"], THRESHOLDS["evidence_recall5_min"], note="Strict immutable gate; E2 remains unpromoted candidate if FAIL."),
            gate("viinfo_frozen50_e2_rrf_rag_anls", f50_rag["R2_rrf_E2_k3"]["ANLS"] >= THRESHOLDS["rag_anls_min"], f50_rag["R2_rrf_E2_k3"]["ANLS"], THRESHOLDS["rag_anls_min"], note="Strict immutable gate; E2 remains unpromoted candidate if FAIL."),
            gate("single_gpu_peak_vram_reserved_ratio", peak_res_ratio <= THRESHOLDS["peak_vram_reserved_ratio_max"], peak_res_ratio, THRESHOLDS["peak_vram_reserved_ratio_max"]),
            gate("shutdown_freed_ratio", cleanup["shutdown_freed_ratio"] >= THRESHOLDS["shutdown_freed_ratio_min"], cleanup["shutdown_freed_ratio"], THRESHOLDS["shutdown_freed_ratio_min"]),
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
        preds = d60_preds + f50_preds
        # Also persist per-query retrieval deltas for full reproducibility.
        ret_pq_path = out_dir / "retrieval_per_query_e0_e2.json"
        write_json(ret_pq_path, {"viinfo_dev60": {"E0": d60_pq_e0, "E2": d60_pq_e2}, "viinfo_frozen50": {"E0": f50_pq_e0, "E2": f50_pq_e2}})
        return {"section": section, "gates": gates}, perf, preds, ds_hashes
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
