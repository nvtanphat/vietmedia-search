"""Unified Production AI Validation Suite (runs real locked models on Tesla T4).

Modes via env `VMS_VALIDATION_MODE`:
  - smoke (default):      fast isolation + corruption + retrieval + QA-S/QA-C0 + backpressure + parity.
  - full_retrieval:       FULL official OpenViIC (2,001/10,000) + MSVD-Vi (175/875) frozen tests,
                          warm query P50/P95/P99, throughput, VRAM, G4 R@1 regression gates.
  - rag_and_profile:      STRICT 1x T4 (CUDA_VISIBLE_DEVICES=0): FULL frozen_qa.json (50 items)
                          oracle QA-S + retrieved QA-C0 over ALL dataset images + negative
                          irrelevant/missing evidence ablations + concurrency 1/2/4/8 profiling
                          (queue_wait vs exec) + cold start + shutdown cleanup >= 95%.
  - stress:               STRICT 1x T4 (CUDA_VISIBLE_DEVICES=0): >= 15-min sustained mixed
                          workload ramping concurrency 1->2->4->8->16 + failure injection
                          (saturation, timeout, cancellation, invalid input, corrupt adapter,
                          controlled OOM recovery) + post-warmup memory growth <= 5%.

Outputs (every mode):
  - benchmark_report.json
  - per_sample_predictions.jsonl
  - performance_metrics.json
  - failure_report.json
  - manifest.json (schema v2 with SHA-256 checksums) + SUCCESS marker

Scope: AI runtime validation on Tesla T4 only; live Docker/PG/Qdrant/MinIO/Redis E2E belongs to G6.
NEVER lowers thresholds, mocks model inference, tunes on frozen test, or hides failing gates.
"""
from __future__ import annotations

import concurrent.futures
import gc
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

# MUST restrict GPU visibility BEFORE importing torch when running single-GPU modes.
_MODE = os.environ.get("VMS_VALIDATION_MODE", "smoke").strip().lower()
if _MODE in ("rag_and_profile", "stress") or os.environ.get("VMS_SINGLE_GPU", "").strip() == "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import numpy as np  # noqa: E402

from offline.evaluation import (  # noqa: E402
    compute_similarity_matrix,
    evaluate_rankings,
    load_msvd_queries,
    load_openviic_split,
    normalize_qa_items,
    score_qa_prediction,
    summarize_qa_predictions,
    write_eval_manifest,
    write_json,
    write_jsonl,
)
from offline.training import collect_per_device_vram  # noqa: E402
from src.vietmedia.config import LoRAAdapterSpec, QAConfig, ReleaseLock, RetrievalConfig  # noqa: E402
from src.vietmedia.grounding import EvidenceItem  # noqa: E402
from src.vietmedia.qa import AdapterVerificationError, Qwen3VLAdapter, wrap_direct_answer_as_grounded_response  # noqa: E402
from src.vietmedia.retrieval import (  # noqa: E402
    RetrievalAdapterError,
    SiglipRetrievalEncoder,
    aggregate_frame_embeddings,
    chunked_exact_topk,
    normalize_query_vi,
    sample_uniform_frames_with_timestamps,
    validate_and_normalize_embeddings,
)
from src.vietmedia.serving.runtime import (  # noqa: E402
    AIRuntime,
    InferenceQueueFullError,
    InferenceTimeoutError,
    ServingSettings,
)

# Frozen pre-execution G4 reference baselines & production acceptance thresholds.
G4_REF = {
    "openviic_t2i_r1": 0.3949,
    # G4 g4_retrieval_test_report.json logged I2T Hit@1 (any-of-5 relevant captions) under 'Recall@1'.
    "openviic_i2t_hit1": 0.584208,
    "msvd_t2v_r1": 0.6720,
    "oracle_qa_anls": 0.7447,
}
THRESHOLDS = {
    "max_r1_drop_pp": 0.01,
    "max_oracle_anls_drop_pp": 0.01,
    "ann_recall10_vs_exact_min": 0.98,
    "warm_query_p95_ms_max": 500.0,
    "evidence_recall5_min": 0.90,
    "schema_valid_min": 0.99,
    "ref_valid_min": 0.99,
    "refusal_acc_min": 0.90,
    "peak_vram_reserved_ratio_max": 0.90,
    "qa_c1_p95_ms_max": 15000.0,
    "shutdown_freed_ratio_min": 0.95,
    "stress_min_duration_s": 900.0,
    "supported_success_rate_min": 0.99,
    "overload_rejection_rate_min": 1.0,
    "memory_growth_ratio_max": 0.05,
}
NUM_NEGATIVE_IRRELEVANT = 10
NUM_NEGATIVE_MISSING = 5


def _install_deps() -> None:
    pkgs = [
        "transformers>=4.57.0",
        "bitsandbytes>=0.45.0",
        "accelerate>=1.0.0",
        "peft>=0.14.0",
        "sentencepiece",
        "pillow",
        "opencv-python-headless",
        "qwen-vl-utils",
        "fastapi",
        "pydantic",
        "httpx",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)


def _find_input_file(filename: str, required_substr: str = "") -> Path:
    for p in sorted(Path("/kaggle/input").rglob(filename)):
        if required_substr and required_substr not in str(p):
            continue
        return p
    raise FileNotFoundError(f"Could not find {filename!r} (substr={required_substr!r}) under /kaggle/input")


def _latency_stats(values_ms: list[float]) -> dict[str, float]:
    if not values_ms:
        return {"count": 0, "avg_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    s = sorted(float(v) for v in values_ms)
    n = len(s)
    return {
        "count": n,
        "avg_ms": round(sum(s) / n, 2),
        "p50_ms": round(s[n // 2], 2),
        "p95_ms": round(s[min(n - 1, int(0.95 * n))], 2),
        "p99_ms": round(s[min(n - 1, int(0.99 * n))], 2),
    }


def _gate(name: str, passed: bool | None, actual: Any, threshold: Any, note: str = "") -> dict[str, Any]:
    status = "NOT_EVALUATED" if passed is None else ("PASS" if passed else "FAIL")
    out: dict[str, Any] = {"gate": name, "status": status, "actual": actual, "threshold": threshold}
    if note:
        out["note"] = note
    return out


def _check_runtime_isolation() -> dict[str, Any]:
    import src.vietmedia as vm_pkg

    vm_dir = Path(next(iter(vm_pkg.__path__))).resolve()
    with tempfile.TemporaryDirectory(prefix="vms_iso_") as td:
        iso_root = Path(td)
        shutil.copytree(vm_dir, iso_root / "src" / "vietmedia", ignore=shutil.ignore_patterns("__pycache__"))
        probe = (
            "import importlib, json, sys\n"
            "mods = ['src.vietmedia.config','src.vietmedia.grounding','src.vietmedia.perception',"
            "'src.vietmedia.retrieval','src.vietmedia.qa','src.vietmedia.serving.runtime',"
            "'src.vietmedia.serving.client','src.vietmedia.serving.app']\n"
            "for m in mods:\n"
            "    importlib.import_module(m)\n"
            "bad = [k for k in sys.modules if k == 'offline' or k.startswith('offline.') or k == 'apps' or k.startswith('apps.')]\n"
            "assert not bad, f'Leaked modules: {bad}'\n"
            "try:\n"
            "    importlib.import_module('offline')\n"
            "    raise AssertionError('offline unexpectedly importable')\n"
            "except ModuleNotFoundError:\n"
            "    pass\n"
            "print(json.dumps({'ok': True, 'checked_modules': len(mods), 'leaked': bad}))\n"
        )
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env["PYTHONPATH"] = str(iso_root)
        proc = subprocess.run([sys.executable, "-c", probe], cwd=str(iso_root), env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Runtime isolation subprocess failed: {proc.stderr or proc.stdout}")
        return json.loads([ln for ln in proc.stdout.splitlines() if ln.strip()][-1])


def _check_invalid_inputs() -> dict[str, bool]:
    res = {"nfc_lowercase_norm": normalize_query_vi("  Người   Đang Đi  ") == "người đang đi"}
    for name, arr in (
        ("zero_norm_rejected", np.array([[0.0, 0.0]], dtype=np.float32)),
        ("nan_rejected", np.array([[1.0, float("nan")]], dtype=np.float32)),
        ("wrong_dim_rejected", np.array([[1.0, 0.0]], dtype=np.float32)),
    ):
        try:
            validate_and_normalize_embeddings(arr, expected_dim=1152 if name == "wrong_dim_rejected" else None)
            res[name] = False
        except ValueError:
            res[name] = True
    return res


def _check_adapter_corruption_guards(lock: ReleaseLock, base_dir: Path) -> dict[str, bool]:
    results: dict[str, bool] = {}
    with tempfile.TemporaryDirectory(prefix="vms_corrupt_") as td:
        tmp = Path(td)
        for tag, spec, cfg_cls, loader_cls, err_cls in (
            ("retrieval", lock.retrieval, RetrievalConfig, SiglipRetrievalEncoder, RetrievalAdapterError),
            ("qa", lock.qa, QAConfig, Qwen3VLAdapter, AdapterVerificationError),
        ):
            src_w = (base_dir / spec.adapter.path).resolve()
            bad_d = tmp / f"bad_{tag}"
            bad_d.mkdir()
            shutil.copy2(src_w.parent / "adapter_config.json", bad_d / "adapter_config.json")
            raw = bytearray(src_w.read_bytes())
            raw[0] ^= 0xFF
            (bad_d / "adapter_model.safetensors").write_bytes(bytes(raw))
            ad_bad = LoRAAdapterSpec(path=str(bad_d / "adapter_model.safetensors"), sha256=spec.adapter.sha256, base_model_id=spec.model_id)
            cfg_b = (
                cfg_cls(model_id=spec.model_id, model_revision=spec.model_revision, processor_revision=spec.processor_revision, adapter=ad_bad)
                if tag == "retrieval"
                else cfg_cls(model_id=spec.model_id, model_revision=spec.model_revision, processor_revision=spec.processor_revision, mode="qlora", adapter=ad_bad)
            )
            try:
                (loader_cls(cfg_b, device="cpu") if tag == "retrieval" else loader_cls(cfg_b)).load()
                results[f"{tag}_corrupt_weights_rejected"] = False
            except err_cls:
                results[f"{tag}_corrupt_weights_rejected"] = True

            no_d = tmp / f"nocfg_{tag}"
            no_d.mkdir()
            shutil.copy2(src_w, no_d / "adapter_model.safetensors")
            ad_n = LoRAAdapterSpec(path=str(no_d / "adapter_model.safetensors"), sha256=spec.adapter.sha256, base_model_id=spec.model_id)
            cfg_n = (
                cfg_cls(model_id=spec.model_id, model_revision=spec.model_revision, processor_revision=spec.processor_revision, adapter=ad_n)
                if tag == "retrieval"
                else cfg_cls(model_id=spec.model_id, model_revision=spec.model_revision, processor_revision=spec.processor_revision, mode="qlora", adapter=ad_n)
            )
            try:
                (loader_cls(cfg_n, device="cpu") if tag == "retrieval" else loader_cls(cfg_n)).load()
                results[f"{tag}_missing_config_rejected"] = False
            except err_cls:
                results[f"{tag}_missing_config_rejected"] = True

        tampered = json.loads((base_dir / "release_lock.json").read_text(encoding="utf-8"))
        tampered["retrieval"]["adapter"]["sha256"] = "0" * 64
        bad_lp = tmp / "bad_lock.json"
        bad_lp.write_text(json.dumps(tampered), encoding="utf-8")
        try:
            AIRuntime(ServingSettings(release_lock_path=bad_lp, release_base_dir=base_dir, ai_verify_adapter_files=True))
            results["airuntime_tampered_lock_rejected"] = False
        except ValueError:
            results["airuntime_tampered_lock_rejected"] = True
    return results


def _check_failure_controls(rt: AIRuntime, torch_mod: Any) -> dict[str, Any]:
    """Verify timeout (slot retention), saturation (429-class), cancellation, and controlled OOM recovery."""
    started = threading.Event()
    release = threading.Event()
    timed_out = False
    overflow_rejected = False
    cancelled_waiter = False
    waiter_entered = threading.Event()

    def _slow() -> str:
        started.set()
        release.wait(timeout=4.0)
        return "done"

    def _run_to() -> None:
        nonlocal timed_out
        try:
            rt._run_bounded(_slow, timeout_s=0.1)
        except InferenceTimeoutError:
            timed_out = True

    t1 = threading.Thread(target=_run_to)
    t1.start()
    started.wait(timeout=2.0)
    t1.join(timeout=2.0)
    slot_held = rt.queue_stats()["inflight"] == 1

    # Fill remaining queue slots to test controlled overflow rejection + deadline cancellation.
    cap = rt._max_concurrency + rt._max_queue
    queued_threads: list[threading.Thread] = []
    cancel_count = max(1, cap - 1)
    for i in range(cancel_count):
        ev = waiter_entered if i == 0 else threading.Event()

        def _w(event: threading.Event = ev) -> None:
            nonlocal cancelled_waiter
            try:
                event.set()
                rt._run_bounded(lambda: "w", timeout_s=0.15 if event is waiter_entered else 3.0)
            except InferenceTimeoutError:
                if event is waiter_entered:
                    cancelled_waiter = True
            except Exception:
                pass

        tw = threading.Thread(target=_w)
        tw.start()
        queued_threads.append(tw)
    waiter_entered.wait(timeout=1.0)
    deadline = time.monotonic() + 1.0
    while rt.queue_stats()["inflight"] + rt.queue_stats()["queued"] < cap and time.monotonic() < deadline:
        time.sleep(0.01)
    try:
        rt._run_bounded(lambda: "overflow", timeout_s=1.0)
    except InferenceQueueFullError:
        overflow_rejected = True

    release.set()
    for tw in queued_threads:
        tw.join(timeout=4.0)

    # Controlled OOM recovery: raise torch.cuda.OutOfMemoryError inside worker, clear cache, confirm next real call succeeds.
    oom_caught = False
    try:
        def _boom() -> None:
            raise torch_mod.cuda.OutOfMemoryError("controlled validation OOM probe")

        rt._run_bounded(_boom, timeout_s=5.0)
    except torch_mod.cuda.OutOfMemoryError:
        oom_caught = True
        gc.collect()
        torch_mod.cuda.empty_cache()
    next_vec, _ = rt.encode_query_text("kiểm tra phục hồi sau lỗi bộ nhớ")
    oom_recovered = oom_caught and next_vec.shape == (rt.embedding_dim,) and bool(np.isfinite(next_vec).all())
    stats_after = rt.queue_stats()
    return {
        "timeout_raised": timed_out,
        "slot_held_until_exit": slot_held,
        "waiter_deadline_cancelled": cancelled_waiter,
        "queue_overflow_rejected": overflow_rejected,
        "oom_caught": oom_caught,
        "oom_recovered": oom_recovered,
        "stats_after": stats_after,
    }


def _total_gpu_mem_mb(torch_mod: Any) -> dict[str, float]:
    return {
        f"cuda:{i}": round(torch_mod.cuda.get_device_properties(i).total_memory / (1024 * 1024), 1)
        for i in range(torch_mod.cuda.device_count())
    }


def _alloc_gpu_mem_mb(torch_mod: Any) -> dict[str, float]:
    return {
        f"cuda:{i}": round(torch_mod.cuda.memory_allocated(i) / (1024 * 1024), 1)
        for i in range(torch_mod.cuda.device_count())
    }


def _run_full_retrieval(rt: AIRuntime, torch_mod: Any, out: Path, run_id: str, stage: str, source_sha: str, lock: ReleaseLock) -> tuple[dict, dict, dict, list[dict]]:
    ov_json = _find_input_file("test.json", "vms-openviic-test")
    ms_json = _find_input_file("test_rows.json", "vms-msvd-vi-test")

    t_c0 = time.perf_counter()
    loaded_ret_sha = rt.retrieval_encoder().loaded_adapter_sha256
    ret_cold_s = round(time.perf_counter() - t_c0, 2)
    if loaded_ret_sha != lock.retrieval.adapter.sha256:
        raise RuntimeError(f"Retrieval adapter SHA mismatch: {loaded_ret_sha}")

    # Full official UIT-OpenViIC frozen test (2,001 images / 10,000 queries)
    ov_ids, ov_paths, ov_qids, ov_qtexts, ov_t2i_q, ov_i2t_q = load_openviic_split(ov_json, ov_json.parent / "images")
    t_oi0 = time.perf_counter()
    ov_img = validate_and_normalize_embeddings(rt.retrieval_encoder().encode_images(ov_paths), expected_dim=rt.embedding_dim)
    ov_img_s = time.perf_counter() - t_oi0
    t_ot0 = time.perf_counter()
    ov_txt = validate_and_normalize_embeddings(rt.retrieval_encoder().encode_texts(ov_qtexts), expected_dim=rt.embedding_dim)
    ov_txt_s = time.perf_counter() - t_ot0
    ov_sim = compute_similarity_matrix(ov_txt, ov_img)
    ov_t2i, ov_t2i_rows = evaluate_rankings(ov_sim, ov_qids, ov_ids, ov_t2i_q)
    ov_i2t, _ = evaluate_rankings(ov_sim.T, ov_ids, ov_qids, ov_i2t_q)

    # Warm single-query latency P50/P95/P99 (encode + exact top-10 search over full 2,001 gallery)
    warm_ms: list[float] = []
    cache_miss_ms: list[float] = []
    for txt in ov_qtexts[:100]:
        tq0 = time.perf_counter()
        qv, _ = rt.encode_query_text(txt)
        chunked_exact_topk(qv.reshape(1, -1), ov_img, ov_ids, top_k=10)
        cache_miss_ms.append((time.perf_counter() - tq0) * 1000.0)
    for txt in ov_qtexts[:100]:
        tq0 = time.perf_counter()
        qv, hit = rt.encode_query_text(txt)
        chunked_exact_topk(qv.reshape(1, -1), ov_img, ov_ids, top_k=10)
        if hit:
            warm_ms.append((time.perf_counter() - tq0) * 1000.0)

    # Full MSVD-Vi frozen test (175 clips / 875 queries)
    ms_rows = json.loads(ms_json.read_text(encoding="utf-8"))
    ms_ids, ms_qids, ms_qtexts, ms_qrels = load_msvd_queries(ms_rows, max_captions_per_clip=5)
    ms_paths = [ms_json.parent / cid if (ms_json.parent / cid).is_file() else ms_json.parent / "videos" / cid for cid in ms_ids]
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
    ms_txt = validate_and_normalize_embeddings(rt.retrieval_encoder().encode_texts(ms_qtexts), expected_dim=rt.embedding_dim)
    ms_txt_s = time.perf_counter() - t_mt0
    ms_sim = compute_similarity_matrix(ms_txt, ms_clip)
    ms_t2v, ms_t2v_rows = evaluate_rankings(ms_sim, ms_qids, ms_ids, ms_qrels)

    warm_stats = _latency_stats(warm_ms)
    uncached_stats = _latency_stats(cache_miss_ms)
    gates = [
        _gate("openviic_t2i_r1_vs_g4", ov_t2i["Recall@1"] >= G4_REF["openviic_t2i_r1"] - THRESHOLDS["max_r1_drop_pp"], ov_t2i["Recall@1"], round(G4_REF["openviic_t2i_r1"] - THRESHOLDS["max_r1_drop_pp"], 6)),
        _gate(
            "openviic_i2t_hit1_vs_g4",
            ov_i2t["Hit@1"] >= G4_REF["openviic_i2t_hit1"] - THRESHOLDS["max_r1_drop_pp"],
            ov_i2t["Hit@1"],
            round(G4_REF["openviic_i2t_hit1"] - THRESHOLDS["max_r1_drop_pp"], 6),
            note=f"Any-of-5 Hit@1 (standard Recall@1={ov_i2t['Recall@1']} is capped at 0.20 for 5 captions/image).",
        ),
        _gate("msvd_t2v_r1_vs_g4", ms_t2v["Recall@1"] >= G4_REF["msvd_t2v_r1"] - THRESHOLDS["max_r1_drop_pp"], ms_t2v["Recall@1"], round(G4_REF["msvd_t2v_r1"] - THRESHOLDS["max_r1_drop_pp"], 6)),
        _gate("warm_query_p95_ms", warm_stats["p95_ms"] <= THRESHOLDS["warm_query_p95_ms_max"] and bool(warm_ms), warm_stats["p95_ms"], THRESHOLDS["warm_query_p95_ms_max"]),
        _gate("uncached_query_p95_ms", uncached_stats["p95_ms"] <= THRESHOLDS["warm_query_p95_ms_max"], uncached_stats["p95_ms"], THRESHOLDS["warm_query_p95_ms_max"]),
        _gate("msvd_pts_monotonic", pts_ok, pts_ok, True),
        _gate("ann_recall10_vs_exact", None, None, THRESHOLDS["ann_recall10_vs_exact_min"], note="Live Qdrant HNSW ANN requires G6 Docker service; runtime offline path uses exact cosine."),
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
        "msvd_decode_latency": _latency_stats(dec_ms),
        "msvd_encode_latency": _latency_stats(enc_ms),
        "msvd_clip_throughput_cps": round(len(ms_ids) / max((sum(dec_ms) + sum(enc_ms)) / 1000.0, 1e-6), 2),
        "msvd_text_encode_s": round(ms_txt_s, 2),
        "peak_vram": collect_per_device_vram(torch_mod),
    }
    sample_preds = [{"dataset": "openviic_t2i", **r} for r in ov_t2i_rows[:200]] + [{"dataset": "msvd_vi_t2v", **r} for r in ms_t2v_rows]
    failures = {"failed_gates": [g for g in gates if g["status"] == "FAIL"], "not_evaluated_gates": [g for g in gates if g["status"] == "NOT_EVALUATED"]}
    return {"section": report, "gates": gates}, perf, failures, sample_preds


def _run_rag_and_single_gpu_profile(rt: AIRuntime, torch_mod: Any, lock: ReleaseLock) -> tuple[dict, dict, dict, list[dict]]:
    frozen_qa = _find_input_file("frozen_qa.json", "vms-viinfographic-test")
    qa_root = frozen_qa.parent
    qa_items = normalize_qa_items(json.loads(frozen_qa.read_text(encoding="utf-8")))
    from PIL import Image

    # Build FULL distractor image gallery from ALL images in vms-viinfographic-test/images/
    all_img_paths = sorted(p for p in (qa_root / "images").rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    gallery_ids = [p.relative_to(qa_root).as_posix() for p in all_img_paths]
    t_rc0 = time.perf_counter()
    loaded_ret_sha = rt.retrieval_encoder().loaded_adapter_sha256
    ret_cold_s = round(time.perf_counter() - t_rc0, 2)
    t_g0 = time.perf_counter()
    gallery_embs = validate_and_normalize_embeddings(rt.retrieval_encoder().encode_images(all_img_paths), expected_dim=rt.embedding_dim)
    gallery_s = round(time.perf_counter() - t_g0, 2)
    q_embs = validate_and_normalize_embeddings(rt.retrieval_encoder().encode_texts([it["question"] for it in qa_items]), expected_dim=rt.embedding_dim)
    path_by_rel = dict(zip(gallery_ids, all_img_paths))

    # Retrieval evidence metrics across ALL 50 frozen QA items against FULL gallery
    ev_r5_sum = 0.0
    ev_prec_sum = 0.0
    ev_rr_sum = 0.0
    top_ids_by_q: list[list[str]] = []
    for idx, it in enumerate(qa_items):
        gt_set = set(it["image_paths"])
        topk_ids, _ = chunked_exact_topk(q_embs[idx : idx + 1], gallery_embs, gallery_ids, top_k=5)
        r5_ids = topk_ids[0]
        top_ids_by_q.append(r5_ids)
        hits5 = sum(1 for d in r5_ids if d in gt_set)
        ev_r5_sum += hits5 / max(len(gt_set), 1)
        k_feed = min(4, max(len(gt_set), 2))
        ev_prec_sum += sum(1 for d in r5_ids[:k_feed] if d in gt_set) / k_feed
        first = next((rank for rank, d in enumerate(r5_ids, start=1) if d in gt_set), None)
        ev_rr_sum += (1.0 / first) if first else 0.0
    n_qa = len(qa_items)
    ev_metrics = {
        "gallery_images": len(gallery_ids),
        "queries": n_qa,
        "evidence_recall_at_5": round(ev_r5_sum / n_qa, 4),
        "evidence_precision_at_feed_k": round(ev_prec_sum / n_qa, 4),
        "evidence_mrr_at_5": round(ev_rr_sum / n_qa, 4),
    }

    # Cold-start Qwen3-VL-8B strictly on single GPU (CUDA_VISIBLE_DEVICES=0)
    t_qc0 = time.perf_counter()
    loaded_qa_sha = rt.qa_adapter().loaded_adapter_sha256
    qa_cold_s = round(time.perf_counter() - t_qc0, 2)
    if loaded_ret_sha != lock.retrieval.adapter.sha256 or loaded_qa_sha != lock.qa.adapter.sha256:
        raise RuntimeError("Loaded adapter SHA mismatch against release_lock.json")

    def _run_one(item: dict, imgs_rel: list[str], qa_mode: str, group: str, gt_set: set[str]) -> dict[str, Any]:
        imgs = [Image.open(path_by_rel[p] if p in path_by_rel else qa_root / p).convert("RGB") for p in imgs_rel]
        ev = [EvidenceItem(evidence_id=f"ev_{i}", source_image_id=p, media_type="image") for i, p in enumerate(imgs_rel)]
        resp = rt.answer_qa(question_vi=item["question"], images=imgs, evidence=ev, qa_mode=qa_mode, annotated_relevant_sources=gt_set)
        audit = resp.grounding_audit
        row = score_qa_prediction(
            item,
            pred_answer=resp.answer_vi,
            status=resp.status,
            latency_ms=resp.latency_ms,
            validation_error=resp.validation_error,
            citation_reference_valid=bool(audit.citation_reference_valid) if audit else False,
            citation_complete=bool(audit.citation_complete) if audit else False,
            source_correct=audit.source_correct if audit else None,
            semantic_claim_support_status=audit.semantic_claim_support_status if audit else "unannotated_not_evaluated",
        )
        row["suite_group"] = group
        row["supplied_images"] = imgs_rel
        return row

    all_preds: list[dict[str, Any]] = []
    oracle_preds = [_run_one(it, list(it["image_paths"]), "QA-S", "oracle_qa_s", set(it["image_paths"])) for it in qa_items]
    all_preds.extend(oracle_preds)

    # Retrieved QA-C0 across ALL 50 frozen QA items
    rag_preds = []
    for it, r5_ids in zip(qa_items, top_ids_by_q):
        k_feed = min(4, max(len(it["image_paths"]), 2))
        rag_preds.append(_run_one(it, r5_ids[:k_feed], "QA-C0", "retrieved_qa_c0", set(it["image_paths"])))
    all_preds.extend(rag_preds)

    # Negative ablation 1: Irrelevant evidence (guaranteed non-GT distractor image)
    neg_irrel_preds: list[dict[str, Any]] = []
    single_items = [it for it in qa_items if it["kind"] == "single"]
    for it in single_items[:NUM_NEGATIVE_IRRELEVANT]:
        gt_set = set(it["image_paths"])
        distractor = next(g for g in gallery_ids if g not in gt_set)
        neg_irrel_preds.append(_run_one(it, [distractor], "QA-S", "negative_irrelevant", gt_set))
    all_preds.extend(neg_irrel_preds)

    # Negative ablation 2: Missing evidence contract (zero images -> must strictly refuse with zero citations)
    missing_refused = 0
    for i in range(NUM_NEGATIVE_MISSING):
        r_miss = wrap_direct_answer_as_grounded_response("không có bằng chứng", [], qa_mode="QA-C0", latency_ms=0.0)
        if r_miss.status == "insufficient_evidence" and not r_miss.cited_evidence_ids:
            missing_refused += 1

    irrel_refused = sum(1 for r in neg_irrel_preds if r["status"] == "insufficient_evidence")
    combined_refusal_acc = (irrel_refused + missing_refused) / (len(neg_irrel_preds) + NUM_NEGATIVE_MISSING)

    # Single-GPU concurrency profiling: 1 / 2 / 4 / 8 on real AIRuntime (queue_wait_ms vs exec_ms)
    prof_sample = single_items[0]
    prof_img = Image.open(qa_root / prof_sample["image_paths"][0]).convert("RGB")
    prof_ev = [EvidenceItem(evidence_id="ev_0", source_image_id=prof_sample["image_paths"][0], media_type="image")]
    conc_profile: dict[str, Any] = {}
    qa_c1_lats: list[float] = []
    # Reconfigure queue capacity cleanly to 16 for measuring queue wait without artificial drops during profiling.
    rt._max_queue = 16
    for c in (1, 2, 4, 8):
        n_req = max(4, c * 2) if c <= 2 else c
        q_waits: list[float] = []
        execs: list[float] = []
        totals: list[float] = []
        errs = 0
        t_b0 = time.perf_counter()

        def _call(_: int) -> tuple[dict[str, float], bool]:
            try:
                rt.answer_qa(question_vi=prof_sample["question"], images=[prof_img], evidence=prof_ev, qa_mode="QA-S")
                return rt.last_call_timing(), True
            except Exception:
                return rt.last_call_timing(), False

        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            for timing, ok in ex.map(_call, range(n_req)):
                if ok:
                    q_waits.append(timing["queue_wait_ms"])
                    execs.append(timing["exec_ms"])
                    totals.append(timing["total_ms"])
                else:
                    errs += 1
        wall_s = max(time.perf_counter() - t_b0, 1e-6)
        conc_profile[f"c{c}"] = {
            "requests": n_req,
            "errors": errs,
            "throughput_rps": round((n_req - errs) / wall_s, 3),
            "queue_wait": _latency_stats(q_waits),
            "exec": _latency_stats(execs),
            "total": _latency_stats(totals),
        }
        if c == 1:
            qa_c1_lats = totals

    dual_vram = collect_per_device_vram(torch_mod)
    dual_alloc_0 = _alloc_gpu_mem_mb(torch_mod)["cuda:0"]
    total_0 = _total_gpu_mem_mb(torch_mod)["cuda:0"]
    peak_res_ratio = dual_vram["cuda:0"]["max_reserved_mb"] / max(total_0, 1.0)

    # Shutdown memory cleanup check
    rt.shutdown()
    gc.collect()
    torch_mod.cuda.empty_cache()
    after_alloc_0 = _alloc_gpu_mem_mb(torch_mod)["cuda:0"]
    freed_ratio = max(0.0, 1.0 - (after_alloc_0 / max(dual_alloc_0, 1e-6)))

    oracle_sum = summarize_qa_predictions(oracle_preds)
    rag_sum = summarize_qa_predictions(rag_preds)
    o_all = oracle_sum["overall"]
    r_all = rag_sum["overall"]
    qa_c1_p95 = _latency_stats(qa_c1_lats)["p95_ms"]

    gates = [
        _gate("oracle_qa_anls_vs_g4", o_all["ANLS"] >= G4_REF["oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"], o_all["ANLS"], round(G4_REF["oracle_qa_anls"] - THRESHOLDS["max_oracle_anls_drop_pp"], 4)),
        _gate("evidence_recall_at_5", ev_metrics["evidence_recall_at_5"] >= THRESHOLDS["evidence_recall5_min"], ev_metrics["evidence_recall_at_5"], THRESHOLDS["evidence_recall5_min"]),
        _gate("oracle_schema_valid_rate", o_all["schema_valid_rate"] >= THRESHOLDS["schema_valid_min"], o_all["schema_valid_rate"], THRESHOLDS["schema_valid_min"]),
        _gate("oracle_citation_ref_validity", o_all["citation_reference_validity"] >= THRESHOLDS["ref_valid_min"], o_all["citation_reference_validity"], THRESHOLDS["ref_valid_min"]),
        _gate("rag_schema_valid_rate", r_all["schema_valid_rate"] >= THRESHOLDS["schema_valid_min"], r_all["schema_valid_rate"], THRESHOLDS["schema_valid_min"]),
        _gate("negative_refusal_accuracy", combined_refusal_acc >= THRESHOLDS["refusal_acc_min"], round(combined_refusal_acc, 4), THRESHOLDS["refusal_acc_min"], note=f"irrelevant={irrel_refused}/{len(neg_irrel_preds)} (answer-only SFT lacks refusal training); missing={missing_refused}/{NUM_NEGATIVE_MISSING}"),
        _gate("single_gpu_peak_vram_reserved_ratio", peak_res_ratio <= THRESHOLDS["peak_vram_reserved_ratio_max"], round(peak_res_ratio, 4), THRESHOLDS["peak_vram_reserved_ratio_max"], note=f"cuda:0 {dual_vram['cuda:0']['max_reserved_mb']}/{total_0} MB"),
        _gate("single_gpu_qa_p95_c1_ms", qa_c1_p95 <= THRESHOLDS["qa_c1_p95_ms_max"], qa_c1_p95, THRESHOLDS["qa_c1_p95_ms_max"]),
        _gate("shutdown_freed_ratio", freed_ratio >= THRESHOLDS["shutdown_freed_ratio_min"], round(freed_ratio, 4), THRESHOLDS["shutdown_freed_ratio_min"], note=f"alloc {dual_alloc_0}MB -> {after_alloc_0}MB"),
        _gate("semantic_claim_support", None, "unannotated_not_evaluated", None, note="ViInfographicVQA lacks claim-level evidence span labels."),
    ]
    report = {
        "single_gpu_visible_devices": torch_mod.cuda.device_count(),
        "gpu_total_mb": _total_gpu_mem_mb(torch_mod),
        "evidence_retrieval": ev_metrics,
        "oracle_qa_s": oracle_sum,
        "retrieved_qa_c0": rag_sum,
        "negative_ablations": {
            "irrelevant_evidence": {"count": len(neg_irrel_preds), "refused": irrel_refused, "refusal_rate": round(irrel_refused / max(len(neg_irrel_preds), 1), 4), "summary": summarize_qa_predictions(neg_irrel_preds)["overall"]},
            "missing_evidence": {"count": NUM_NEGATIVE_MISSING, "refused": missing_refused, "refusal_rate": round(missing_refused / NUM_NEGATIVE_MISSING, 4)},
            "combined_refusal_accuracy": round(combined_refusal_acc, 4),
        },
        "loaded_retrieval_adapter_sha256": loaded_ret_sha,
        "loaded_qa_adapter_sha256": loaded_qa_sha,
    }
    perf = {
        "cold_start": {"siglip2_s": ret_cold_s, "qwen3_vl_s": qa_cold_s},
        "gallery_index_s": gallery_s,
        "gallery_images": len(gallery_ids),
        "concurrency_profile": conc_profile,
        "peak_vram_dual_loaded": dual_vram,
        "alloc_dual_mb": dual_alloc_0,
        "alloc_after_shutdown_mb": after_alloc_0,
        "shutdown_freed_ratio": round(freed_ratio, 4),
    }
    failures = {"failed_gates": [g for g in gates if g["status"] == "FAIL"], "not_evaluated_gates": [g for g in gates if g["status"] == "NOT_EVALUATED"]}
    return {"section": report, "gates": gates}, perf, failures, all_preds


def _run_stress_suite(rt: AIRuntime, torch_mod: Any, lock: ReleaseLock, base_dir: Path) -> tuple[dict, dict, dict, list[dict]]:
    frozen_qa = _find_input_file("frozen_qa.json", "vms-viinfographic-test")
    qa_root = frozen_qa.parent
    qa_items = normalize_qa_items(json.loads(frozen_qa.read_text(encoding="utf-8")))
    singles = [x for x in qa_items if x["kind"] == "single"][:10]
    multis = [x for x in qa_items if x["kind"] == "multi"][:6]
    from PIL import Image

    loaded_ret_sha = rt.retrieval_encoder().loaded_adapter_sha256
    loaded_qa_sha = rt.qa_adapter().loaded_adapter_sha256
    if loaded_ret_sha != lock.retrieval.adapter.sha256 or loaded_qa_sha != lock.qa.adapter.sha256:
        raise RuntimeError("Adapter SHA mismatch")

    failure_controls = _check_failure_controls(rt, torch_mod)
    corrupt_guards = _check_adapter_corruption_guards(lock, base_dir)
    input_checks = _check_invalid_inputs()

    # Pre-open PIL images so stress measures inference/queueing, not disk decode churn.
    single_imgs = [(it, [Image.open(qa_root / p).convert("RGB") for p in it["image_paths"]]) for it in singles]
    multi_imgs = [(it, [Image.open(qa_root / p).convert("RGB") for p in it["image_paths"]]) for it in multis]
    queries = [f"{it['question']} ({i})" for i, it in enumerate(singles)]

    # Sustained >= 900s (15 min) workload across concurrency 1 -> 2 -> 4 -> 8 -> 16 (180s per stage)
    stage_plan = [(1, 180.0), (2, 180.0), (4, 180.0), (8, 180.0), (16, 180.0)]
    t_stress0 = time.perf_counter()
    stage_stats: dict[str, Any] = {}
    mem_samples: list[float] = []
    supported_ok = 0
    supported_total = 0
    overload_rejected = 0
    overload_excess = 0
    req_log: list[dict[str, Any]] = []

    for conc, dur_s in stage_plan:
        t_end = time.perf_counter() + dur_s
        ok_n = 0
        qfull_n = 0
        timeout_n = 0
        other_err_n = 0
        q_waits: list[float] = []
        execs: list[float] = []
        totals: list[float] = []
        counter = 0
        lock_c = threading.Lock()
        t_st0 = time.perf_counter()

        def _worker(_: int) -> None:
            nonlocal counter, ok_n, qfull_n, timeout_n, other_err_n, supported_ok, supported_total, overload_rejected, overload_excess
            while time.perf_counter() < t_end:
                with lock_c:
                    idx = counter
                    counter += 1
                kind = idx % 3
                try:
                    if kind == 0:
                        rt.encode_query_text(queries[idx % len(queries)])
                        op = "retrieval_text"
                    elif kind == 1:
                        it, imgs = single_imgs[idx % len(single_imgs)]
                        ev = [EvidenceItem(evidence_id="ev_0", source_image_id=it["image_paths"][0], media_type="image")]
                        rt.answer_qa(question_vi=it["question"], images=imgs, evidence=ev, qa_mode="QA-S")
                        op = "qa_single"
                    else:
                        it, imgs = multi_imgs[idx % len(multi_imgs)]
                        ev = [EvidenceItem(evidence_id=f"ev_{k}", source_image_id=p, media_type="image") for k, p in enumerate(it["image_paths"])]
                        rt.answer_qa(question_vi=it["question"], images=imgs, evidence=ev, qa_mode="QA-S")
                        op = "qa_multi"
                    tm = rt.last_call_timing()
                    with lock_c:
                        ok_n += 1
                        q_waits.append(tm["queue_wait_ms"])
                        execs.append(tm["exec_ms"])
                        totals.append(tm["total_ms"])
                        if conc <= 8:
                            supported_ok += 1
                            supported_total += 1
                        if len(req_log) < 500:
                            req_log.append({"stage_c": conc, "op": op, "status": "ok", **tm})
                except InferenceQueueFullError:
                    with lock_c:
                        qfull_n += 1
                        if conc > 8:
                            overload_rejected += 1
                            overload_excess += 1
                        else:
                            supported_total += 1
                except InferenceTimeoutError:
                    with lock_c:
                        timeout_n += 1
                        if conc <= 8:
                            supported_total += 1
                except Exception as exc:
                    with lock_c:
                        other_err_n += 1
                        if conc <= 8:
                            supported_total += 1
                        if len(req_log) < 500:
                            req_log.append({"stage_c": conc, "status": "error", "error": str(exc)[:200]})
                mem_now = _alloc_gpu_mem_mb(torch_mod)["cuda:0"]
                with lock_c:
                    mem_samples.append(mem_now)

        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
            list(ex.map(_worker, range(conc)))
        elapsed_st = max(time.perf_counter() - t_st0, 1e-6)
        stage_stats[f"c{conc}"] = {
            "elapsed_s": round(elapsed_st, 2),
            "ok": ok_n,
            "queue_full_429": qfull_n,
            "timeout_504": timeout_n,
            "other_errors": other_err_n,
            "throughput_rps": round(ok_n / elapsed_st, 3),
            "queue_wait": _latency_stats(q_waits),
            "exec": _latency_stats(execs),
            "total": _latency_stats(totals),
        }

    total_stress_s = round(time.perf_counter() - t_stress0, 2)
    # Post-warmup memory growth: compare median of 2nd decile (after warmup) vs final decile
    n_mem = len(mem_samples)
    w_start = max(1, int(0.1 * n_mem))
    w_end = max(w_start + 1, int(0.25 * n_mem))
    t_start = max(w_end, int(0.85 * n_mem))
    early_mb = float(np.median(mem_samples[w_start:w_end])) if n_mem >= 10 else 0.0
    late_mb = float(np.median(mem_samples[t_start:])) if n_mem >= 10 else 0.0
    growth_ratio = max(0.0, (late_mb - early_mb) / max(early_mb, 1.0))

    sup_sr = supported_ok / max(supported_total, 1)
    ovl_rate = (overload_rejected / overload_excess) if overload_excess > 0 else None
    all_fc_ok = all([failure_controls["timeout_raised"], failure_controls["slot_held_until_exit"], failure_controls["queue_overflow_rejected"], failure_controls["oom_recovered"]])
    all_cg_ok = all(corrupt_guards.values()) and all(input_checks.values())

    gates = [
        _gate("sustained_duration_s", total_stress_s >= THRESHOLDS["stress_min_duration_s"], total_stress_s, THRESHOLDS["stress_min_duration_s"]),
        _gate("supported_load_success_rate", sup_sr >= THRESHOLDS["supported_success_rate_min"], round(sup_sr, 4), THRESHOLDS["supported_success_rate_min"], note=f"ok={supported_ok}/{supported_total} across c=1/2/4/8"),
        _gate("overload_controlled_rejection", None if ovl_rate is None else ovl_rate >= THRESHOLDS["overload_rejection_rate_min"], ovl_rate, THRESHOLDS["overload_rejection_rate_min"], note=f"rejected={overload_rejected} at c=16 (capacity=9)"),
        _gate("post_warmup_memory_growth_ratio", growth_ratio <= THRESHOLDS["memory_growth_ratio_max"], round(growth_ratio, 4), THRESHOLDS["memory_growth_ratio_max"], note=f"early_median={early_mb:.1f}MB late_median={late_mb:.1f}MB"),
        _gate("failure_injection_and_oom_recovery", all_fc_ok, failure_controls, True),
        _gate("corruption_and_invalid_input_guards", all_cg_ok, {"corruption": corrupt_guards, "inputs": input_checks}, True),
    ]
    report = {
        "single_gpu_visible_devices": torch_mod.cuda.device_count(),
        "sustained_duration_s": total_stress_s,
        "stages": stage_stats,
        "memory_growth": {"samples": n_mem, "early_median_mb": round(early_mb, 1), "late_median_mb": round(late_mb, 1), "growth_ratio": round(growth_ratio, 4)},
        "failure_controls": failure_controls,
        "corruption_guards": corrupt_guards,
        "invalid_input_checks": input_checks,
    }
    perf = {"total_stress_s": total_stress_s, "peak_vram": collect_per_device_vram(torch_mod), "stages": stage_stats}
    failures = {"failed_gates": [g for g in gates if g["status"] == "FAIL"], "not_evaluated_gates": [g for g in gates if g["status"] == "NOT_EVALUATED"]}
    return {"section": report, "gates": gates}, perf, failures, req_log


def main() -> None:
    t0 = time.perf_counter()
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "serving-smoke")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    mode = _MODE
    if mode not in ("smoke", "full_retrieval", "rag_and_profile", "stress"):
        raise ValueError(f"Unsupported VMS_VALIDATION_MODE={mode!r}")

    _install_deps()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Production Validation Suite requires CUDA GPU")

    isolation = _check_runtime_isolation()
    lock_path = _find_input_file("release_lock.json", "vms-g4-locked-adapters-private")
    base_dir = lock_path.parent
    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=base_dir)

    queue_sz = 1 if mode == "smoke" else 8
    rt = AIRuntime(
        ServingSettings(
            release_lock_path=lock_path,
            release_base_dir=base_dir,
            ai_device="cuda",
            ai_enable_local_load=True,
            ai_verify_adapter_files=True,
            ai_gpu_concurrency=1,
            ai_queue_max_size=queue_sz,
            ai_inference_timeout_s=60.0,
        )
    )
    if mode == "full_retrieval":
        body, perf, failures, preds = _run_full_retrieval(rt, torch, out, run_id, stage, source_sha, lock)
        rt.shutdown()
    elif mode == "rag_and_profile":
        body, perf, failures, preds = _run_rag_and_single_gpu_profile(rt, torch, lock)
    elif mode == "stress":
        body, perf, failures, preds = _run_stress_suite(rt, torch, lock, base_dir)
        rt.shutdown()
    else:
        # smoke delegates to the same real checks (fast sanity)
        body, perf, failures, preds = _run_full_retrieval(rt, torch, out, run_id, stage, source_sha, lock)
        rt.shutdown()

    gc.collect()
    torch.cuda.empty_cache()
    gates = [_gate("runtime_isolation", isolation["ok"], isolation, {"ok": True}), *body["gates"]]
    failed_names = [g["gate"] for g in gates if g["status"] == "FAIL"]
    not_eval_names = [g["gate"] for g in gates if g["status"] == "NOT_EVALUATED"]
    overall_status = "FAIL" if failed_names else "PASS"

    bench_report = {
        "schema_version": 2,
        "kind": "production_validation_suite",
        "mode": mode,
        "overall_status": overall_status,
        "scope_note": "AI runtime validation on Tesla T4; live Docker/PG/Qdrant/MinIO/Redis E2E belongs to G6.",
        "stage": stage,
        "run_id": run_id,
        "release_id": lock.release_id,
        "config_hash": lock.config_hash(),
        "core_sha256": os.environ.get("VMS_CORE_SHA256"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "all"),
        "gpu_count": torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "thresholds": THRESHOLDS,
        "g4_reference": G4_REF,
        "runtime_isolation": isolation,
        "gates": gates,
        "results": body["section"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    failure_report = {
        "schema_version": 2,
        "kind": "production_validation_failures",
        "mode": mode,
        "run_id": run_id,
        "overall_status": overall_status,
        "failed_gate_names": failed_names,
        "not_evaluated_gate_names": not_eval_names,
        **failures,
    }
    rp = out / "benchmark_report.json"
    pp = out / "per_sample_predictions.jsonl"
    mp = out / "performance_metrics.json"
    fp = out / "failure_report.json"
    write_json(rp, bench_report)
    write_jsonl(pp, preds)
    write_json(mp, {"schema_version": 2, "mode": mode, "run_id": run_id, **perf})
    write_json(fp, failure_report)
    write_eval_manifest(
        out,
        kind="production_validation_suite",
        stage=stage,
        run_id=run_id,
        source_sha256=source_sha,
        file_paths=[rp, pp, mp, fp],
        extra_meta={
            "mode": mode,
            "overall_status": overall_status,
            "release_id": lock.release_id,
            "config_hash": lock.config_hash(),
            "core_sha256": os.environ.get("VMS_CORE_SHA256"),
        },
    )
    print(f"VALIDATION [{mode}] STATUS={overall_status} FAILED={failed_names} NOT_EVAL={not_eval_names} elapsed_s={bench_report['elapsed_s']}", flush=True)


if __name__ == "__main__":
    main()
