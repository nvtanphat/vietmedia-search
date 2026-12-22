"""Unified Production AI Regression Suite on real Tesla T4 hardware.

Reuses production runtime directly (`src.vietmedia.serving.runtime.AIRuntime`,
`src.vietmedia.retrieval`, `src.vietmedia.qa`) with real locked models, real adapters
loaded strictly via `release_lock.json`, and fixed real dataset subsets (zero mocks,
zero hardcoded answers, zero frozen-test tuning).

Outputs:
  - regression_report.json
  - regression_predictions.jsonl
  - performance_metrics.json
  - manifest.json (schema v2 with SHA-256 checksums) + SUCCESS marker

Scope note: Validates AI runtime regression on T4 only; does NOT replace live
Docker/PostgreSQL/Qdrant/MinIO/Redis E2E validation (G6).
"""
from __future__ import annotations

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

import numpy as np

from offline.evaluation import (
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
from offline.training import collect_per_device_vram
from src.vietmedia.config import LoRAAdapterSpec, QAConfig, ReleaseLock, RetrievalConfig
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.qa import AdapterVerificationError, Qwen3VLAdapter
from src.vietmedia.retrieval import (
    RetrievalAdapterError,
    SiglipRetrievalEncoder,
    aggregate_frame_embeddings,
    chunked_exact_topk,
    normalize_query_vi,
    sample_uniform_frames_with_timestamps,
    validate_and_normalize_embeddings,
)
from src.vietmedia.serving.runtime import (
    AIRuntime,
    InferenceQueueFullError,
    InferenceTimeoutError,
    ServingSettings,
)

NUM_OPENVIIC_IMAGES = 20
NUM_MSVD_CLIPS = 12
NUM_QA_SINGLE = 5
NUM_QA_MULTI = 5
NUM_QA_RAG_CORPUS = 10
NUM_QA_RAG_QUERIES = 5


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
        return {"count": 0, "avg_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    s = sorted(float(v) for v in values_ms)
    return {
        "count": len(s),
        "avg_ms": round(sum(s) / len(s), 2),
        "p50_ms": round(s[len(s) // 2], 2),
        "p95_ms": round(s[min(len(s) - 1, int(0.95 * len(s)))], 2),
    }


def _check_runtime_isolation() -> dict[str, Any]:
    """Run a clean subprocess whose PYTHONPATH exposes ONLY src/vietmedia (zero offline/, zero apps/)."""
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
        env_clean = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env_clean["PYTHONPATH"] = str(iso_root)
        proc = subprocess.run([sys.executable, "-c", probe], cwd=str(iso_root), env=env_clean, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Runtime isolation subprocess failed: {proc.stderr or proc.stdout}")
        # Parse last JSON line cleanly in case site hooks printed anything.
        last_line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
        return json.loads(last_line)


def _check_adapter_corruption_guards(lock: ReleaseLock, base_dir: Path) -> dict[str, bool]:
    """Verify both loaders and AIRuntime fail closed on corrupted weights or missing adapter_config.json."""
    results: dict[str, bool] = {}
    with tempfile.TemporaryDirectory(prefix="vms_corrupt_") as td:
        tmp = Path(td)
        # 1. Corrupt retrieval adapter bytes
        ret_src = (base_dir / lock.retrieval.adapter.path).resolve()
        bad_ret_dir = tmp / "bad_ret"
        bad_ret_dir.mkdir()
        shutil.copy2(ret_src.parent / "adapter_config.json", bad_ret_dir / "adapter_config.json")
        raw = bytearray(ret_src.read_bytes())
        raw[0] ^= 0xFF
        (bad_ret_dir / "adapter_model.safetensors").write_bytes(bytes(raw))
        bad_ret_cfg = RetrievalConfig(
            model_id=lock.retrieval.model_id,
            model_revision=lock.retrieval.model_revision,
            processor_revision=lock.retrieval.processor_revision,
            adapter=LoRAAdapterSpec(
                path=str(bad_ret_dir / "adapter_model.safetensors"),
                sha256=lock.retrieval.adapter.sha256,
                base_model_id=lock.retrieval.model_id,
            ),
        )
        try:
            SiglipRetrievalEncoder(bad_ret_cfg, device="cpu").load()
            results["retrieval_corrupt_weights_rejected"] = False
        except RetrievalAdapterError:
            results["retrieval_corrupt_weights_rejected"] = True

        # 2. Missing retrieval adapter_config.json
        no_cfg_ret = tmp / "no_cfg_ret"
        no_cfg_ret.mkdir()
        shutil.copy2(ret_src, no_cfg_ret / "adapter_model.safetensors")
        no_cfg_ret_spec = RetrievalConfig(
            model_id=lock.retrieval.model_id,
            model_revision=lock.retrieval.model_revision,
            processor_revision=lock.retrieval.processor_revision,
            adapter=LoRAAdapterSpec(
                path=str(no_cfg_ret / "adapter_model.safetensors"),
                sha256=lock.retrieval.adapter.sha256,
                base_model_id=lock.retrieval.model_id,
            ),
        )
        try:
            SiglipRetrievalEncoder(no_cfg_ret_spec, device="cpu").load()
            results["retrieval_missing_config_rejected"] = False
        except RetrievalAdapterError:
            results["retrieval_missing_config_rejected"] = True

        # 3. Corrupt QA adapter bytes
        qa_src = (base_dir / lock.qa.adapter.path).resolve()
        bad_qa_dir = tmp / "bad_qa"
        bad_qa_dir.mkdir()
        shutil.copy2(qa_src.parent / "adapter_config.json", bad_qa_dir / "adapter_config.json")
        raw_q = bytearray(qa_src.read_bytes())
        raw_q[0] ^= 0xFF
        (bad_qa_dir / "adapter_model.safetensors").write_bytes(bytes(raw_q))
        bad_qa_cfg = QAConfig(
            model_id=lock.qa.model_id,
            model_revision=lock.qa.model_revision,
            processor_revision=lock.qa.processor_revision,
            mode="qlora",
            adapter=LoRAAdapterSpec(
                path=str(bad_qa_dir / "adapter_model.safetensors"),
                sha256=lock.qa.adapter.sha256,
                base_model_id=lock.qa.model_id,
            ),
        )
        try:
            Qwen3VLAdapter(bad_qa_cfg).load()
            results["qa_corrupt_weights_rejected"] = False
        except AdapterVerificationError:
            results["qa_corrupt_weights_rejected"] = True

        # 4. Missing QA adapter_config.json
        no_cfg_qa = tmp / "no_cfg_qa"
        no_cfg_qa.mkdir()
        shutil.copy2(qa_src, no_cfg_qa / "adapter_model.safetensors")
        no_cfg_qa_spec = QAConfig(
            model_id=lock.qa.model_id,
            model_revision=lock.qa.model_revision,
            processor_revision=lock.qa.processor_revision,
            mode="qlora",
            adapter=LoRAAdapterSpec(
                path=str(no_cfg_qa / "adapter_model.safetensors"),
                sha256=lock.qa.adapter.sha256,
                base_model_id=lock.qa.model_id,
            ),
        )
        try:
            Qwen3VLAdapter(no_cfg_qa_spec).load()
            results["qa_missing_config_rejected"] = False
        except AdapterVerificationError:
            results["qa_missing_config_rejected"] = True

        # 5. AIRuntime refuses tampered release_lock.json
        tampered_lock = json.loads((base_dir / "release_lock.json").read_text(encoding="utf-8"))
        tampered_lock["retrieval"]["adapter"]["sha256"] = "0" * 64
        bad_lock_path = tmp / "bad_release_lock.json"
        bad_lock_path.write_text(json.dumps(tampered_lock), encoding="utf-8")
        try:
            AIRuntime(
                ServingSettings(
                    release_lock_path=bad_lock_path,
                    release_base_dir=base_dir,
                    ai_verify_adapter_files=True,
                )
            )
            results["airuntime_tampered_lock_rejected"] = False
        except ValueError:
            results["airuntime_tampered_lock_rejected"] = True

    if not all(results.values()):
        raise RuntimeError(f"Adapter corruption guard failed: {results}")
    return results


def _check_invalid_input_contracts() -> dict[str, bool]:
    checks: dict[str, bool] = {}
    checks["nfc_lowercase_norm"] = normalize_query_vi("  Người   Đang Đi  ") == "người đang đi"
    for name, arr in (
        ("zero_norm_rejected", np.array([[0.0, 0.0]], dtype=np.float32)),
        ("nan_rejected", np.array([[1.0, float("nan")]], dtype=np.float32)),
        ("wrong_dim_rejected", np.array([[1.0, 0.0]], dtype=np.float32)),
    ):
        try:
            validate_and_normalize_embeddings(arr, expected_dim=1152 if name == "wrong_dim_rejected" else None)
            checks[name] = False
        except ValueError:
            checks[name] = True
    if not all(checks.values()):
        raise RuntimeError(f"Invalid input contract failed: {checks}")
    return checks


def _check_backpressure_and_timeout(rt: AIRuntime) -> dict[str, Any]:
    """Verify real bounded queue (429-class) + deadline timeout (504-class) + slot retention on AIRuntime."""
    started = threading.Event()
    release = threading.Event()
    timed_out = False
    overflow_rejected = False
    waiter_entered = threading.Event()

    def _slow() -> str:
        started.set()
        release.wait(timeout=3.0)
        return "done"

    def _caller_timeout() -> None:
        nonlocal timed_out
        try:
            rt._run_bounded(_slow, timeout_s=0.1)
        except InferenceTimeoutError:
            timed_out = True

    t1 = threading.Thread(target=_caller_timeout)
    t1.start()
    started.wait(timeout=2.0)
    t1.join(timeout=2.0)
    stats_during = rt.queue_stats()
    slot_held = stats_during["inflight"] == 1

    def _waiter() -> None:
        try:
            waiter_entered.set()
            rt._run_bounded(lambda: "waiter", timeout_s=3.0)
        except Exception:
            pass

    tw = threading.Thread(target=_waiter)
    tw.start()
    waiter_entered.wait(timeout=1.0)
    deadline = time.monotonic() + 1.0
    while rt.queue_stats()["queued"] < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    try:
        rt._run_bounded(lambda: "overflow", timeout_s=1.0)
    except InferenceQueueFullError:
        overflow_rejected = True

    release.set()
    tw.join(timeout=3.0)
    stats_after = rt.queue_stats()
    ok = timed_out and slot_held and overflow_rejected and stats_after["inflight"] == 0 and stats_after["queued"] == 0
    if not ok:
        raise RuntimeError(
            f"Backpressure check failed: timed_out={timed_out} slot_held={slot_held} "
            f"overflow={overflow_rejected} stats_after={stats_after}"
        )
    return {
        "timeout_raised": timed_out,
        "slot_held_until_exit": slot_held,
        "queue_overflow_rejected": overflow_rejected,
        "stats_after": stats_after,
    }


def _run_image_retrieval_regression(
    rt: AIRuntime,
    ov_test_json: Path,
    ov_img_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    ids, paths, qids, qtexts, t2i_q, _ = load_openviic_split(ov_test_json, ov_img_root, require_existing_images=True)
    sub_ids = ids[:NUM_OPENVIIC_IMAGES]
    sub_paths = paths[:NUM_OPENVIIC_IMAGES]
    sub_id_set = set(sub_ids)
    sub_q = [(qid, txt, t2i_q[qid]) for qid, txt in zip(qids, qtexts) if t2i_q[qid] & sub_id_set]
    sub_qids = [x[0] for x in sub_q]
    sub_qtexts = [x[1] for x in sub_q]
    sub_qrels = {x[0]: x[2] for x in sub_q}

    t_img0 = time.perf_counter()
    img_embs = validate_and_normalize_embeddings(rt.encode_images(sub_paths), expected_dim=rt.embedding_dim)
    img_ms = (time.perf_counter() - t_img0) * 1000.0

    # Measure per-query latency & LRU cache hit contract
    q_lat_ms: list[float] = []
    q_vecs = []
    cache_hits = 0
    for txt in sub_qtexts[:20]:
        tq0 = time.perf_counter()
        vec, hit = rt.encode_query_text(txt)
        q_lat_ms.append((time.perf_counter() - tq0) * 1000.0)
        if hit:
            cache_hits += 1
        q_vecs.append(vec)
    # Second identical call MUST hit cache
    _, second_hit = rt.encode_query_text(sub_qtexts[0])
    if not second_hit:
        raise RuntimeError("Expected LRU query cache hit on repeated identical query")

    t_txt0 = time.perf_counter()
    all_q_embs = validate_and_normalize_embeddings(rt.retrieval_encoder().encode_texts(sub_qtexts), expected_dim=rt.embedding_dim)
    txt_ms = (time.perf_counter() - t_txt0) * 1000.0

    sim = compute_similarity_matrix(all_q_embs, img_embs)
    metrics, _ = evaluate_rankings(sim, sub_qids, sub_ids, sub_qrels)
    topk_ids, _ = chunked_exact_topk(all_q_embs[:5], img_embs, sub_ids, top_k=5)
    perf = {
        "docs": len(sub_ids),
        "queries": len(sub_qids),
        "image_encode_ms": round(img_ms, 2),
        "image_throughput_ips": round(len(sub_ids) / max(img_ms / 1000.0, 1e-6), 2),
        "text_encode_ms": round(txt_ms, 2),
        "text_throughput_qps": round(len(sub_qids) / max(txt_ms / 1000.0, 1e-6), 2),
        "single_query_latency": _latency_stats(q_lat_ms),
        "cache_hit_on_repeat": second_hit,
        "initial_cache_hits": cache_hits,
    }
    return {"metrics": metrics, "sample_topk_len": len(topk_ids[0]) if topk_ids else 0}, perf


def _run_video_retrieval_regression(
    rt: AIRuntime,
    ms_rows_json: Path,
    ms_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rows = json.loads(ms_rows_json.read_text(encoding="utf-8"))[:NUM_MSVD_CLIPS]
    doc_ids, qids, qtexts, qrels = load_msvd_queries(rows, max_captions_per_clip=5)
    video_paths = [ms_root / cid if (ms_root / cid).is_file() else ms_root / "videos" / cid for cid in doc_ids]

    clip_vecs = []
    decode_ms: list[float] = []
    encode_ms: list[float] = []
    pts_monotonic_all = True
    for vp in video_paths:
        td0 = time.perf_counter()
        frames, pts_ms = sample_uniform_frames_with_timestamps(vp, num_frames=rt.lock_spec.retrieval.num_video_frames)
        decode_ms.append((time.perf_counter() - td0) * 1000.0)
        if len(pts_ms) != rt.lock_spec.retrieval.num_video_frames or any(pts_ms[i] > pts_ms[i + 1] for i in range(len(pts_ms) - 1)):
            pts_monotonic_all = False
        te0 = time.perf_counter()
        f_embs = rt.encode_pil_images(frames)
        pooled = aggregate_frame_embeddings(f_embs, method=rt.lock_spec.retrieval.video_pooling)
        encode_ms.append((time.perf_counter() - te0) * 1000.0)
        clip_vecs.append(pooled)

    clip_mat = validate_and_normalize_embeddings(np.stack(clip_vecs, axis=0), expected_dim=rt.embedding_dim)
    t_txt0 = time.perf_counter()
    txt_mat = validate_and_normalize_embeddings(rt.retrieval_encoder().encode_texts(qtexts), expected_dim=rt.embedding_dim)
    txt_ms = (time.perf_counter() - t_txt0) * 1000.0
    sim = compute_similarity_matrix(txt_mat, clip_mat)
    metrics, _ = evaluate_rankings(sim, qids, doc_ids, qrels)
    total_vid_s = max((sum(decode_ms) + sum(encode_ms)) / 1000.0, 1e-6)
    perf = {
        "clips": len(doc_ids),
        "queries": len(qids),
        "num_frames": rt.lock_spec.retrieval.num_video_frames,
        "pooling": rt.lock_spec.retrieval.video_pooling,
        "decode_latency": _latency_stats(decode_ms),
        "encode_latency": _latency_stats(encode_ms),
        "clip_throughput_cps": round(len(doc_ids) / total_vid_s, 2),
        "frame_throughput_fps": round(len(doc_ids) * rt.lock_spec.retrieval.num_video_frames / total_vid_s, 2),
        "text_encode_ms": round(txt_ms, 2),
    }
    if not pts_monotonic_all:
        raise RuntimeError("Decoded video PTS timestamps were not monotonic or wrong frame count")
    return {"metrics": metrics, "pts_monotonic_all": pts_monotonic_all}, perf


def _check_fp16_vs_fp32_parity(lock: ReleaseLock, base_dir: Path, sample_img: Path, sample_texts: list[str]) -> dict[str, float]:
    import torch

    enc16 = SiglipRetrievalEncoder(lock.retrieval, device="cuda")
    enc16.load(base_dir=base_dir)
    t16 = enc16.encode_texts(sample_texts)
    i16 = enc16.encode_images([sample_img])
    enc16.unload()

    cfg32 = RetrievalConfig(
        model_id=lock.retrieval.model_id,
        model_revision=lock.retrieval.model_revision,
        processor_revision=lock.retrieval.processor_revision,
        padding=lock.retrieval.padding,
        max_length=lock.retrieval.max_length,
        lowercase=lock.retrieval.lowercase,
        precision="float32",
        batch_size=lock.retrieval.batch_size,
        embedding_dim=lock.retrieval.embedding_dim,
        num_video_frames=lock.retrieval.num_video_frames,
        video_pooling=lock.retrieval.video_pooling,
        adapter=lock.retrieval.adapter,
    )
    enc32 = SiglipRetrievalEncoder(cfg32, device="cuda")
    enc32.load(base_dir=base_dir)
    t32 = enc32.encode_texts(sample_texts)
    i32 = enc32.encode_images([sample_img])
    enc32.unload()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    text_cos = float(np.min((t16 * t32).sum(axis=-1)))
    img_cos = float(np.min((i16 * i32).sum(axis=-1)))
    if text_cos < 0.999 or img_cos < 0.999:
        raise RuntimeError(f"FP16 vs FP32 parity regression: text_cos={text_cos:.6f} img_cos={img_cos:.6f}")
    return {"text_min_cos_fp16_vs_fp32": round(text_cos, 6), "image_min_cos_fp16_vs_fp32": round(img_cos, 6)}


def main() -> None:
    t_suite = time.perf_counter()
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "serving-smoke")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    _install_deps()
    import torch
    from PIL import Image

    if not torch.cuda.is_available():
        raise RuntimeError("Production T4 regression suite requires CUDA GPU")

    # 1. Runtime isolation check (fresh subprocess with ONLY src/vietmedia/)
    isolation = _check_runtime_isolation()
    print(f"[1/8] runtime_isolation={isolation}", flush=True)

    # 2. Invalid input contracts (pure runtime validation)
    input_checks = _check_invalid_input_contracts()
    print(f"[2/8] invalid_inputs={input_checks}", flush=True)

    # 3. Locate real release_lock.json + frozen datasets (no tuning, fixed fixtures)
    lock_path = _find_input_file("release_lock.json", "vms-g4-locked-adapters-private")
    base_dir = lock_path.parent
    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=base_dir)

    ov_test_json = _find_input_file("test.json", "vms-openviic-test")
    ms_rows_json = _find_input_file("test_rows.json", "vms-msvd-vi-test")
    frozen_qa_json = _find_input_file("frozen_qa.json", "vms-viinfographic-test")

    # 4. Adapter corruption / missing config fail-closed guards
    corrupt_checks = _check_adapter_corruption_guards(lock, base_dir)
    print(f"[3/8] corruption_guards={corrupt_checks}", flush=True)

    # 5. Construct real production AIRuntime from release_lock.json
    settings = ServingSettings(
        release_lock_path=lock_path,
        release_base_dir=base_dir,
        ai_device="cuda",
        ai_enable_local_load=True,
        ai_verify_adapter_files=True,
        ai_gpu_concurrency=1,
        ai_queue_max_size=1,
        ai_inference_timeout_s=60.0,
    )
    rt = AIRuntime(settings)
    ready_ok, ready_info = rt.ready()
    if not ready_ok:
        raise RuntimeError(f"AIRuntime not ready: {ready_info}")

    # Cold-start SigLIP-2
    t_rc0 = time.perf_counter()
    loaded_ret_sha = rt.retrieval_encoder().loaded_adapter_sha256
    ret_cold_s = round(time.perf_counter() - t_rc0, 2)
    if loaded_ret_sha != lock.retrieval.adapter.sha256:
        raise RuntimeError(f"Retrieval adapter SHA mismatch: {loaded_ret_sha} != {lock.retrieval.adapter.sha256}")
    print(f"[4/8] siglip2 loaded sha={loaded_ret_sha[:16]} cold_start_s={ret_cold_s}", flush=True)

    # 6. Image retrieval + Video retrieval + Temporal pooling regression
    img_res, img_perf = _run_image_retrieval_regression(rt, ov_test_json, ov_test_json.parent / "images")
    vid_res, vid_perf = _run_video_retrieval_regression(rt, ms_rows_json, ms_rows_json.parent)
    print(f"[5/8] image_ret={img_res['metrics']} video_ret={vid_res['metrics']}", flush=True)

    # Pre-compute QA-C0 corpus image embeddings BEFORE loading Qwen3-VL-8B (real SigLIP-2 embeddings)
    qa_items = normalize_qa_items(json.loads(frozen_qa_json.read_text(encoding="utf-8")))
    qa_root = frozen_qa_json.parent
    single_items = [r for r in qa_items if r["kind"] == "single"]
    multi_items = [r for r in qa_items if r["kind"] == "multi"]
    rag_corpus = single_items[:NUM_QA_RAG_CORPUS]
    rag_ids = [r["question_id"] for r in rag_corpus]
    rag_paths = [qa_root / r["image_paths"][0] for r in rag_corpus]
    rag_img_embs = validate_and_normalize_embeddings(rt.encode_images(rag_paths), expected_dim=rt.embedding_dim)
    rag_q_embs = [validate_and_normalize_embeddings(rt.encode_query_text(r["question"])[0].reshape(1, -1), expected_dim=rt.embedding_dim)[0] for r in single_items[:NUM_QA_RAG_QUERIES]]
    rag_path_map = dict(zip(rag_ids, rag_paths))

    # Bounded queue + timeout test on live AIRuntime
    bp_checks = _check_backpressure_and_timeout(rt)
    print(f"[6/8] backpressure={bp_checks}", flush=True)

    # Cold-start Qwen3-VL-8B (both locked models live inside single AIRuntime process!)
    t_qc0 = time.perf_counter()
    loaded_qa_sha = rt.qa_adapter().loaded_adapter_sha256
    qa_cold_s = round(time.perf_counter() - t_qc0, 2)
    if loaded_qa_sha != lock.qa.adapter.sha256:
        raise RuntimeError(f"QA adapter SHA mismatch: {loaded_qa_sha} != {lock.qa.adapter.sha256}")
    print(f"[7/8] qwen3vl loaded sha={loaded_qa_sha[:16]} cold_start_s={qa_cold_s}", flush=True)

    # Real single-image QA-S, multi-image QA-S, and retrieval-augmented QA-C0
    all_preds: list[dict[str, Any]] = []
    single_preds: list[dict[str, Any]] = []
    multi_preds: list[dict[str, Any]] = []
    rag_preds: list[dict[str, Any]] = []

    for mode_tag, subset in (("qa_s_single", single_items[:NUM_QA_SINGLE]), ("qa_s_multi", multi_items[:NUM_QA_MULTI])):
        for item in subset:
            imgs = [Image.open(qa_root / p).convert("RGB") for p in item["image_paths"]]
            ev = [EvidenceItem(evidence_id=f"ev_{i}", source_image_id=p, media_type="image") for i, p in enumerate(item["image_paths"])]
            resp = rt.answer_qa(
                question_vi=item["question"],
                images=imgs,
                evidence=ev,
                qa_mode="QA-S",
                annotated_relevant_sources=set(item["image_paths"]),
            )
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
            row["suite_group"] = mode_tag
            all_preds.append(row)
            (single_preds if mode_tag == "qa_s_single" else multi_preds).append(row)

    rag_top1_hits = 0
    for item, q_emb in zip(single_items[:NUM_QA_RAG_QUERIES], rag_q_embs):
        top_ids, top_scores = chunked_exact_topk(q_emb.reshape(1, -1), rag_img_embs, rag_ids, top_k=2)
        ret_ids = top_ids[0]
        if ret_ids and ret_ids[0] == item["question_id"]:
            rag_top1_hits += 1
        imgs = [Image.open(rag_path_map[doc_id]).convert("RGB") for doc_id in ret_ids]
        ev = [EvidenceItem(evidence_id=f"ev_{i}", source_image_id=doc_id, media_type="image") for i, doc_id in enumerate(ret_ids)]
        resp = rt.answer_qa(
            question_vi=item["question"],
            images=imgs,
            evidence=ev,
            qa_mode="QA-C0",
            annotated_relevant_sources={item["question_id"]},
        )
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
        row["suite_group"] = "qa_c0_rag"
        row["retrieved_ids"] = ret_ids
        row["retrieved_scores"] = top_scores[0]
        row["top1_hit"] = bool(ret_ids and ret_ids[0] == item["question_id"])
        all_preds.append(row)
        rag_preds.append(row)

    peak_vram_dual = collect_per_device_vram(torch)
    runtime_meta = rt.metadata()

    # 7. Shutdown & memory cleanup check
    rt.shutdown()
    gc.collect()
    torch.cuda.empty_cache()
    after_ready_ok, after_ready_info = rt.ready()
    after_alloc = {
        f"cuda:{i}": round(torch.cuda.memory_allocated(i) / (1024 * 1024), 1)
        for i in range(torch.cuda.device_count())
    }
    cleanup_ok = (not after_ready_ok) and after_ready_info.get("status") == "shutting_down"
    if not cleanup_ok:
        raise RuntimeError(f"Runtime shutdown check failed: {after_ready_ok} {after_ready_info}")

    # 8. FP16 vs FP32 embedding parity on real locked SigLIP-2 adapter (after unloading dual stack)
    parity = _check_fp16_vs_fp32_parity(lock, base_dir, rag_paths[0], [single_items[0]["question"], "người đang chuẩn bị đồ ăn"])
    print(f"[8/8] fp16_vs_fp32_parity={parity} cleanup_alloc_mb={after_alloc}", flush=True)

    qa_s_single_sum = summarize_qa_predictions(single_preds)["overall"]
    qa_s_multi_sum = summarize_qa_predictions(multi_preds)["overall"]
    qa_c0_sum = summarize_qa_predictions(rag_preds)["overall"]
    qa_overall_sum = summarize_qa_predictions(single_preds + multi_preds)["overall"]

    perf_metrics: dict[str, Any] = {
        "schema_version": 2,
        "kind": "production_regression_performance",
        "run_id": run_id,
        "cold_start": {"siglip2_s": ret_cold_s, "qwen3_vl_s": qa_cold_s},
        "image_retrieval": img_perf,
        "video_retrieval": vid_perf,
        "qa_s_single_latency": _latency_stats([r["latency_ms"] for r in single_preds]),
        "qa_s_multi_latency": _latency_stats([r["latency_ms"] for r in multi_preds]),
        "qa_c0_rag_latency": _latency_stats([r["latency_ms"] for r in rag_preds]),
        "peak_vram_dual_loaded": peak_vram_dual,
        "allocated_vram_after_shutdown_mb": after_alloc,
        "total_elapsed_s": round(time.perf_counter() - t_suite, 2),
    }

    report: dict[str, Any] = {
        "schema_version": 2,
        "kind": "production_ai_regression_suite",
        "scope_note": "AI runtime regression on Tesla T4 only; live Docker/PG/Qdrant/MinIO/Redis E2E belongs to G6.",
        "stage": stage,
        "run_id": run_id,
        "release_id": lock.release_id,
        "config_hash": lock.config_hash(),
        "core_sha256": os.environ.get("VMS_CORE_SHA256"),
        "loaded_retrieval_adapter_sha256": loaded_ret_sha,
        "loaded_qa_adapter_sha256": loaded_qa_sha,
        "runtime_metadata": runtime_meta,
        "runtime_isolation": isolation,
        "invalid_input_checks": input_checks,
        "adapter_corruption_guards": corrupt_checks,
        "backpressure_and_timeout": bp_checks,
        "fp16_vs_fp32_parity": parity,
        "image_retrieval_regression": img_res,
        "video_retrieval_regression": vid_res,
        "qa_regression": {
            "qa_s_overall": qa_overall_sum,
            "qa_s_single": qa_s_single_sum,
            "qa_s_multi": qa_s_multi_sum,
            "qa_c0_rag": {**qa_c0_sum, "top1_hits": rag_top1_hits, "queries": len(rag_preds)},
        },
        "shutdown_cleanup": {"ready_after_shutdown": after_ready_ok, "status": after_ready_info.get("status"), "allocated_mb": after_alloc},
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "elapsed_s": perf_metrics["total_elapsed_s"],
    }

    rp = out / "regression_report.json"
    pp = out / "regression_predictions.jsonl"
    mp_perf = out / "performance_metrics.json"
    write_json(rp, report)
    write_jsonl(pp, all_preds)
    write_json(mp_perf, perf_metrics)
    write_eval_manifest(
        out,
        kind="production_ai_regression_suite",
        stage=stage,
        run_id=run_id,
        source_sha256=source_sha,
        file_paths=[rp, pp, mp_perf],
        extra_meta={
            "release_id": lock.release_id,
            "config_hash": lock.config_hash(),
            "loaded_retrieval_adapter_sha256": loaded_ret_sha,
            "loaded_qa_adapter_sha256": loaded_qa_sha,
            "core_sha256": os.environ.get("VMS_CORE_SHA256"),
        },
    )
    print(f"PRODUCTION REGRESSION SUITE COMPLETE elapsed_s={perf_metrics['total_elapsed_s']}", flush=True)


if __name__ == "__main__":
    main()
