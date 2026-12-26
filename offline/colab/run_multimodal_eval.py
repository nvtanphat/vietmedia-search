"""Thin Colab T4 orchestrator invoking canonical offline/evaluation/multimodal benchmarks."""

from __future__ import annotations

import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

from offline.evaluation.multimodal.audio_benchmark import run_v3_audio_benchmark
from offline.evaluation.multimodal.common import peak_vram_mb, sha256_file, write_v3_report
from offline.evaluation.multimodal.image_ablation import run_v3_image_ablation
from offline.evaluation.multimodal.qa_rag_ablation import run_v3_qa_rag_ablation
from offline.evaluation.multimodal.video_moment_ablation import run_v3_video_ablation
from src.vietmedia.config import ReleaseLock, RuntimePolicy
from src.vietmedia.serving import ModelResidencyManager, ModelSlotSpec


def _extract_zip_once(zip_path: Path, dest: Path) -> Path:
    if not dest.is_dir() and zip_path.is_file():
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(dest)
    return dest


def _check_gpu_environment(torch_mod: Any) -> dict[str, Any]:
    if not torch_mod.cuda.is_available():
        raise RuntimeError("CUDA GPU required for V3 Colab T4 benchmark suite")
    props = torch_mod.cuda.get_device_properties(0)
    return {
        "device_name": props.name,
        "total_vram_mb": round(props.total_memory / (1024 * 1024), 2),
        "torch": torch_mod.__version__,
        "cuda": torch_mod.version.cuda,
    }


def _run_residency_and_policy_smoke(lock_path: Path, rp_path: Path, torch_mod: Any) -> dict[str, Any]:
    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=lock_path.parent)
    rp = RuntimePolicy.from_file(rp_path)
    rp.validate(release_lock=lock)
    mgr = ModelResidencyManager(budget_mb=14500, cleanup_fn=torch_mod.cuda.empty_cache)
    mgr.acquire(ModelSlotSpec("qwen3_vl_qlora", "pinned", 5500), lambda: None)
    mgr.acquire(ModelSlotSpec("siglip2_dual_lora", "pinned", 1200), lambda: None)
    mgr.acquire(ModelSlotSpec("whisper_turbo", "evictable", 4200), lambda: None)
    mgr.acquire(ModelSlotSpec("laion_clap", "evictable", 1800), lambda: None)
    return {"policy_id": rp.policy_id, "selective_enabled": rp.selective.enabled, "residency": mgr.status()}


def _run_selected_stage(stage: str, release_dir: Path, data_root: Path, out_dir: Path) -> dict[str, Any]:
    lock_path = release_dir / "release_lock.json"
    if stage == "audio":
        return run_v3_audio_benchmark(
            out_dir,
            max_asr_samples=int(os.environ.get("VMS_MAX_ASR_SAMPLES", "60")),
            max_clap_clips=int(os.environ.get("VMS_MAX_CLAP_CLIPS", "200")),
        )
    if stage == "image":
        return run_v3_image_ablation(
            lock_path,
            release_dir,
            out_dir,
            data_dir=data_root / "openviic",
            max_dev_images=int(os.environ.get("VMS_MAX_DEV_IMAGES", "300")),
            max_test_images=int(os.environ.get("VMS_MAX_TEST_IMAGES", "500")),
        )
    if stage == "video":
        return run_v3_video_ablation(
            lock_path,
            release_dir,
            out_dir,
            msvd_dir=data_root / "msvd_vi",
            max_videos=int(os.environ.get("VMS_MAX_VIDEOS", "80")),
        )
    if stage == "qa":
        return run_v3_qa_rag_ablation(
            lock_path,
            release_dir,
            out_dir,
            eval_jsonl=data_root / "dev_60" / "dev_60.jsonl",
            image_root=data_root / "dev_60",
            max_samples=int(os.environ.get("VMS_MAX_QA_SAMPLES", "60")),
        )
    raise ValueError(f"Unknown Colab V3 stage: {stage!r}")


def _update_bundle_manifest(out_dir: Path) -> dict[str, Any]:
    files = {
        p.name: sha256_file(p)
        for p in sorted(out_dir.iterdir())
        if p.is_file() and p.name != "bundle_sha256_manifest.json"
    }
    manifest = {"schema_version": 1, "generated_at": time.time(), "files": files}
    (out_dir / "bundle_sha256_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    import torch

    stage = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    root = Path(os.environ.get("VMS_COLAB_ROOT", "/content/vms_work"))
    out_dir = Path(os.environ.get("VMS_OUTPUT_DIR", "/content/vms_out"))
    out_dir.mkdir(parents=True, exist_ok=True)
    release_dir = _extract_zip_once(root / "release_bundle.zip", root / "release")
    data_root = root / "data"
    if stage == "smoke":
        info = _check_gpu_environment(torch)
        rp_path = release_dir / "configs" / "runtime_policy.json"
        if not rp_path.is_file():
            rp_path = root / "core" / "configs" / "releases" / "runtime_policy.json"
        res = {"gpu": info, "smoke": _run_residency_and_policy_smoke(release_dir / "release_lock.json", rp_path, torch)}
        write_v3_report(out_dir, "colab_smoke.json", res)
        print(json.dumps(res, ensure_ascii=False))
        return 0
    rep = _run_selected_stage(stage, release_dir, data_root, out_dir)
    _update_bundle_manifest(out_dir)
    print(
        json.dumps(
            {"stage": stage, "peak_vram": peak_vram_mb(torch), "elapsed_s": rep.get("elapsed_s")}, ensure_ascii=False
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
