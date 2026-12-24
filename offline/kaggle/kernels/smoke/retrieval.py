"""NB01 — Thin Kaggle orchestrator for retrieval model smoke (uses src.vietmedia)."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from offline.evaluation import write_eval_manifest, write_json
from src.vietmedia.config import RetrievalConfig
from src.vietmedia.retrieval import SiglipRetrievalEncoder, validate_and_normalize_embeddings

MODEL_REVISIONS = {
    "google/siglip2-so400m-patch14-384": "e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
    "google/siglip-so400m-patch14-384": "main",
}


def _smoke_single_retrieval_model(
    model_id: str, rev: str, out: Path, torch_mod: Any, np_mod: Any, image_cls: Any
) -> dict:
    cfg = RetrievalConfig(model_id=model_id, model_revision=rev, processor_revision=rev)
    enc = SiglipRetrievalEncoder(cfg, device="cuda")
    enc.load()
    tmp_imgs = []
    for i in range(4):
        fp = out / f"_smoke_{i}.jpg"
        image_cls.new("RGB", (384, 384), color=(i * 50 % 255, (i * 80) % 255, (i * 120) % 255)).save(fp)
        tmp_imgs.append(fp)
    t0 = time.perf_counter()
    img_mat = enc.encode_images(tmp_imgs)
    txt_mat = enc.encode_texts(["Người đàn ông đang chuẩn bị rau trong bếp", "Một con mèo trắng đang ngủ"])
    cos = float((enc.encode_images([tmp_imgs[0]])[0] * img_mat[0]).sum())
    for fp in tmp_imgs:
        fp.unlink(missing_ok=True)
    validate_and_normalize_embeddings(txt_mat, expected_dim=cfg.embedding_dim)
    validate_and_normalize_embeddings(np_mod.asarray(img_mat), expected_dim=cfg.embedding_dim)
    return {
        "model_id": model_id,
        "status": "PASS" if cos > 0.99 else "FAIL",
        "load_time_s": round(enc.load_time_s, 2),
        "embedding_dim": int(img_mat.shape[-1]),
        "cosine_single_vs_batch": round(cos, 6),
        "batch_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "peak_vram_mb": round(torch_mod.cuda.max_memory_allocated() / (1024 * 1024), 1),
    }


def _write_retrieval_smoke_outputs(
    out: Path, run_id: str, stage: str, source_sha: str, results: list[dict[str, Any]], torch_mod: Any
) -> None:
    report = {
        "schema_version": 1,
        "kind": "g1_retrieval_smoke",
        "stage": stage,
        "run_id": run_id,
        "core_sha256": os.environ.get("VMS_CORE_SHA256"),
        "python": platform.python_version(),
        "gpu_name": torch_mod.cuda.get_device_name(0),
        "models": results,
        "status": "PASS" if all(m["status"] == "PASS" for m in results) else "FAIL",
    }
    rp = out / "nb01_retrieval_report.json"
    write_json(rp, report)
    write_eval_manifest(
        out,
        kind="g1_retrieval_smoke",
        stage=stage,
        run_id=run_id,
        source_sha256=source_sha,
        file_paths=[rp],
        extra_meta={"core_sha256": os.environ.get("VMS_CORE_SHA256")},
    )


def main() -> None:
    run_id, stage, source_sha = (
        os.environ["VMS_RUN_ID"],
        os.environ.get("VMS_STAGE", "nb01"),
        os.environ["VMS_SOURCE_SHA256"],
    )
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "transformers>=4.49.0", "accelerate", "sentencepiece", "pillow"],
        check=True,
    )
    import numpy as np
    import torch
    from PIL import Image

    if not torch.cuda.is_available():
        raise RuntimeError("NB01 requires CUDA GPU (NVIDIA T4)")
    results = [_smoke_single_retrieval_model(mid, rev, out, torch, np, Image) for mid, rev in MODEL_REVISIONS.items()]
    _write_retrieval_smoke_outputs(out, run_id, stage, source_sha, results, torch)


if __name__ == "__main__":
    main()
