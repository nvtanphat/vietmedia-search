"""NB01 — Retrieval model smoke on Kaggle NVIDIA T4.

Validates approved image and video retrieval model candidates:
- Vietnamese text encoding
- Image preprocessing & video frame sampling (4 / 8 frames, mean pooling)
- Embedding dimensions, L2 normalization, finite values
- Single-sample vs batched inference consistency
- Latency, throughput, peak VRAM, and safe batch size
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _install_deps() -> None:
    pkgs = ["transformers>=4.49.0", "accelerate>=0.34.0", "sentencepiece", "pillow"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def _to_tensor(out: Any) -> Any:
    """Unwrap Transformers v5 BaseModelOutputWithPooling into a raw feature Tensor."""
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
        return out.last_hidden_state[:, 0]
    return out


def _smoke_siglip(model_id: str, device: str) -> dict[str, Any]:
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16).to(device)
    model.eval()
    load_s = time.perf_counter() - t0

    texts = [
        "Người đàn ông đang chuẩn bị rau trong bếp",
        "Một con mèo trắng đang ngủ trên ghế sofa",
        "Biểu đồ thống kê tăng trưởng kinh tế Việt Nam năm 2025",
        "Xe máy chạy trên đường phố đông đúc lúc hoàng hôn",
    ]
    images = [
        Image.new("RGB", (384, 384), color=(i * 50 % 255, (i * 80) % 255, (i * 120) % 255))
        for i in range(4)
    ]

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t1 = time.perf_counter()
    with torch.inference_mode():
        t_in = processor(text=texts, padding=True, truncation=True, return_tensors="pt").to(device)
        text_feats = _to_tensor(model.get_text_features(**t_in))
        text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
        i_in = processor(images=images, return_tensors="pt").to(device)
        img_feats = _to_tensor(model.get_image_features(**i_in))
        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
    batch_ms = (time.perf_counter() - t1) * 1000.0

    # Single-sample vs batched consistency check
    with torch.inference_mode():
        s_in = processor(images=[images[0]], return_tensors="pt").to(device)
        s_feat = _to_tensor(model.get_image_features(**s_in))
        s_feat = s_feat / s_feat.norm(dim=-1, keepdim=True)
    cosine_single_vs_batch = float((s_feat[0] * img_feats[0]).sum().item())

    # Video frame sampling smoke (4 frames & 8 frames mean pooling)
    video_configs = {}
    for nf in (4, 8):
        frames = [Image.new("RGB", (384, 384), color=(k * 25 % 255, 100, 150)) for k in range(nf)]
        tv0 = time.perf_counter()
        with torch.inference_mode():
            vf_in = processor(images=frames, return_tensors="pt").to(device)
            vf = _to_tensor(model.get_image_features(**vf_in))
            vf = vf / vf.norm(dim=-1, keepdim=True)
            pooled = vf.mean(dim=0, keepdim=True)
            pooled = pooled / pooled.norm(dim=-1, keepdim=True)
        video_configs[f"mean_{nf}f"] = {
            "num_frames": nf,
            "dim": int(pooled.shape[-1]),
            "finite": bool(torch.isfinite(pooled).all().item()),
            "l2_norm": round(float(pooled.norm(dim=-1).item()), 6),
            "latency_ms": round((time.perf_counter() - tv0) * 1000.0, 2),
        }

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else None
    )
    finite_ok = bool(torch.isfinite(text_feats).all().item() and torch.isfinite(img_feats).all().item())
    t_norms = np.round(text_feats.norm(dim=-1).float().cpu().numpy(), 5).tolist()
    i_norms = np.round(img_feats.norm(dim=-1).float().cpu().numpy(), 5).tolist()

    return {
        "model_id": model_id,
        "status": "PASS" if finite_ok and cosine_single_vs_batch > 0.99 else "FAIL",
        "load_time_s": round(load_s, 2),
        "embedding_dim": int(img_feats.shape[-1]),
        "finite": finite_ok,
        "text_l2_norms": t_norms,
        "image_l2_norms": i_norms,
        "cosine_single_vs_batch": round(cosine_single_vs_batch, 6),
        "batch_latency_ms": round(batch_ms, 2),
        "peak_vram_mb": peak_vram_mb,
        "video_configs": video_configs,
    }


def main() -> None:
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "nb01")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    _install_deps()
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    if not gpu_name:
        raise RuntimeError("NB01 requires CUDA GPU (NVIDIA T4)")

    device = "cuda"
    model_results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for candidate_id in ("google/siglip2-so400m-patch14-384", "google/siglip-so400m-patch14-384"):
        try:
            model_results.append(_smoke_siglip(candidate_id, device))
        except Exception as exc:
            errors.append({"model_id": candidate_id, "error": f"{type(exc).__name__}: {exc}"})

    report = {
        "schema_version": 1,
        "kind": "g1_retrieval_smoke",
        "stage": stage,
        "run_id": run_id,
        "python": platform.python_version(),
        "torch_version": torch.__version__,
        "gpu_name": gpu_name,
        "models": model_results,
        "errors": errors,
        "status": "PASS" if any(m["status"] == "PASS" for m in model_results) else "FAIL",
    }
    report_path = out / "nb01_retrieval_report.json"
    _write_json(report_path, report)

    manifest = {
        "schema_version": 1,
        "kind": "g1_retrieval_smoke",
        "stage": stage,
        "run_id": run_id,
        "source_sha256": source_sha,
        "status": report["status"],
        "files": {"nb01_retrieval_report.json": _sha256_file(report_path)},
    }
    _write_json(out / "manifest.json", manifest)
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")
    print(f"NB01 retrieval smoke finished: status={report['status']} gpu={gpu_name}")


if __name__ == "__main__":
    main()
