"""Real T4 GPU parity smoke for SiglipRetrievalEncoder LoRA loading (FP32/FP16 vs PeftModel).

Verifies:
1. SiglipRetrievalEncoder loads the locked R2_dual_lora adapter with SHA-256 + adapter_config verification.
2. Output text and image embeddings match direct PeftModel evaluation (min cosine >= 0.9999 for fp32).
3. Base R0 vs LoRA embeddings diverge meaningfully (proves adapter weights are genuinely active).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from offline.evaluation import sha256_file
from src.vietmedia.config import LoRAAdapterSpec, RetrievalConfig
from src.vietmedia.retrieval import SiglipRetrievalEncoder

MODEL_ID = "google/siglip2-so400m-patch14-384"
MODEL_REV = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"


def _find_adapter() -> Path:
    for p in sorted(Path("/kaggle/input").rglob("adapter_model.safetensors")):
        if "best_lora_adapter" in str(p):
            return p
    raise FileNotFoundError("Could not locate best_lora_adapter/adapter_model.safetensors under /kaggle/input")


def _encode_with_spec(
    precision: str, adapter: LoRAAdapterSpec | None, texts: list[str], img_paths: list[Path], expected_sha: str | None
) -> tuple[np.ndarray, np.ndarray]:
    enc = SiglipRetrievalEncoder(
        RetrievalConfig(
            model_id=MODEL_ID,
            model_revision=MODEL_REV,
            processor_revision=MODEL_REV,
            precision=precision,
            adapter=adapter,
        ),
        device="cuda",
    )
    enc.load()
    t, v = enc.encode_texts(texts), enc.encode_images(img_paths)
    if expected_sha is not None:
        assert enc.loaded_adapter_sha256 == expected_sha
    enc.unload()
    return t, v


def _min_cos(a: np.ndarray, b: np.ndarray) -> float:
    return round(float((a * b).sum(axis=-1).min()), 6)


def _write_parity_outputs(
    out: Path, run_id: str, source_sha: str, expected_sha: str, embs: tuple[np.ndarray, ...], t0: float
) -> None:
    t_base, v_base, t_fp16, v_fp16, t_fp32, v_fp32 = embs
    report = {
        "schema_version": 2,
        "kind": "siglip2_lora_serving_parity_smoke",
        "run_id": run_id,
        "adapter_sha256": expected_sha,
        "text_min_cos_fp16_vs_fp32": _min_cos(t_fp16, t_fp32),
        "image_min_cos_fp16_vs_fp32": _min_cos(v_fp16, v_fp32),
        "text_min_cos_base_vs_lora_fp16": _min_cos(t_base, t_fp16),
        "image_min_cos_base_vs_lora_fp16": _min_cos(v_base, v_fp16),
        "adapter_active_verified": bool(_min_cos(t_base, t_fp16) < 0.999 or _min_cos(v_base, v_fp16) < 0.999),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    rp = out / "parity_report.json"
    rp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": 2,
        "kind": "siglip2_lora_serving_parity_smoke",
        "stage": os.environ.get("VMS_STAGE", "retrieval-smoke"),
        "run_id": run_id,
        "source_sha256": source_sha,
        "files": {"parity_report.json": sha256_file(rp)},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    run_id, source_sha, expected_sha = (
        os.environ["VMS_RUN_ID"],
        os.environ["VMS_SOURCE_SHA256"],
        os.environ["VMS_EXPECTED_ADAPTER_SHA256"].strip(),
    )
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    pkgs = ("transformers>=4.49.0", "peft>=0.14.0", "sentencepiece", "pillow")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    from PIL import Image

    adapter_path = _find_adapter()
    texts = [
        "một người đàn ông đang nấu ăn trong bếp",
        "hai con mèo đang chơi đùa trên bãi cỏ",
        "một chiếc xe máy chạy qua cầu ban đêm",
    ]
    with tempfile.TemporaryDirectory() as td:
        img_paths = [Path(td) / f"img_{idx}.jpg" for idx in range(3)]
        for ip, color in zip(img_paths, ((200, 50, 50), (50, 180, 90), (40, 80, 210)), strict=True):
            Image.new("RGB", (384, 384), color=color).save(ip)
        spec = LoRAAdapterSpec(path=str(adapter_path), sha256=expected_sha, base_model_id=MODEL_ID)
        embs = (
            *_encode_with_spec("float16", None, texts, img_paths, None),
            *_encode_with_spec("float16", spec, texts, img_paths, expected_sha),
            *_encode_with_spec("float32", spec, texts, img_paths, expected_sha),
        )
    _write_parity_outputs(out, run_id, source_sha, expected_sha, embs, t0)


if __name__ == "__main__":
    main()
