"""Canonical thin Kaggle orchestrator for G3-Retrieval SigLIP-2 fine-tuning & smoke."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation import compute_similarity_matrix, evaluate_rankings, load_msvd_queries, load_openviic_split
from offline.kaggle.kernels.smoke.retrieval_ft_checks import run_ft_smoke_checks, write_ft_smoke_outputs
from src.vietmedia.retrieval import (
    aggregate_frame_embeddings,
    normalize_query_vi,
    sample_uniform_frames,
    unwrap_feature_tensor,
)

MODEL_ID = "google/siglip2-so400m-patch14-384"
MODEL_REV = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"
SEED = 42


def _install_deps() -> None:
    pkgs = [
        "transformers>=4.49.0",
        "peft>=0.14.0",
        "accelerate>=1.0.0",
        "sentencepiece",
        "pillow",
        "opencv-python-headless",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def _find_dir(env_key: str, marker: str, sibling: str) -> Path:
    explicit = os.environ.get(env_key, "").strip()
    if explicit and (Path(explicit) / marker).is_file():
        return Path(explicit)
    for cand in sorted(Path("/kaggle/input").rglob(marker)):
        if (cand.parent / sibling).is_dir():
            return cand.parent
    raise FileNotFoundError(f"Could not locate {marker} with sibling {sibling}")


def _enc_imgs(
    model: Any, processor: Any, device: str, paths: list[Path], batch_size: int, torch_mod: Any
) -> np.ndarray:
    from PIL import Image

    chunks = []
    for i in range(0, len(paths), batch_size):
        inp = processor(
            images=[Image.open(p).convert("RGB") for p in paths[i : i + batch_size]], return_tensors="pt"
        ).to(device)
        with torch_mod.inference_mode():
            feat = unwrap_feature_tensor(model.get_image_features(**inp)).float()
            chunks.append(torch_mod.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _enc_txts(model: Any, processor: Any, device: str, texts: list[str], batch_size: int, torch_mod: Any) -> np.ndarray:
    normed = [normalize_query_vi(t, lowercase=True) for t in texts]
    chunks = []
    for i in range(0, len(normed), batch_size * 2):
        inp = processor(
            text=normed[i : i + batch_size * 2],
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        with torch_mod.inference_mode():
            feat = unwrap_feature_tensor(model.get_text_features(**inp)).float()
            chunks.append(torch_mod.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _encode_msvd_dev_clips(
    model: Any,
    processor: Any,
    device: str,
    ms_root: Path,
    ms_ids: list[str],
    num_frames: int,
    batch_size: int,
    torch_mod: Any,
) -> np.ndarray:
    flat_frames = [im for cid in ms_ids for im in sample_uniform_frames(ms_root / cid, num_frames=num_frames)]
    ms_chunks = []
    for i in range(0, len(flat_frames), batch_size):
        inp = processor(images=flat_frames[i : i + batch_size], return_tensors="pt").to(device)
        with torch_mod.inference_mode():
            feat = unwrap_feature_tensor(model.get_image_features(**inp)).float()
            ms_chunks.append(torch_mod.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
    ms_frames = np.concatenate(ms_chunks, axis=0).reshape(len(ms_ids), num_frames, -1)
    return np.stack([aggregate_frame_embeddings(ms_frames[i], method="mean") for i in range(len(ms_ids))])


def _encode_dev(
    model: Any,
    processor: Any,
    device: str,
    ov_data: tuple[Any, ...],
    ms_data: tuple[Any, ...],
    num_frames: int = 4,
    batch_size: int = 32,
) -> dict[str, Any]:
    import torch
    from PIL import ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    model.eval()
    ov_root, ov_ids, ov_texts, ov_qids, ov_qrels = ov_data
    ms_root, ms_ids, ms_texts, ms_qids, ms_qrels = ms_data
    ov_img = _enc_imgs(model, processor, device, [ov_root / "images" / iid for iid in ov_ids], batch_size, torch)
    m_ov, _ = evaluate_rankings(
        compute_similarity_matrix(_enc_txts(model, processor, device, ov_texts, batch_size, torch), ov_img),
        ov_qids,
        ov_ids,
        ov_qrels,
    )
    ms_clip = _encode_msvd_dev_clips(model, processor, device, ms_root, ms_ids, num_frames, batch_size, torch)
    m_ms, _ = evaluate_rankings(
        compute_similarity_matrix(_enc_txts(model, processor, device, ms_texts, batch_size, torch), ms_clip),
        ms_qids,
        ms_ids,
        ms_qrels,
    )
    return {"openviic_dev": m_ov, "msvd_vi_dev": m_ms}


def main() -> None:
    meta = (
        os.environ["VMS_RUN_ID"],
        os.environ.get("VMS_STAGE", "retrieval-pilot"),
        os.environ["VMS_SOURCE_SHA256"],
        os.environ.get("VMS_RETRIEVAL_FT_MODE", "smoke").strip().lower(),
    )
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    _install_deps()
    import torch
    from PIL import ImageFile
    from transformers import AutoModel, AutoProcessor

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ov_root, ms_root = (
        _find_dir("VMS_OPENVIIC_ROOT", "dev.json", "images"),
        _find_dir("VMS_MSVD_ROOT", "rows.json", "videos"),
    )
    ov_ids, _, ov_qids, ov_texts, ov_qrels, _ = load_openviic_split(ov_root / "dev.json", ov_root / "images")
    ms_ids, ms_qids, ms_texts, ms_qrels = load_msvd_queries(
        json.loads((ms_root / "rows.json").read_text(encoding="utf-8")), max_captions_per_clip=5
    )
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=torch.float32).to(device)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    load_s = round(time.perf_counter() - t0, 2)
    ov_data, ms_data = (ov_root, ov_ids, ov_texts, ov_qids, ov_qrels), (ms_root, ms_ids, ms_texts, ms_qids, ms_qrels)
    r0 = (
        {"skipped": True, "ref_run_id": "d1b30f970ceb4763"}
        if os.environ.get("VMS_SKIP_R0", "0").strip().lower() in ("1", "true", "yes")
        else _encode_dev(model, processor, device, ov_data, ms_data)
    )
    smoke_checks = run_ft_smoke_checks(model, processor, device, ov_data, ms_root, ms_ids, torch)
    write_ft_smoke_outputs(out, meta, (MODEL_ID, MODEL_REV), model, load_s, r0, smoke_checks, torch)


if __name__ == "__main__":
    main()
