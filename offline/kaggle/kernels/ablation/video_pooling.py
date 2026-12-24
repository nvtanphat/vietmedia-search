"""G3-Retrieval Video Ablation & SIGROT Smoke (downloads MSVD-Vi directly from HF at pinned rev).

Uses shared core src.vietmedia.retrieval and offline.evaluation.
Benchmarks 4f/8f uniform sampling x mean/max pooling + real video-caption multi-positive loss,
SIGROT UOT solver, and TemporalAttentionPool gradient smoke on Tesla T4.
"""

from __future__ import annotations

import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation import (
    compute_similarity_matrix,
    evaluate_rankings,
    load_msvd_queries,
    split_msvd_by_url_group,
    write_eval_manifest,
    write_json,
)
from offline.training.retrieval_losses import multi_positive_sigmoid_loss, sigrot_unbalanced_ot_loss
from offline.training.temporal import build_temporal_attention_pool
from src.vietmedia.retrieval import (
    aggregate_frame_embeddings,
    normalize_query_vi,
    sample_uniform_frames,
    unwrap_feature_tensor,
)

MODEL_ID = "google/siglip2-so400m-patch14-384"
MODEL_REV = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"
MSVD_REPO = "NTQAI/MSVD-Video-Captioning-Vi"
MSVD_REV = "aebe0f58168ce426ead23bb41c87dee3e6e1dd37"
SEED = 42


def _install_deps() -> None:
    pkgs = [
        "transformers>=4.49.0",
        "huggingface_hub>=0.27.0",
        "sentencepiece",
        "pillow",
        "opencv-python-headless",
        "pandas",
        "pyarrow",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def _encode_dev_texts(model: Any, processor: Any, ms_texts: list[str], device: str, torch_mod: Any) -> np.ndarray:
    normed = [normalize_query_vi(t, lowercase=True) for t in ms_texts]
    chunks = []
    for i in range(0, len(normed), 64):
        inp = processor(
            text=normed[i : i + 64], padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        ).to(device)
        with torch_mod.inference_mode():
            feat = unwrap_feature_tensor(model.get_text_features(**inp)).float()
            chunks.append(torch_mod.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _run_pooling_ablation(
    model: Any,
    processor: Any,
    ms_root: Path,
    ms_ids: list[str],
    ms_qids: list[str],
    ms_qrels: dict,
    txt_emb: np.ndarray,
    device: str,
    torch_mod: Any,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for num_frames in (4, 8):
        t0 = time.perf_counter()
        flat_frames = [im for cid in ms_ids for im in sample_uniform_frames(ms_root / cid, num_frames=num_frames)]
        v_chunks = []
        for i in range(0, len(flat_frames), 32):
            inp = processor(images=flat_frames[i : i + 32], return_tensors="pt").to(device)
            with torch_mod.inference_mode():
                feat = unwrap_feature_tensor(model.get_image_features(**inp)).float()
                v_chunks.append(torch_mod.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
        frame_emb = np.concatenate(v_chunks, axis=0).reshape(len(ms_ids), num_frames, -1)
        enc_s = round(time.perf_counter() - t0, 2)
        for pool_method in ("mean", "max"):
            clip_emb = np.stack(
                [aggregate_frame_embeddings(frame_emb[i], method=pool_method) for i in range(len(ms_ids))]
            )
            metrics, _ = evaluate_rankings(compute_similarity_matrix(txt_emb, clip_emb), ms_qids, ms_ids, ms_qrels)
            rows.append({"num_frames": num_frames, "pooling": pool_method, "encode_time_s": enc_s, **metrics})
    return rows


def _forward_sigrot_smoke(
    model: Any,
    processor: Any,
    ms_root: Path,
    vid_ids_s: list[str],
    ms_texts: list[str],
    ms_qids: list[str],
    ms_qrels: dict,
    device: str,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    vid_frames = [im for cid in vid_ids_s for im in sample_uniform_frames(ms_root / cid, num_frames=4)]
    inp_vf = processor(images=vid_frames, return_tensors="pt").to(device)
    texts = [normalize_query_vi(t, lowercase=True) for t in ms_texts[:4]]
    inp_ts = processor(text=texts, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)
    vf_emb = unwrap_feature_tensor(model.get_image_features(**inp_vf)).view(4, 4, -1)
    ts_emb = unwrap_feature_tensor(model.get_text_features(**inp_ts))
    pool = build_temporal_attention_pool(vf_emb.shape[-1]).to(device)
    clip_s = pool(vf_emb)
    mp_res = multi_positive_sigmoid_loss(
        clip_s, ts_emb, vid_ids_s, [next(iter(ms_qrels[q])) for q in ms_qids[:4]], model.logit_scale, model.logit_bias
    )
    sigrot_res = sigrot_unbalanced_ot_loss(
        clip_s, ts_emb, clip_s.detach(), ts_emb.detach(), eps=0.05, reg_m=0.5, max_iter=50
    )
    return pool, mp_res, sigrot_res


def _run_sigrot_smoke(
    model: Any,
    processor: Any,
    ms_root: Path,
    ms_ids: list[str],
    ms_qids: list[str],
    ms_texts: list[str],
    ms_qrels: dict,
    device: str,
    torch_mod: Any,
) -> dict[str, Any]:
    model.train()
    pool, mp_res, sigrot_res = _forward_sigrot_smoke(
        model, processor, ms_root, ms_ids[:4], ms_texts, ms_qids, ms_qrels, device
    )
    loss = 0.1 * mp_res["loss"] + sigrot_res["loss"]
    if not torch_mod.isfinite(loss):
        raise RuntimeError(f"Non-finite smoke loss: {loss.item()}")
    loss.backward()
    pool_gn = float(pool.score_proj.weight.grad.norm().item())
    if not math.isfinite(pool_gn):
        raise RuntimeError(f"Non-finite pool grad norm: {pool_gn}")
    peak_vram = (
        round(torch_mod.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch_mod.cuda.is_available() else 0.0
    )
    return {
        "multi_positive_loss": round(float(mp_res["loss"].item()), 5),
        "sigrot_loss": round(float(sigrot_res["loss"].item()), 5),
        "sigrot_transport_mass": round(sigrot_res["transport_mass"], 5),
        "pool_grad_norm": round(pool_gn, 6),
        "peak_vram_mb": peak_vram,
    }


def _load_msvd_dev_queries(snapshot_download: Any, pd_mod: Any) -> tuple[Path, list[str], list[str], list[str], dict]:
    ms_root = Path(snapshot_download(repo_id=MSVD_REPO, repo_type="dataset", revision=MSVD_REV))
    df = pd_mod.read_parquet(ms_root / "data" / "train.parquet")
    all_rows = [
        {"video": str(r["video"]), "captions": [str(x) for x in r["captions"]], "url": str(r.get("url") or r["video"])}
        for r in df.to_dict(orient="records")
    ]
    _, dev_rows, _ = split_msvd_by_url_group(all_rows, seed=SEED, dev_ratio=0.15, test_ratio=0.15)
    ms_ids, ms_qids, ms_texts, ms_qrels = load_msvd_queries(dev_rows, max_captions_per_clip=5)
    return ms_root, ms_ids, ms_qids, ms_texts, ms_qrels


def _write_pooling_outputs(
    out: Path, meta: tuple[str, str, str], n_clips: int, n_q: int, ablation_rows: Any, smoke: Any, torch_mod: Any
) -> None:
    run_id, stage, source_sha = meta
    rp = out / "msvd_video_ablation_report.json"
    rep = {
        "schema_version": 2,
        "kind": "g3_retrieval_msvd_video_ablation",
        "stage": stage,
        "run_id": run_id,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REV,
        "dataset_repo": MSVD_REPO,
        "dataset_revision": MSVD_REV,
        "clips": n_clips,
        "queries": n_q,
        "ablations": ablation_rows,
        "smoke": smoke,
        "python": platform.python_version(),
        "torch": torch_mod.__version__,
    }
    write_json(rp, rep)
    write_eval_manifest(
        out,
        kind="g3_retrieval_msvd_video_ablation",
        stage=stage,
        run_id=run_id,
        source_sha256=source_sha,
        file_paths=[rp],
    )


def main() -> None:
    meta = (
        os.environ["VMS_RUN_ID"],
        os.environ.get("VMS_STAGE", "video-pooling-ablation"),
        os.environ["VMS_SOURCE_SHA256"],
    )
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    _install_deps()
    import pandas as pd
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoProcessor

    random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ms_root, ms_ids, ms_qids, ms_texts, ms_qrels = _load_msvd_dev_queries(snapshot_download, pd)
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=torch.float32).to(device)
    model.eval()
    txt_emb = _encode_dev_texts(model, processor, ms_texts, device, torch)
    ablation_rows = _run_pooling_ablation(model, processor, ms_root, ms_ids, ms_qids, ms_qrels, txt_emb, device, torch)
    smoke = _run_sigrot_smoke(model, processor, ms_root, ms_ids, ms_qids, ms_texts, ms_qrels, device, torch)
    _write_pooling_outputs(out, meta, len(ms_ids), len(ms_qids), ablation_rows, smoke, torch)


if __name__ == "__main__":
    main()
