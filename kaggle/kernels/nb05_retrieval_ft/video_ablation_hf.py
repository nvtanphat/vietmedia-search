"""G3-Retrieval Video Ablation & SIGROT Smoke (downloads MSVD-Vi directly from HF at pinned rev).

Uses shared core src.vietmedia.retrieval and src.vietmedia.eval.
Benchmarks 4f/8f uniform sampling x mean/max pooling + real video-caption multi-positive loss,
SIGROT UOT solver, and TemporalAttentionPool gradient smoke on Tesla T4.
"""
from __future__ import annotations

import hashlib
import json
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

from src.vietmedia.eval import aggregate_frame_embeddings, compute_similarity_matrix, evaluate_rankings
from src.vietmedia.retrieval import (
    build_temporal_attention_pool,
    multi_positive_sigmoid_loss,
    normalize_query_vi,
    sample_uniform_frames,
    sigrot_unbalanced_ot_loss,
    unwrap_feature_tensor,
    validate_unique_ids,
)

MODEL_ID = "google/siglip2-so400m-patch14-384"
MODEL_REV = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"
MSVD_REPO = "NTQAI/MSVD-Video-Captioning-Vi"
MSVD_REV = "aebe0f58168ce426ead23bb41c87dee3e6e1dd37"
SEED = 42


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _install_deps() -> None:
    pkgs = ["transformers>=4.49.0", "huggingface_hub>=0.27.0", "sentencepiece", "pillow", "opencv-python-headless", "pandas", "pyarrow"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def main() -> None:
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "nb05")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    _install_deps()
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoProcessor

    random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Downloading {MSVD_REPO}@{MSVD_REV[:12]}...", flush=True)
    ms_root = Path(snapshot_download(repo_id=MSVD_REPO, repo_type="dataset", revision=MSVD_REV))
    import pandas as pd

    df = pd.read_parquet(ms_root / "data" / "train.parquet")
    all_rows = [
        {"video": str(r["video"]), "captions": [str(x) for x in r["captions"]], "url": str(r.get("url") or r["video"])}
        for r in df.to_dict(orient="records")
    ]

    # Reproduce project's source-URL-grouped deterministic dev split (seed=42, int(0.15 * N) = 128 URLs -> 188 clips)
    urls = sorted({r.get("url", r["video"]) for r in all_rows})
    rng = random.Random(SEED)
    rng.shuffle(urls)
    n_dev_urls = int(0.15 * len(urls))
    dev_url_set = set(urls[:n_dev_urls])
    dev_rows = [r for r in all_rows if r.get("url", r["video"]) in dev_url_set]
    ms_ids = [r["video"] for r in dev_rows]
    validate_unique_ids(ms_ids, "ms_dev_ids")

    ms_queries = []
    for r in dev_rows:
        seen: set[str] = set()
        for raw in r.get("captions", []):
            for line in raw.splitlines():
                txt = " ".join(line.strip().split())
                if txt and txt.lower() not in seen:
                    seen.add(txt.lower())
                    ms_queries.append((f"{r['video']}::q{len(seen)}", r["video"], txt))
                    if len(seen) >= 5:
                        break
            if len(seen) >= 5:
                break
    ms_qids = [q[0] for q in ms_queries]
    ms_texts = [q[2] for q in ms_queries]
    ms_qrels = {q[0]: {q[1]} for q in ms_queries}
    print(f"MSVD-Vi dev subset: clips={len(ms_ids)} queries={len(ms_qids)}", flush=True)

    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=torch.float32).to(device)
    model.eval()

    # Encode Vietnamese queries once (shared across 4f/8f and mean/max ablations)
    normed_texts = [normalize_query_vi(t, lowercase=True) for t in ms_texts]
    t_chunks = []
    for i in range(0, len(normed_texts), 64):
        inp = processor(text=normed_texts[i : i + 64], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            feat = unwrap_feature_tensor(model.get_text_features(**inp)).float()
            feat = torch.nn.functional.normalize(feat, p=2, dim=-1)
            t_chunks.append(feat.cpu().numpy())
    txt_emb = np.concatenate(t_chunks, axis=0)

    # Phase 8: 4-frame vs 8-frame uniform x mean vs max pooling
    ablation_rows: list[dict[str, Any]] = []
    for num_frames in (4, 8):
        t0 = time.perf_counter()
        flat_frames = [im for cid in ms_ids for im in sample_uniform_frames(ms_root / cid, num_frames=num_frames)]
        v_chunks = []
        for i in range(0, len(flat_frames), 32):
            inp = processor(images=flat_frames[i : i + 32], return_tensors="pt").to(device)
            with torch.inference_mode():
                feat = unwrap_feature_tensor(model.get_image_features(**inp)).float()
                feat = torch.nn.functional.normalize(feat, p=2, dim=-1)
                v_chunks.append(feat.cpu().numpy())
        frame_emb = np.concatenate(v_chunks, axis=0).reshape(len(ms_ids), num_frames, -1)
        enc_s = round(time.perf_counter() - t0, 2)
        for pool_method in ("mean", "max"):
            clip_emb = np.stack([aggregate_frame_embeddings(frame_emb[i], method=pool_method) for i in range(len(ms_ids))])
            metrics, _ = evaluate_rankings(compute_similarity_matrix(txt_emb, clip_emb), ms_qids, ms_ids, ms_qrels)
            row = {"num_frames": num_frames, "pooling": pool_method, "encode_time_s": enc_s, **metrics}
            ablation_rows.append(row)
            print(f"[msvd_vi {num_frames}f {pool_method}] {metrics} enc_s={enc_s}", flush=True)

    # Real video batch smoke: multi-positive sigmoid loss + SIGROT + TemporalAttentionPool
    model.train()
    vid_ids_s = ms_ids[:4]
    vid_frames = [im for cid in vid_ids_s for im in sample_uniform_frames(ms_root / cid, num_frames=4)]
    inp_vf = processor(images=vid_frames, return_tensors="pt").to(device)
    inp_ts = processor(text=[normalize_query_vi(q[2], lowercase=True) for q in ms_queries[:4]], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)
    vf_emb = unwrap_feature_tensor(model.get_image_features(**inp_vf)).view(4, 4, -1)
    ts_emb = unwrap_feature_tensor(model.get_text_features(**inp_ts))
    pool = build_temporal_attention_pool(vf_emb.shape[-1]).to(device)
    clip_s = pool(vf_emb)
    mp_res = multi_positive_sigmoid_loss(clip_s, ts_emb, vid_ids_s, [q[1] for q in ms_queries[:4]], model.logit_scale, model.logit_bias)
    sigrot_res = sigrot_unbalanced_ot_loss(clip_s, ts_emb, clip_s.detach(), ts_emb.detach(), eps=0.05, reg_m=0.5, max_iter=50)
    loss = 0.1 * mp_res["loss"] + sigrot_res["loss"]
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite smoke loss: {loss.item()}")
    loss.backward()
    pool_gn = float(pool.score_proj.weight.grad.norm().item())
    if not math.isfinite(pool_gn):
        raise RuntimeError(f"Non-finite pool grad norm: {pool_gn}")

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    rp = out / "msvd_video_ablation_report.json"
    _write_json(
        rp,
        {
            "schema_version": 2,
            "kind": "g3_retrieval_msvd_video_ablation",
            "stage": stage,
            "run_id": run_id,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REV,
            "dataset_repo": MSVD_REPO,
            "dataset_revision": MSVD_REV,
            "clips": len(ms_ids),
            "queries": len(ms_qids),
            "ablations": ablation_rows,
            "smoke": {
                "multi_positive_loss": round(float(mp_res["loss"].item()), 5),
                "sigrot_loss": round(float(sigrot_res["loss"].item()), 5),
                "sigrot_transport_mass": round(sigrot_res["transport_mass"], 5),
                "pool_grad_norm": round(pool_gn, 6),
                "peak_vram_mb": peak_vram_mb,
            },
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
    )
    _write_json(
        out / "manifest.json",
        {
            "schema_version": 2,
            "kind": "g3_retrieval_msvd_video_ablation",
            "stage": stage,
            "run_id": run_id,
            "source_sha256": source_sha,
            "files": {"msvd_video_ablation_report.json": _sha256_file(rp)},
        },
    )
    (out / "SUCCESS").write_text(f"{run_id}\n", encoding="utf-8")
    print("MSVD-VI VIDEO ABLATION + SIGROT SMOKE COMPLETE", flush=True)


if __name__ == "__main__":
    main()
