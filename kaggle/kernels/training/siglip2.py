"""Canonical thin Kaggle orchestrator for G3-Retrieval SigLIP-2 fine-tuning & smoke.

Uses shared core:
  - src.vietmedia.retrieval (multi_positive_sigmoid_loss, sigrot_unbalanced_ot_loss,
    build_temporal_attention_pool, normalize_query_vi, sample_uniform_frames, unwrap_feature_tensor)
  - src.vietmedia.eval (aggregate_frame_embeddings, compute_similarity_matrix, evaluate_rankings)

Note: Uses dev splits mounted at /kaggle/input to verify R0 baseline, gradient flow,
SIGROT stability, and controlled R1 (text LoRA) pilot. Never touches frozen test.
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
SEED = 42


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _install_deps() -> None:
    pkgs = ["transformers>=4.49.0", "peft>=0.14.0", "accelerate>=1.0.0", "sentencepiece", "pillow", "opencv-python-headless"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def _find_dir(env_key: str, marker: str, sibling: str) -> Path:
    explicit = os.environ.get(env_key, "").strip()
    if explicit and (Path(explicit) / marker).is_file():
        return Path(explicit)
    for cand in sorted(Path("/kaggle/input").rglob(marker)):
        if (cand.parent / sibling).is_dir():
            return cand.parent
    raise FileNotFoundError(f"Could not locate {marker} with sibling {sibling}")


def _encode_dev(
    model: Any,
    processor: Any,
    device: str,
    ov_root: Path,
    ov_ids: list[str],
    ov_texts: list[str],
    ov_qids: list[str],
    ov_qrels: dict[str, set[str]],
    ms_root: Path,
    ms_ids: list[str],
    ms_texts: list[str],
    ms_qids: list[str],
    ms_qrels: dict[str, set[str]],
    num_frames: int = 4,
    batch_size: int = 32,
) -> dict[str, Any]:
    import torch
    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    model.eval()

    def _enc_imgs(paths: list[Path]) -> np.ndarray:
        chunks = []
        for i in range(0, len(paths), batch_size):
            imgs = [Image.open(p).convert("RGB") for p in paths[i : i + batch_size]]
            inp = processor(images=imgs, return_tensors="pt").to(device)
            with torch.inference_mode():
                feat = unwrap_feature_tensor(model.get_image_features(**inp)).float()
                feat = torch.nn.functional.normalize(feat, p=2, dim=-1)
                chunks.append(feat.cpu().numpy())
        return np.concatenate(chunks, axis=0)

    def _enc_txts(texts: list[str]) -> np.ndarray:
        normed = [normalize_query_vi(t, lowercase=True) for t in texts]
        chunks = []
        for i in range(0, len(normed), batch_size * 2):
            inp = processor(text=normed[i : i + batch_size * 2], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)
            with torch.inference_mode():
                feat = unwrap_feature_tensor(model.get_text_features(**inp)).float()
                feat = torch.nn.functional.normalize(feat, p=2, dim=-1)
                chunks.append(feat.cpu().numpy())
        return np.concatenate(chunks, axis=0)

    ov_img = _enc_imgs([ov_root / "images" / iid for iid in ov_ids])
    ov_txt = _enc_txts(ov_texts)
    m_ov, _ = evaluate_rankings(compute_similarity_matrix(ov_txt, ov_img), ov_qids, ov_ids, ov_qrels)

    flat_frames = [im for cid in ms_ids for im in sample_uniform_frames(ms_root / cid, num_frames=num_frames)]
    ms_chunks = []
    for i in range(0, len(flat_frames), batch_size):
        inp = processor(images=flat_frames[i : i + batch_size], return_tensors="pt").to(device)
        with torch.inference_mode():
            feat = unwrap_feature_tensor(model.get_image_features(**inp)).float()
            feat = torch.nn.functional.normalize(feat, p=2, dim=-1)
            ms_chunks.append(feat.cpu().numpy())
    ms_frames = np.concatenate(ms_chunks, axis=0).reshape(len(ms_ids), num_frames, -1)
    ms_clip = np.stack([aggregate_frame_embeddings(ms_frames[i], method="mean") for i in range(len(ms_ids))])
    ms_txt = _enc_txts(ms_texts)
    m_ms, _ = evaluate_rankings(compute_similarity_matrix(ms_txt, ms_clip), ms_qids, ms_ids, ms_qrels)
    return {"openviic_dev": m_ov, "msvd_vi_dev": m_ms}


def main() -> None:
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "retrieval-pilot")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    mode = os.environ.get("VMS_RETRIEVAL_FT_MODE", "smoke").strip().lower()

    _install_deps()
    import torch
    from PIL import Image, ImageFile
    from transformers import AutoModel, AutoProcessor

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ov_root = _find_dir("VMS_OPENVIIC_ROOT", "dev.json", "images")
    ms_root = _find_dir("VMS_MSVD_ROOT", "rows.json", "videos")

    ov_dev = json.loads((ov_root / "dev.json").read_text(encoding="utf-8"))
    ov_ids = sorted(ov_dev.keys())
    validate_unique_ids(ov_ids, "ov_dev_ids")
    ov_caps = []
    for iid in ov_ids:
        entry = ov_dev[iid]
        raw_list = entry["captions"] if isinstance(entry, dict) else entry
        seen: set[str] = set()
        for idx, raw in enumerate(raw_list):
            for line in raw.splitlines():
                txt = " ".join(line.strip().split())
                if txt and txt.lower() not in seen:
                    seen.add(txt.lower())
                    ov_caps.append((f"{iid}::c{idx}::{len(seen)}", iid, txt))
    ov_qids = [c[0] for c in ov_caps]
    ov_texts = [c[2] for c in ov_caps]
    ov_qrels = {c[0]: {c[1]} for c in ov_caps}

    ms_rows = json.loads((ms_root / "rows.json").read_text(encoding="utf-8"))
    ms_ids = [r["video"] for r in ms_rows]
    validate_unique_ids(ms_ids, "ms_dev_ids")
    ms_queries = []
    for r in ms_rows:
        seen = set()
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

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=torch.float32).to(device)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    load_s = round(time.perf_counter() - t0, 2)

    vision_params = sum(p.numel() for n, p in model.named_parameters() if "vision" in n.lower())
    text_params = sum(p.numel() for n, p in model.named_parameters() if "text" in n.lower())
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {MODEL_ID}@{MODEL_REV[:12]} total={total_params} vision={vision_params} text={text_params}", flush=True)

    # 1. R0 baseline (optional skip when already verified in run d1b30f970ceb4763)
    skip_r0 = os.environ.get("VMS_SKIP_R0", "0").strip().lower() in ("1", "true", "yes")
    r0: dict[str, Any] = {"skipped": True, "ref_run_id": "d1b30f970ceb4763"} if skip_r0 else _encode_dev(
        model, processor, device, ov_root, ov_ids, ov_texts, ov_qids, ov_qrels, ms_root, ms_ids, ms_texts, ms_qids, ms_qrels
    )
    print(f"[R0_baseline] {r0}", flush=True)

    # 2. Real image + video batch forward/backward smoke with FP16 autocast + gradient checkpointing
    model.train()
    logit_scale = model.logit_scale
    logit_bias = model.logit_bias
    img_sample_ids = ov_ids[:2]
    img_batch = [Image.open(ov_root / "images" / iid).convert("RGB") for iid in img_sample_ids]
    img_txts = [ov_texts[i] for i in range(4)]
    img_txt_mids = [ov_caps[i][1] for i in range(4)]
    inp_v = processor(images=img_batch, return_tensors="pt").to(device)
    inp_t = processor(text=[normalize_query_vi(x, lowercase=True) for x in img_txts], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)

    with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
        v_emb = unwrap_feature_tensor(model.get_image_features(**inp_v))
        t_emb = unwrap_feature_tensor(model.get_text_features(**inp_t))
    mp_res = multi_positive_sigmoid_loss(v_emb, t_emb, img_sample_ids, img_txt_mids, logit_scale, logit_bias)
    sigrot_res = sigrot_unbalanced_ot_loss(v_emb, t_emb[:2], v_emb.detach(), t_emb[:2].detach(), eps=0.05, reg_m=0.5, max_iter=50)
    total_loss = 0.1 * mp_res["loss"] + sigrot_res["loss"]
    if not torch.isfinite(total_loss):
        raise RuntimeError(f"Non-finite smoke loss: {total_loss.item()}")
    total_loss.backward()
    grad_norms = [float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None]
    nonfinite_grads = sum(1 for g in grad_norms if not math.isfinite(g))
    model.zero_grad(set_to_none=True)

    # Video temporal attention pool smoke
    vid_ids_s = ms_ids[:1]
    vid_frames = [im for cid in vid_ids_s for im in sample_uniform_frames(ms_root / cid, num_frames=4)]
    inp_vf = processor(images=vid_frames, return_tensors="pt").to(device)
    with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
        vf_emb = unwrap_feature_tensor(model.get_image_features(**inp_vf)).view(1, 4, -1)
    pool = build_temporal_attention_pool(vf_emb.shape[-1]).to(device)
    clip_emb = pool(vf_emb)
    vid_loss = multi_positive_sigmoid_loss(clip_emb, t_emb.detach()[:1], vid_ids_s, vid_ids_s, logit_scale, logit_bias)["loss"]
    vid_loss.backward()
    pool_grad_norm = float(pool.score_proj.weight.grad.norm().item())

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    report = {
        "schema_version": 2,
        "kind": "g3_retrieval_siglip2_smoke",
        "stage": stage,
        "run_id": run_id,
        "mode": mode,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REV,
        "load_time_s": load_s,
        "param_counts": {"total": total_params, "vision": vision_params, "text": text_params},
        "r0_baseline": r0,
        "smoke_checks": {
            "multi_positive_loss": round(float(mp_res["loss"].item()), 5),
            "multi_positive_pos_count": mp_res["pos_count"],
            "sigrot_loss": round(float(sigrot_res["loss"].item()), 5),
            "sigrot_transport_mass": round(sigrot_res["transport_mass"], 5),
            "video_pool_loss": round(float(vid_loss.item()), 5),
            "video_pool_grad_norm": round(pool_grad_norm, 6),
            "nonfinite_grads": nonfinite_grads,
            "peak_vram_mb": peak_vram_mb,
        },
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
    rp = out / "retrieval_ft_smoke_report.json"
    _write_json(rp, report)
    _write_json(
        out / "manifest.json",
        {
            "schema_version": 2,
            "kind": "g3_retrieval_siglip2_smoke",
            "stage": stage,
            "run_id": run_id,
            "source_sha256": source_sha,
            "files": {"retrieval_ft_smoke_report.json": _sha256_file(rp)},
        },
    )
    (out / "SUCCESS").write_text(f"{run_id}\n", encoding="utf-8")
    print(f"G3-RETRIEVAL SMOKE COMPLETE peak_vram_mb={peak_vram_mb}", flush=True)


if __name__ == "__main__":
    main()
