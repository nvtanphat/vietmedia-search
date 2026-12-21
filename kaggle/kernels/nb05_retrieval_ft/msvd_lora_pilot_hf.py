"""G3-Retrieval Phase 7/12 Pilot: R1 (Text-only LoRA) vs R2 (Dual-tower LoRA) on MSVD-Vi.

Downloads NTQAI/MSVD-Video-Captioning-Vi directly from HF at pinned revision
aebe0f58168ce426ead23bb41c87dee3e6e1dd37. Uses exact project source-URL-grouped split
(seed=42, 15% dev URLs; never touches frozen test). Uses shared core src.vietmedia.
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
    multi_positive_sigmoid_loss,
    normalize_query_vi,
    sample_uniform_frames,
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
    pkgs = ["transformers>=4.49.0", "peft>=0.14.0", "huggingface_hub>=0.27.0", "sentencepiece", "pillow", "opencv-python-headless", "pandas", "pyarrow"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)


def _eval_msvd(model: Any, processor: Any, device: str, ms_root: Path, dev_ids: list[str], dev_qids: list[str], dev_texts: list[str], dev_qrels: dict[str, set[str]], frame_cache: list[Any]) -> dict[str, Any]:
    import torch

    model.eval()
    normed = [normalize_query_vi(t, lowercase=True) for t in dev_texts]
    t_chunks = []
    for i in range(0, len(normed), 64):
        inp = processor(text=normed[i : i + 64], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            feat = unwrap_feature_tensor(model.get_text_features(**inp)).float()
            feat = torch.nn.functional.normalize(feat, p=2, dim=-1)
            t_chunks.append(feat.cpu().numpy())
    txt_emb = np.concatenate(t_chunks, axis=0)

    v_chunks = []
    for i in range(0, len(frame_cache), 32):
        inp = processor(images=frame_cache[i : i + 32], return_tensors="pt").to(device)
        with torch.inference_mode():
            feat = unwrap_feature_tensor(model.get_image_features(**inp)).float()
            feat = torch.nn.functional.normalize(feat, p=2, dim=-1)
            v_chunks.append(feat.cpu().numpy())
    frame_emb = np.concatenate(v_chunks, axis=0).reshape(len(dev_ids), 4, -1)
    clip_emb = np.stack([aggregate_frame_embeddings(frame_emb[i], method="mean") for i in range(len(dev_ids))])
    metrics, _ = evaluate_rankings(compute_similarity_matrix(txt_emb, clip_emb), dev_qids, dev_ids, dev_qrels)
    return metrics


def _extract_caps(row: dict[str, Any], limit: int = 5) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in row.get("captions", []):
        for line in raw.splitlines():
            txt = " ".join(line.strip().split())
            if txt and txt.lower() not in seen:
                seen.add(txt.lower())
                out.append(txt)
                if len(out) >= limit:
                    return out
    return out


def _run_variant(
    name: str,
    target_tower: str,
    lr: float,
    steps: int,
    train_rows: list[dict[str, Any]],
    ms_root: Path,
    dev_ids: list[str],
    dev_qids: list[str],
    dev_texts: list[str],
    dev_qrels: dict[str, set[str]],
    dev_frames: list[Any],
    processor: Any,
    device: str,
) -> dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel

    random.seed(SEED)
    torch.manual_seed(SEED)
    base = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=torch.float32).to(device)
    if hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable()
    proj_names = ("q_proj", "k_proj", "v_proj", "out_proj")
    targets = []
    for mod_name, _ in base.named_modules():
        if not any(mod_name.endswith(p) for p in proj_names):
            continue
        is_text = "text_model" in mod_name
        is_vis = "vision_model" in mod_name
        if (target_tower == "text" and is_text) or (target_tower == "both" and (is_text or is_vis)):
            targets.append(mod_name)
    if not targets:
        raise RuntimeError(f"No LoRA target modules matched for {target_tower}")

    model = get_peft_model(
        base,
        LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", target_modules=targets),
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[{name}] targets={len(targets)} trainable={trainable}/{total} ({100*trainable/total:.2f}%)", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    rng = random.Random(SEED)
    t0 = time.perf_counter()
    losses: list[float] = []
    model.train()
    batch_clips = 8
    for step in range(1, steps + 1):
        chosen = rng.sample(train_rows, batch_clips)
        v_ids = [r["video"] for r in chosen]
        frames = [im for r in chosen for im in sample_uniform_frames(ms_root / r["video"], num_frames=4)]
        t_ids: list[str] = []
        txts: list[str] = []
        for r in chosen:
            caps = _extract_caps(r, limit=2)
            for c in caps:
                t_ids.append(r["video"])
                txts.append(normalize_query_vi(c, lowercase=True))

        inp_v = processor(images=frames, return_tensors="pt").to(device)
        inp_t = processor(text=txts, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
            vf = unwrap_feature_tensor(model.get_image_features(**inp_v)).view(batch_clips, 4, -1)
            clip_v = vf.mean(dim=1)
            t_emb = unwrap_feature_tensor(model.get_text_features(**inp_t))
        res = multi_positive_sigmoid_loss(clip_v, t_emb, v_ids, t_ids, model.base_model.model.logit_scale, model.base_model.model.logit_bias)
        loss = res["loss"]
        if not torch.isfinite(loss):
            raise RuntimeError(f"[{name}] non-finite loss at step={step}: {loss.item()}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0))
        if not math.isfinite(gn):
            raise RuntimeError(f"[{name}] non-finite grad_norm at step={step}: {gn}")
        opt.step()
        losses.append(round(float(loss.item()), 5))
        if step % 15 == 0 or step == steps:
            print(f"[{name}] step={step}/{steps} loss={losses[-1]:.4f} gn={gn:.3f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    train_s = round(time.perf_counter() - t0, 2)
    metrics = _eval_msvd(model, processor, device, ms_root, dev_ids, dev_qids, dev_texts, dev_qrels, dev_frames)
    vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    print(f"[{name}] DEV={metrics} train_s={train_s} vram_mb={vram_mb}", flush=True)
    del model, base, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "name": name,
        "target_tower": target_tower,
        "lr": lr,
        "steps": steps,
        "trainable_params": trainable,
        "train_s": train_s,
        "peak_vram_mb": vram_mb,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "losses": losses,
        "metrics": metrics,
    }


def main() -> None:
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "nb05")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    steps = int(os.environ.get("VMS_FT_STEPS", "60"))

    _install_deps()
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ms_root = Path(snapshot_download(repo_id=MSVD_REPO, repo_type="dataset", revision=MSVD_REV))
    import pandas as pd

    df = pd.read_parquet(ms_root / "data" / "train.parquet")
    all_rows = [
        {"video": str(r["video"]), "captions": [str(x) for x in r["captions"]], "url": str(r.get("url") or r["video"])}
        for r in df.to_dict(orient="records")
    ]

    # Exact project source-URL-grouped split (seed=42: int(0.15 * N) = 128 URLs dev/test -> 188 dev clips)
    urls = sorted({r.get("url", r["video"]) for r in all_rows})
    rng = random.Random(SEED)
    rng.shuffle(urls)
    n_dev = int(0.15 * len(urls))
    n_test = int(0.15 * len(urls))
    dev_urls = set(urls[:n_dev])
    test_urls = set(urls[n_dev : n_dev + n_test])
    train_rows = [r for r in all_rows if r.get("url", r["video"]) not in (dev_urls | test_urls)]
    dev_rows = [r for r in all_rows if r.get("url", r["video"]) in dev_urls]

    dev_ids = [r["video"] for r in dev_rows]
    validate_unique_ids(dev_ids, "ms_dev_ids")
    dev_queries = []
    for r in dev_rows:
        for idx, txt in enumerate(_extract_caps(r, limit=5), start=1):
            dev_queries.append((f"{r['video']}::q{idx}", r["video"], txt))
    dev_qids = [q[0] for q in dev_queries]
    dev_texts = [q[2] for q in dev_queries]
    dev_qrels = {q[0]: {q[1]} for q in dev_queries}
    print(f"Split: train_clips={len(train_rows)} dev_clips={len(dev_rows)} dev_queries={len(dev_qids)} (test untouched)", flush=True)

    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    dev_frames = [im for cid in dev_ids for im in sample_uniform_frames(ms_root / cid, num_frames=4)]

    # R0 pretrained reference
    base_eval_model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=torch.float32).to(device)
    r0 = _eval_msvd(base_eval_model, processor, device, ms_root, dev_ids, dev_qids, dev_texts, dev_qrels, dev_frames)
    print(f"[R0_pretrained] DEV={r0}", flush=True)
    del base_eval_model
    torch.cuda.empty_cache()

    r1 = _run_variant("R1_text_lora", "text", 3e-5, steps, train_rows, ms_root, dev_ids, dev_qids, dev_texts, dev_qrels, dev_frames, processor, device)
    r2 = _run_variant("R2_dual_lora", "both", 1.5e-5, steps, train_rows, ms_root, dev_ids, dev_qids, dev_texts, dev_qrels, dev_frames, processor, device)

    rp = out / "msvd_lora_pilot_report.json"
    _write_json(
        rp,
        {
            "schema_version": 2,
            "kind": "g3_retrieval_msvd_lora_pilot",
            "stage": stage,
            "run_id": run_id,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REV,
            "dataset_repo": MSVD_REPO,
            "dataset_revision": MSVD_REV,
            "train_clips": len(train_rows),
            "dev_clips": len(dev_rows),
            "dev_queries": len(dev_qids),
            "r0_pretrained": r0,
            "r1_text_lora": r1,
            "r2_dual_lora": r2,
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
    )
    _write_json(
        out / "manifest.json",
        {
            "schema_version": 2,
            "kind": "g3_retrieval_msvd_lora_pilot",
            "stage": stage,
            "run_id": run_id,
            "source_sha256": source_sha,
            "files": {"msvd_lora_pilot_report.json": _sha256_file(rp)},
        },
    )
    (out / "SUCCESS").write_text(f"{run_id}\n", encoding="utf-8")
    print("MSVD-VI R1 vs R2 LORA PILOT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
