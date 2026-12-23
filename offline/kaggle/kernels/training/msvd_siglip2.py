"""Unified configuration-driven MSVD-Vi SigLIP-2 LoRA trainer & pilot runner.

Replaces the previously duplicated `msvd_full_train.py` and `msvd_lora_pilot.py`.
Uses pinned google/siglip2-so400m-patch14-384 @ e8e487298228002f3d8a82e0cd5c8ea9c567f57f
and NTQAI/MSVD-Video-Captioning-Vi @ aebe0f58168ce426ead23bb41c87dee3e6e1dd37 with the
canonical source-URL-grouped split (seed=42, int(0.15 * 858) = 128 dev URLs -> 188 clips / 940 queries).
Frozen test split is never accessed.

Variants via env VMS_MSVD_VARIANT:
  - r2_full_mean (default): dual-tower LoRA + multi-positive sigmoid (4f mean), saves best adapter.
  - r3_sigrot:              adds SIGROT unbalanced OT loss using frozen base teacher.
  - r4_attn_pool:           adds learnable TemporalAttentionPool over 4 frames.
  - pilot_r1_vs_r2:         controlled comparison of R1 (text-only LoRA) vs R2 (dual-tower LoRA).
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
    extract_unique_captions,
    sha256_file,
    split_msvd_by_url_group,
    write_json,
)
from offline.training.retrieval_losses import multi_positive_sigmoid_loss, sigrot_unbalanced_ot_loss
from offline.training.temporal import build_temporal_attention_pool
from src.vietmedia.retrieval import (
    aggregate_frame_embeddings,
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
SUPPORTED_VARIANTS = ("r2_full_mean", "r3_sigrot", "r4_attn_pool", "pilot_r1_vs_r2")


def _install_deps() -> None:
    pkgs = [
        "transformers>=4.49.0",
        "peft>=0.14.0",
        "huggingface_hub>=0.27.0",
        "sentencepiece",
        "pillow",
        "opencv-python-headless",
        "pandas",
        "pyarrow",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_ratio: float = 0.05) -> float:
    warmup = max(1, int(round(total_steps * warmup_ratio)))
    if step <= warmup:
        return base_lr * (step / warmup)
    prog = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _build_lora_model(target_tower: str, device: str) -> tuple[Any, Any, int, int, int]:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel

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
        raise RuntimeError(f"No LoRA target modules matched for target_tower={target_tower!r}")
    model = get_peft_model(
        base,
        LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", target_modules=targets),
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return base, model, len(targets), trainable, total


def _eval_msvd(
    model: Any,
    processor: Any,
    device: str,
    dev_ids: list[str],
    dev_qids: list[str],
    dev_texts: list[str],
    dev_qrels: dict[str, set[str]],
    dev_frames: list[Any],
    attn_pool: Any | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    import torch

    model.eval()
    if attn_pool is not None:
        attn_pool.eval()

    normed = [normalize_query_vi(t, lowercase=True) for t in dev_texts]
    t_chunks = []
    for i in range(0, len(normed), 64):
        inp = processor(
            text=normed[i : i + 64], padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        ).to(device)
        with torch.inference_mode():
            feat = unwrap_feature_tensor(model.get_text_features(**inp)).float()
            t_chunks.append(torch.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
    txt_emb = np.concatenate(t_chunks, axis=0)

    v_chunks = []
    for i in range(0, len(dev_frames), 32):
        inp = processor(images=dev_frames[i : i + 32], return_tensors="pt").to(device)
        with torch.inference_mode():
            feat = unwrap_feature_tensor(model.get_image_features(**inp)).float()
            v_chunks.append(torch.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
    frame_emb = np.concatenate(v_chunks, axis=0).reshape(len(dev_ids), 4, -1)
    if attn_pool is not None:
        with torch.inference_mode():
            clip_emb = attn_pool(torch.from_numpy(frame_emb).to(device)).float().cpu().numpy()
    else:
        clip_emb = np.stack([aggregate_frame_embeddings(frame_emb[i], method="mean") for i in range(len(dev_ids))])

    sim = compute_similarity_matrix(txt_emb, clip_emb)
    metrics, _ = evaluate_rankings(sim, dev_qids, dev_ids, dev_qrels)
    return metrics, sim


def _train_variant(
    *,
    name: str,
    target_tower: str,
    base_lr: float,
    total_steps: int,
    steps_per_epoch: int,
    batch_clips: int,
    caps_per_clip: int,
    use_sigrot: bool,
    sigrot_weight: float,
    use_attn_pool: bool,
    save_best_dir: Path | None,
    sim_out_path: Path | None,
    eval_r0: bool,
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

    random.seed(SEED)
    torch.manual_seed(SEED)
    base, model, n_targets, trainable, total = _build_lora_model(target_tower, device)
    attn_pool = build_temporal_attention_pool(1152).to(device) if use_attn_pool else None

    params = [p for p in model.parameters() if p.requires_grad]
    if attn_pool is not None:
        params.extend(attn_pool.parameters())
        trainable = sum(p.numel() for p in params)
    print(f"[{name}] targets={n_targets} trainable={trainable}/{total} ({100 * trainable / total:.2f}%)", flush=True)

    r0_metrics: dict[str, Any] | None = None
    if eval_r0:
        with model.disable_adapter():
            r0_metrics, _ = _eval_msvd(model, processor, device, dev_ids, dev_qids, dev_texts, dev_qrels, dev_frames)
        print(f"[{name}] R0_DEV={r0_metrics}", flush=True)

    opt = torch.optim.AdamW(params, lr=base_lr, weight_decay=0.01)
    rng = random.Random(SEED)
    order: list[dict[str, Any]] = []
    best_r1 = -1.0
    best_metrics: dict[str, Any] = {}
    best_step = 0
    eval_history: list[dict[str, Any]] = []
    losses: list[float] = []

    t_train = time.perf_counter()
    for step in range(1, total_steps + 1):
        if len(order) < batch_clips:
            epoch_rows = list(train_rows)
            rng.shuffle(epoch_rows)
            order.extend(epoch_rows)
        chosen = order[:batch_clips]
        order = order[batch_clips:]

        lr_now = _cosine_lr(step, total_steps, base_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        v_ids = [r["video"] for r in chosen]
        frames = [im for r in chosen for im in sample_uniform_frames(ms_root / r["video"], num_frames=4)]
        t_ids: list[str] = []
        txts: list[str] = []
        first_txts: list[str] = []
        for r in chosen:
            caps = extract_unique_captions(r.get("captions", []), limit=caps_per_clip)
            first_txts.append(normalize_query_vi(caps[0], lowercase=True))
            for c in caps:
                t_ids.append(r["video"])
                txts.append(normalize_query_vi(c, lowercase=True))

        inp_v = processor(images=frames, return_tensors="pt").to(device)
        inp_t = processor(text=txts, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(
            device
        )

        model.train()
        if attn_pool is not None:
            attn_pool.train()

        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
            vf = unwrap_feature_tensor(model.get_image_features(**inp_v)).view(batch_clips, 4, -1)
            clip_v = attn_pool(vf) if attn_pool is not None else vf.mean(dim=1)
            t_emb = unwrap_feature_tensor(model.get_text_features(**inp_t))

        loss_sig = multi_positive_sigmoid_loss(
            clip_v, t_emb, v_ids, t_ids, model.base_model.model.logit_scale, model.base_model.model.logit_bias
        )["loss"]
        loss = loss_sig

        if use_sigrot:
            inp_t1 = processor(
                text=first_txts, padding="max_length", max_length=64, truncation=True, return_tensors="pt"
            ).to(device)
            with torch.inference_mode(), model.disable_adapter():
                tv = (
                    unwrap_feature_tensor(model.get_image_features(**inp_v))
                    .float()
                    .view(batch_clips, 4, -1)
                    .mean(dim=1)
                )
                tt = unwrap_feature_tensor(model.get_text_features(**inp_t1)).float()
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
                t1_emb = unwrap_feature_tensor(model.get_text_features(**inp_t1))
            loss = loss_sig + sigrot_weight * sigrot_unbalanced_ot_loss(clip_v, t1_emb, tv, tt)["loss"]

        if not torch.isfinite(loss):
            raise RuntimeError(f"[{name}] non-finite loss at step={step}: {loss.item()}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if not math.isfinite(gn):
            raise RuntimeError(f"[{name}] non-finite grad_norm at step={step}: {gn}")
        opt.step()
        losses.append(round(float(loss.item()), 5))

        if step % 20 == 0 or step == total_steps:
            print(
                f"[{name}] step={step}/{total_steps} lr={lr_now:.2e} loss={losses[-1]:.4f} "
                f"gn={gn:.3f} elapsed={time.perf_counter() - t_train:.1f}s",
                flush=True,
            )

        if step % steps_per_epoch == 0 or step == total_steps:
            ev_metrics, ev_sim = _eval_msvd(
                model, processor, device, dev_ids, dev_qids, dev_texts, dev_qrels, dev_frames, attn_pool=attn_pool
            )
            eval_history.append({"step": step, "metrics": ev_metrics})
            print(f"[{name}] EVAL step={step}: {ev_metrics}", flush=True)
            if ev_metrics["Recall@1"] > best_r1:
                best_r1 = float(ev_metrics["Recall@1"])
                best_metrics = ev_metrics
                best_step = step
                if save_best_dir is not None:
                    save_best_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(str(save_best_dir))
                    if attn_pool is not None:
                        torch.save(attn_pool.state_dict(), save_best_dir / "temporal_attn_pool.pt")
                if sim_out_path is not None:
                    np.save(sim_out_path, ev_sim.astype(np.float32))

    train_s = round(time.perf_counter() - t_train, 2)
    vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    del model, base, opt, attn_pool
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "name": name,
        "target_tower": target_tower,
        "lr": base_lr,
        "total_steps": total_steps,
        "batch_clips": batch_clips,
        "caps_per_clip": caps_per_clip,
        "sigrot_weight": sigrot_weight if use_sigrot else 0.0,
        "trainable_params": trainable,
        "r0_dev": r0_metrics,
        "best_step": best_step,
        "best_dev": best_metrics,
        "eval_history": eval_history,
        "train_s": train_s,
        "peak_vram_mb": vram_mb,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "losses": losses,
    }


def _write_manifest(out: Path, kind: str, stage: str, run_id: str, source_sha: str, extra_paths: list[Path]) -> None:
    files: dict[str, str] = {}
    for fp in extra_paths:
        if fp.is_file():
            files[fp.relative_to(out).as_posix()] = sha256_file(fp)
        elif fp.is_dir():
            for child in sorted(fp.rglob("*")):
                if child.is_file():
                    files[child.relative_to(out).as_posix()] = sha256_file(child)
    write_json(
        out / "manifest.json",
        {
            "schema_version": 2,
            "kind": kind,
            "stage": stage,
            "run_id": run_id,
            "source_sha256": source_sha,
            "files": files,
        },
    )
    (out / "SUCCESS").write_text(f"{run_id}\n", encoding="utf-8")


def main() -> None:
    t_start = time.perf_counter()
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "retrieval-ft")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)

    variant = os.environ.get("VMS_MSVD_VARIANT", "r2_full_mean").strip().lower()
    if variant not in SUPPORTED_VARIANTS:
        raise ValueError(f"Unsupported VMS_MSVD_VARIANT={variant!r}; expected one of {SUPPORTED_VARIANTS}")
    epochs = int(os.environ.get("VMS_MSVD_EPOCHS", "3"))
    max_steps_env = os.environ.get("VMS_FT_STEPS", "").strip()
    batch_clips = int(os.environ.get("VMS_BATCH_CLIPS", "8"))
    base_lr = float(os.environ.get("VMS_LR", "1e-4"))
    caps_per_clip = int(os.environ.get("VMS_CAPS_PER_CLIP", "4"))
    sigrot_weight = float(os.environ.get("VMS_SIGROT_WEIGHT", "0.5"))

    _install_deps()
    import pandas as pd
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ms_root = Path(snapshot_download(repo_id=MSVD_REPO, repo_type="dataset", revision=MSVD_REV))
    df = pd.read_parquet(ms_root / "data" / "train.parquet")
    all_rows = [
        {"video": str(r["video"]), "captions": [str(x) for x in r["captions"]], "url": str(r.get("url") or r["video"])}
        for r in df.to_dict(orient="records")
    ]
    train_rows, dev_rows, _ = split_msvd_by_url_group(all_rows, seed=SEED, dev_ratio=0.15, test_ratio=0.15)
    dev_ids = [r["video"] for r in dev_rows]
    validate_unique_ids(dev_ids, "ms_dev_ids")
    dev_queries = [
        (f"{r['video']}::q{idx}", r["video"], txt)
        for r in dev_rows
        for idx, txt in enumerate(extract_unique_captions(r.get("captions", []), limit=5), start=1)
    ]
    dev_qids = [q[0] for q in dev_queries]
    dev_texts = [q[2] for q in dev_queries]
    dev_qrels = {q[0]: {q[1]} for q in dev_queries}
    print(
        f"[{variant}] train_clips={len(train_rows)} dev_clips={len(dev_rows)} dev_queries={len(dev_qids)} (test untouched)",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    dev_frames = [im for r in dev_rows for im in sample_uniform_frames(ms_root / r["video"], num_frames=4)]
    steps_per_epoch = max(1, len(train_rows) // batch_clips)
    common = dict(
        batch_clips=batch_clips,
        train_rows=train_rows,
        ms_root=ms_root,
        dev_ids=dev_ids,
        dev_qids=dev_qids,
        dev_texts=dev_texts,
        dev_qrels=dev_qrels,
        dev_frames=dev_frames,
        processor=processor,
        device=device,
    )

    if variant == "pilot_r1_vs_r2":
        pilot_steps = int(max_steps_env) if max_steps_env else 60
        r1 = _train_variant(
            name="R1_text_lora",
            target_tower="text",
            base_lr=3e-5,
            total_steps=pilot_steps,
            steps_per_epoch=pilot_steps,
            caps_per_clip=2,
            use_sigrot=False,
            sigrot_weight=0.0,
            use_attn_pool=False,
            save_best_dir=None,
            sim_out_path=None,
            eval_r0=True,
            **common,
        )
        r2 = _train_variant(
            name="R2_dual_lora",
            target_tower="both",
            base_lr=1.5e-5,
            total_steps=pilot_steps,
            steps_per_epoch=pilot_steps,
            caps_per_clip=2,
            use_sigrot=False,
            sigrot_weight=0.0,
            use_attn_pool=False,
            save_best_dir=None,
            sim_out_path=None,
            eval_r0=False,
            **common,
        )
        rp = out / "msvd_lora_pilot_report.json"
        write_json(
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
                "r0_dev": r1["r0_dev"],
                "r1_text_lora": r1,
                "r2_dual_lora": r2,
                "python": platform.python_version(),
                "torch": torch.__version__,
                "elapsed_s": round(time.perf_counter() - t_start, 2),
            },
        )
        _write_manifest(out, "g3_retrieval_msvd_lora_pilot", stage, run_id, source_sha, [rp])
        return

    total_steps = int(max_steps_env) if max_steps_env else steps_per_epoch * epochs
    best_dir = out / "best_lora_adapter"
    sim_path = out / "best_dev_sim.npy"
    res = _train_variant(
        name=variant,
        target_tower="both",
        base_lr=base_lr,
        total_steps=total_steps,
        steps_per_epoch=steps_per_epoch,
        caps_per_clip=caps_per_clip,
        use_sigrot=(variant == "r3_sigrot"),
        sigrot_weight=sigrot_weight,
        use_attn_pool=(variant == "r4_attn_pool"),
        save_best_dir=best_dir,
        sim_out_path=sim_path,
        eval_r0=True,
        **common,
    )
    rp = out / "train_report.json"
    dev_ids_path = out / "dev_ids.json"
    write_json(dev_ids_path, {"dev_ids": dev_ids, "dev_qids": dev_qids})
    write_json(
        rp,
        {
            "schema_version": 2,
            "kind": "msvd_vi_siglip2_ft",
            "stage": stage,
            "run_id": run_id,
            "variant": variant,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REV,
            "dataset_repo": MSVD_REPO,
            "dataset_revision": MSVD_REV,
            "train_clips": len(train_rows),
            "dev_clips": len(dev_ids),
            "dev_queries": len(dev_qids),
            "epochs": epochs,
            **res,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "elapsed_s": round(time.perf_counter() - t_start, 2),
        },
    )
    _write_manifest(out, "msvd_vi_siglip2_ft", stage, run_id, source_sha, [rp, dev_ids_path, sim_path, best_dir])
    print(
        f"[{variant}] COMPLETE best_step={res['best_step']} best_dev={res['best_dev']} vram_mb={res['peak_vram_mb']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
