"""Shared MSVD-Vi SigLIP-2 LoRA training and evaluation helpers."""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation import compute_similarity_matrix, evaluate_rankings, extract_unique_captions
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
SEED = 42


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_ratio: float = 0.05) -> float:
    warmup = max(1, int(round(total_steps * warmup_ratio)))
    if step <= warmup:
        return base_lr * (step / warmup)
    prog = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def build_lora_model(target_tower: str, device: str) -> tuple[Any, Any, int, int, int]:
    """Load pinned SigLIP-2 and attach LoRA adapters to text or dual towers."""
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
        base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", target_modules=targets)
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return base, model, len(targets), trainable, total


def eval_msvd(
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
    """Evaluate current SigLIP-2 model (+ optional attention pool) on MSVD-Vi dev split."""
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


def _run_msvd_step(
    torch_mod: Any,
    model: Any,
    processor: Any,
    attn_pool: Any | None,
    chosen: list[dict[str, Any]],
    ms_root: Path,
    *,
    caps_per_clip: int,
    use_sigrot: bool,
    sigrot_weight: float,
    device: str,
) -> Any:
    batch_clips = len(chosen)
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
    inp_t = processor(text=txts, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)
    model.train()
    if attn_pool is not None:
        attn_pool.train()

    with torch_mod.amp.autocast(device_type="cuda", dtype=torch_mod.float16, enabled=(device == "cuda")):
        vf = unwrap_feature_tensor(model.get_image_features(**inp_v)).view(batch_clips, 4, -1)
        clip_v = attn_pool(vf) if attn_pool is not None else vf.mean(dim=1)
        t_emb = unwrap_feature_tensor(model.get_text_features(**inp_t))

    loss = multi_positive_sigmoid_loss(
        clip_v, t_emb, v_ids, t_ids, model.base_model.model.logit_scale, model.base_model.model.logit_bias
    )["loss"]
    if use_sigrot:
        inp_t1 = processor(
            text=first_txts, padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        ).to(device)
        with torch_mod.inference_mode(), model.disable_adapter():
            tv = unwrap_feature_tensor(model.get_image_features(**inp_v)).float().view(batch_clips, 4, -1).mean(dim=1)
            tt = unwrap_feature_tensor(model.get_text_features(**inp_t1)).float()
        with torch_mod.amp.autocast(device_type="cuda", dtype=torch_mod.float16, enabled=(device == "cuda")):
            t1_emb = unwrap_feature_tensor(model.get_text_features(**inp_t1))
        loss = loss + sigrot_weight * sigrot_unbalanced_ot_loss(clip_v, t1_emb, tv, tt)["loss"]
    return loss


def train_variant(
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
    """Train one MSVD-Vi SigLIP-2 LoRA variant and optionally save the best dev adapter."""
    import torch

    random.seed(SEED)
    torch.manual_seed(SEED)
    base, model, n_targets, trainable, total = build_lora_model(target_tower, device)
    attn_pool = build_temporal_attention_pool(1152).to(device) if use_attn_pool else None
    params = [p for p in model.parameters() if p.requires_grad]
    if attn_pool is not None:
        params.extend(attn_pool.parameters())
        trainable = sum(p.numel() for p in params)
    print(f"[{name}] targets={n_targets} trainable={trainable}/{total} ({100 * trainable / total:.2f}%)", flush=True)

    r0_metrics: dict[str, Any] | None = None
    if eval_r0:
        with model.disable_adapter():
            r0_metrics, _ = eval_msvd(model, processor, device, dev_ids, dev_qids, dev_texts, dev_qrels, dev_frames)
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
        chosen, order = order[:batch_clips], order[batch_clips:]
        lr_now = cosine_lr(step, total_steps, base_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        loss = _run_msvd_step(
            torch,
            model,
            processor,
            attn_pool,
            chosen,
            ms_root,
            caps_per_clip=caps_per_clip,
            use_sigrot=use_sigrot,
            sigrot_weight=sigrot_weight,
            device=device,
        )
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
            ev_metrics, ev_sim = eval_msvd(
                model, processor, device, dev_ids, dev_qids, dev_texts, dev_qrels, dev_frames, attn_pool=attn_pool
            )
            eval_history.append({"step": step, "metrics": ev_metrics})
            print(f"[{name}] EVAL step={step}: {ev_metrics}", flush=True)
            if ev_metrics["Recall@1"] > best_r1:
                best_r1, best_metrics, best_step = float(ev_metrics["Recall@1"]), ev_metrics, step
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
