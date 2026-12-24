"""Shared MSVD-Vi SigLIP-2 LoRA training and evaluation helpers."""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation import extract_unique_captions
from offline.training.msvd_eval import eval_msvd
from offline.training.retrieval_losses import multi_positive_sigmoid_loss, sigrot_unbalanced_ot_loss
from offline.training.temporal import build_temporal_attention_pool
from src.vietmedia.retrieval import normalize_query_vi, sample_uniform_frames, unwrap_feature_tensor

MODEL_ID = "google/siglip2-so400m-patch14-384"
MODEL_REV = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"
SEED = 42


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_ratio: float = 0.05) -> float:
    warmup = max(1, int(round(total_steps * warmup_ratio)))
    if step <= warmup:
        return base_lr * (step / warmup)
    prog = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _is_lora_target(mod_name: str, target_tower: str) -> bool:
    if not any(mod_name.endswith(p) for p in ("q_proj", "k_proj", "v_proj", "out_proj")):
        return False
    if target_tower == "text":
        return "text_model" in mod_name
    return target_tower == "both" and ("text_model" in mod_name or "vision_model" in mod_name)


def build_lora_model(target_tower: str, device: str) -> tuple[Any, Any, int, int, int]:
    """Load pinned SigLIP-2 and attach LoRA adapters to text or dual towers."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel

    base = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=torch.float32).to(device)
    if hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable()
    targets = [mod_name for mod_name, _ in base.named_modules() if _is_lora_target(mod_name, target_tower)]
    if not targets:
        raise RuntimeError(f"No LoRA target modules matched for target_tower={target_tower!r}")
    model = get_peft_model(
        base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", target_modules=targets)
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return base, model, len(targets), trainable, sum(p.numel() for p in model.parameters())


def _collect_msvd_batch(
    chosen: list[dict[str, Any]], ms_root: Path, caps_per_clip: int
) -> tuple[list[str], list[Any], list[str], list[str], list[str]]:
    v_ids = [r["video"] for r in chosen]
    frames = [im for r in chosen for im in sample_uniform_frames(ms_root / r["video"], num_frames=4)]
    t_ids, txts, first_txts = [], [], []
    for r in chosen:
        caps = extract_unique_captions(r.get("captions", []), limit=caps_per_clip)
        first_txts.append(normalize_query_vi(caps[0], lowercase=True))
        for c in caps:
            t_ids.append(r["video"])
            txts.append(normalize_query_vi(c, lowercase=True))
    return v_ids, frames, t_ids, txts, first_txts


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
    v_ids, frames, t_ids, txts, first_txts = _collect_msvd_batch(chosen, ms_root, caps_per_clip)
    inp_v = processor(images=frames, return_tensors="pt").to(device)
    inp_t = processor(text=txts, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)
    model.train()
    if attn_pool is not None:
        attn_pool.train()
    with torch_mod.amp.autocast(device_type="cuda", dtype=torch_mod.float16, enabled=(device == "cuda")):
        vf = unwrap_feature_tensor(model.get_image_features(**inp_v)).view(len(chosen), 4, -1)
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
            tv = unwrap_feature_tensor(model.get_image_features(**inp_v)).float().view(len(chosen), 4, -1).mean(dim=1)
            tt = unwrap_feature_tensor(model.get_text_features(**inp_t1)).float()
        with torch_mod.amp.autocast(device_type="cuda", dtype=torch_mod.float16, enabled=(device == "cuda")):
            t1_emb = unwrap_feature_tensor(model.get_text_features(**inp_t1))
        loss = loss + sigrot_weight * sigrot_unbalanced_ot_loss(clip_v, t1_emb, tv, tt)["loss"]
    return loss


def _save_best_msvd_ckpt(
    ev_metrics: dict[str, Any],
    ev_sim: np.ndarray,
    step: int,
    best_r1: float,
    model: Any,
    attn_pool: Any | None,
    save_best_dir: Path | None,
    sim_out_path: Path | None,
    torch_mod: Any,
) -> tuple[float, dict[str, Any] | None, int | None]:
    if ev_metrics["Recall@1"] <= best_r1:
        return best_r1, None, None
    if save_best_dir is not None:
        save_best_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(save_best_dir))
        if attn_pool is not None:
            torch_mod.save(attn_pool.state_dict(), save_best_dir / "temporal_attn_pool.pt")
    if sim_out_path is not None:
        np.save(sim_out_path, ev_sim.astype(np.float32))
    return float(ev_metrics["Recall@1"]), ev_metrics, step


def _step_msvd_optimizer(opt: Any, params: list[Any], loss: Any, torch_mod: Any, name: str, step: int) -> float:
    if not torch_mod.isfinite(loss):
        raise RuntimeError(f"[{name}] non-finite loss at step={step}: {loss.item()}")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = float(torch_mod.nn.utils.clip_grad_norm_(params, 1.0))
    if not math.isfinite(gn):
        raise RuntimeError(f"[{name}] non-finite grad_norm at step={step}: {gn}")
    opt.step()
    return gn


def _next_msvd_batch(
    order: list[dict[str, Any]], train_rows: list[dict[str, Any]], batch_clips: int, rng: random.Random
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(order) < batch_clips:
        epoch_rows = list(train_rows)
        rng.shuffle(epoch_rows)
        order.extend(epoch_rows)
    return order[:batch_clips], order[batch_clips:]


def _run_msvd_train_loop(
    cfg: dict[str, Any], dev_ctx: tuple[Any, ...], model_ctx: tuple[Any, ...], torch_mod: Any
) -> tuple[int, dict[str, Any], list[dict[str, Any]], list[float]]:
    dev_ids, dev_qids, dev_texts, dev_qrels, dev_frames = dev_ctx
    model, processor, attn_pool, opt, params, device = model_ctx
    rng, order, best_r1, best_metrics, best_step = random.Random(SEED), [], -1.0, {}, 0
    eval_history, losses = [], []
    for step in range(1, cfg["total_steps"] + 1):
        chosen, order = _next_msvd_batch(order, cfg["train_rows"], cfg["batch_clips"], rng)
        lr_now = cosine_lr(step, cfg["total_steps"], cfg["base_lr"])
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        loss = _run_msvd_step(
            torch_mod,
            model,
            processor,
            attn_pool,
            chosen,
            cfg["ms_root"],
            caps_per_clip=cfg["caps_per_clip"],
            use_sigrot=cfg["use_sigrot"],
            sigrot_weight=cfg["sigrot_weight"],
            device=device,
        )
        _step_msvd_optimizer(opt, params, loss, torch_mod, cfg["name"], step)
        losses.append(round(float(loss.item()), 5))
        if step % cfg["steps_per_epoch"] == 0 or step == cfg["total_steps"]:
            ev_m, ev_sim = eval_msvd(
                model, processor, device, dev_ids, dev_qids, dev_texts, dev_qrels, dev_frames, attn_pool=attn_pool
            )
            eval_history.append({"step": step, "metrics": ev_m})
            new_r1, new_m, new_st = _save_best_msvd_ckpt(
                ev_m, ev_sim, step, best_r1, model, attn_pool, cfg["save_best_dir"], cfg["sim_out_path"], torch_mod
            )
            if new_m is not None:
                best_r1, best_metrics, best_step = new_r1, new_m, int(new_st or step)
    return best_step, best_metrics, eval_history, losses


def _prepare_msvd_model_and_r0(
    name: str,
    target_tower: str,
    use_attn_pool: bool,
    eval_r0: bool,
    dev_ctx: tuple[Any, ...],
    processor: Any,
    device: str,
) -> tuple[Any, Any, list[Any], dict[str, Any] | None, int]:
    dev_ids, dev_qids, dev_texts, dev_qrels, dev_frames = dev_ctx
    _, model, n_targets, _, total = build_lora_model(target_tower, device)
    attn_pool = build_temporal_attention_pool(1152).to(device) if use_attn_pool else None
    params = [p for p in model.parameters() if p.requires_grad]
    if attn_pool is not None:
        params.extend(attn_pool.parameters())
    trainable = sum(p.numel() for p in params)
    print(f"[{name}] targets={n_targets} trainable={trainable}/{total} ({100 * trainable / total:.2f}%)", flush=True)
    r0_metrics = None
    if eval_r0:
        with model.disable_adapter():
            r0_metrics, _ = eval_msvd(model, processor, device, dev_ids, dev_qids, dev_texts, dev_qrels, dev_frames)
    return model, attn_pool, params, r0_metrics, trainable


def train_variant(**kw: Any) -> dict[str, Any]:
    """Train one MSVD-Vi SigLIP-2 LoRA variant and optionally save the best dev adapter."""
    import torch

    random.seed(SEED)
    torch.manual_seed(SEED)
    dev_ctx = (kw["dev_ids"], kw["dev_qids"], kw["dev_texts"], kw["dev_qrels"], kw["dev_frames"])
    model, attn_pool, params, r0_metrics, trainable = _prepare_msvd_model_and_r0(
        kw["name"], kw["target_tower"], kw["use_attn_pool"], kw["eval_r0"], dev_ctx, kw["processor"], kw["device"]
    )
    opt, t_train = torch.optim.AdamW(params, lr=kw["base_lr"], weight_decay=0.01), time.perf_counter()
    best_step, best_metrics, eval_history, losses = _run_msvd_train_loop(
        kw, dev_ctx, (model, kw["processor"], attn_pool, opt, params, kw["device"]), torch
    )
    vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "name": kw["name"],
        "target_tower": kw["target_tower"],
        "lr": kw["base_lr"],
        "total_steps": kw["total_steps"],
        "batch_clips": kw["batch_clips"],
        "caps_per_clip": kw["caps_per_clip"],
        "sigrot_weight": kw["sigrot_weight"] if kw["use_sigrot"] else 0.0,
        "trainable_params": trainable,
        "r0_dev": r0_metrics,
        "best_step": best_step,
        "best_dev": best_metrics,
        "eval_history": eval_history,
        "train_s": round(time.perf_counter() - t_train, 2),
        "peak_vram_mb": vram_mb,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "losses": losses,
    }
