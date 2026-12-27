"""Canonical joint OpenViIC + MSVD-Vi SigLIP-2 Dual-LoRA trainer for fair pilot/full runs."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from offline.evaluation.retrieval_eval import extract_unique_captions, load_openviic_split
from offline.training.joint.data_eval import eval_openviic_split, load_openviic_train_items
from offline.training.msvd_eval import eval_msvd
from offline.training.msvd_runner import MODEL_ID, MODEL_REV, SEED, build_lora_model, cosine_lr
from offline.training.retrieval_losses import multi_positive_sigmoid_loss
from src.vietmedia.retrieval import normalize_query_vi, sample_uniform_frames, unwrap_feature_tensor

__all__ = [
    "JointTrainConfig",
    "eval_openviic_split",
    "load_joint_model",
    "load_openviic_train_items",
    "run_joint_variant",
]


@dataclass(frozen=True)
class JointTrainConfig:
    """Configuration for one joint image-video SigLIP-2 LoRA run."""

    name: str
    mode: str  # "warm_text" | "warm_dual" | "fresh_dual"
    lr: float = 5e-5
    total_steps: int = 200
    eval_every: int = 100
    img_batch_size: int = 16
    img_caps_per_item: int = 2
    vid_batch_clips: int = 4
    vid_caps_per_clip: int = 2
    video_loss_weight: float = 0.5
    max_length: int = 64
    seed: int = SEED


def _set_trainable_tower(model: Any, target_tower: str) -> list[Any]:
    for name, param in model.named_parameters():
        if "lora_" not in name:
            param.requires_grad = False
        elif target_tower == "text":
            param.requires_grad = "text_model" in name
        else:
            param.requires_grad = "text_model" in name or "vision_model" in name
    return [p for p in model.parameters() if p.requires_grad]


def load_joint_model(mode: str, device: str, warmstart_dir: Path | None = None) -> tuple[Any, Any, list[Any]]:
    """Build fresh or warm-started SigLIP-2 LoRA model with exact tower trainability."""
    import torch
    from peft import PeftModel
    from transformers import AutoModel, AutoProcessor

    proc = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    if mode == "fresh_dual":
        _base, model, _nt, _tr, _tot = build_lora_model("both", device)
        return proc, model, _set_trainable_tower(model, "both")
    if warmstart_dir is None or not (warmstart_dir / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Mode {mode!r} requires valid warmstart adapter dir, got {warmstart_dir}")
    base = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=torch.float32).to(device)
    if hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable()
    model = PeftModel.from_pretrained(base, str(warmstart_dir), is_trainable=True)
    return proc, model, _set_trainable_tower(model, "text" if mode == "warm_text" else "both")


def _sample_epoch_chunk(rows: list[Any], order: list[Any], k: int, rng: random.Random) -> tuple[list[Any], list[Any]]:
    while len(order) < k:
        buf = list(rows)
        rng.shuffle(buf)
        order.extend(buf)
    return order[:k], order[k:]


def _forward_sigmoid_branch(
    torch_mod: Any,
    model: Any,
    proc: Any,
    images: list[Any],
    img_ids: list[str],
    texts: list[str],
    txt_ids: list[str],
    device: str,
    max_length: int,
    frames_per_doc: int = 1,
) -> Any:
    inp_v = proc(images=images, return_tensors="pt").to(device)
    inp_t = proc(text=texts, padding="max_length", max_length=max_length, truncation=True, return_tensors="pt").to(
        device
    )
    with torch_mod.amp.autocast(device_type="cuda", dtype=torch_mod.float16, enabled=(device == "cuda")):
        vf = unwrap_feature_tensor(model.get_image_features(**inp_v))
        doc_v = vf.view(len(img_ids), frames_per_doc, -1).mean(dim=1) if frames_per_doc > 1 else vf
        tf = unwrap_feature_tensor(model.get_text_features(**inp_t))
    base_m = model.base_model.model
    return multi_positive_sigmoid_loss(doc_v, tf, img_ids, txt_ids, base_m.logit_scale, base_m.logit_bias)["loss"]


def _joint_step_loss(
    torch_mod: Any,
    model: Any,
    proc: Any,
    img_batch: list[tuple[str, Path, list[str]]],
    vid_batch: list[dict[str, Any]],
    ms_root: Path,
    cfg: JointTrainConfig,
    rng: random.Random,
    device: str,
) -> tuple[float, float]:
    from PIL import Image

    i_imgs = [Image.open(p).convert("RGB") for _iid, p, _cs in img_batch]
    i_ids = [iid for iid, _p, _cs in img_batch]
    i_txts, i_tids = [], []
    for iid, _p, caps in img_batch:
        for c in rng.sample(caps, k=min(len(caps), cfg.img_caps_per_item)):
            i_txts.append(normalize_query_vi(c, lowercase=True))
            i_tids.append(iid)
    l_img = _forward_sigmoid_branch(torch_mod, model, proc, i_imgs, i_ids, i_txts, i_tids, device, cfg.max_length)
    (l_img * (1.0 - cfg.video_loss_weight)).backward()
    v_ids = [str(r["video"]) for r in vid_batch]
    v_frames = [im for r in vid_batch for im in sample_uniform_frames(ms_root / r["video"], num_frames=4)]
    v_txts, v_tids = [], []
    for r in vid_batch:
        caps = extract_unique_captions(r.get("captions", []), limit=max(8, cfg.vid_caps_per_clip))
        for c in rng.sample(caps, k=min(len(caps), cfg.vid_caps_per_clip)):
            v_txts.append(normalize_query_vi(c, lowercase=True))
            v_tids.append(str(r["video"]))
    l_vid = _forward_sigmoid_branch(torch_mod, model, proc, v_frames, v_ids, v_txts, v_tids, device, cfg.max_length, 4)
    (l_vid * cfg.video_loss_weight).backward()
    return float(l_img.detach().item()), float(l_vid.detach().item())


def _joint_score(ov_m: dict[str, Any], ms_m: dict[str, Any], ms_floor: float) -> float:
    return float(ov_m["Recall@1"]) + 0.5 * float(ms_m["Recall@1"]) - (0.0 if ms_m["Recall@1"] >= ms_floor else 0.5)


def _eval_and_save_best(
    model: Any,
    proc: Any,
    device: str,
    ov_ctx: tuple[Any, ...],
    ms_ctx: tuple[Any, ...],
    ms_floor: float,
    save_dir: Path,
    best: tuple[float, int, dict[str, Any], dict[str, Any]],
    step: int,
    losses: tuple[float, float],
    torch_mod: Any,
) -> tuple[tuple[float, int, dict[str, Any], dict[str, Any]], dict[str, Any]]:
    ov_m, _ = eval_openviic_split(model, proc, device, *ov_ctx, torch_mod)
    ms_m, _ = eval_msvd(model, proc, device, *ms_ctx)
    sc = _joint_score(ov_m, ms_m, ms_floor)
    print(
        f"step={step} l_i={losses[0]:.3f} l_v={losses[1]:.3f} ov_R1={ov_m['Recall@1']:.4f} ms_R1={ms_m['Recall@1']:.4f}",
        flush=True,
    )
    entry = {"step": step, "l_img": round(losses[0], 4), "l_vid": round(losses[1], 4), "ov_dev": ov_m, "ms_dev": ms_m}
    if sc > best[0]:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(save_dir))
        return (sc, step, ov_m, ms_m), entry
    return best, entry


def _run_joint_loop(
    cfg: JointTrainConfig,
    model: Any,
    proc: Any,
    opt: Any,
    params: list[Any],
    ov_train: list[tuple[str, Path, list[str]]],
    ov_ctx: tuple[Any, ...],
    ms_train: list[dict[str, Any]],
    ms_root: Path,
    ms_ctx: tuple[Any, ...],
    ms_floor: float,
    save_dir: Path,
    device: str,
    torch_mod: Any,
) -> tuple[tuple[float, int, dict[str, Any], dict[str, Any]], list[dict[str, Any]]]:
    rng, ov_ord, ms_ord = random.Random(cfg.seed), [], []
    best: tuple[float, int, dict[str, Any], dict[str, Any]] = (-1e9, 0, {}, {})
    hist: list[dict[str, Any]] = []
    for step in range(1, cfg.total_steps + 1):
        model.train()
        for pg in opt.param_groups:
            pg["lr"] = cosine_lr(step, cfg.total_steps, cfg.lr)
        opt.zero_grad(set_to_none=True)
        ib, ov_ord = _sample_epoch_chunk(ov_train, ov_ord, cfg.img_batch_size, rng)
        vb, ms_ord = _sample_epoch_chunk(ms_train, ms_ord, cfg.vid_batch_clips, rng)
        l_i, l_v = _joint_step_loss(torch_mod, model, proc, ib, vb, ms_root, cfg, rng, device)
        gn = float(torch_mod.nn.utils.clip_grad_norm_(params, 1.0))
        if not (math.isfinite(l_i) and math.isfinite(l_v) and math.isfinite(gn)):
            raise RuntimeError(f"[{cfg.name}] non-finite step={step}: l_i={l_i} l_v={l_v} gn={gn}")
        opt.step()
        if step % cfg.eval_every == 0 or step == cfg.total_steps:
            best, entry = _eval_and_save_best(
                model, proc, device, ov_ctx, ms_ctx, ms_floor, save_dir, best, step, (l_i, l_v), torch_mod
            )
            hist.append(entry)
    return best, hist


def _pack_joint_result(
    cfg: JointTrainConfig,
    best: tuple[float, int, dict[str, Any], dict[str, Any]],
    hist: list[dict[str, Any]],
    t0: float,
    torch_mod: Any,
) -> dict[str, Any]:
    vram = round(torch_mod.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch_mod.cuda.is_available() else 0.0
    return {
        "name": cfg.name,
        "mode": cfg.mode,
        "lr": cfg.lr,
        "total_steps": cfg.total_steps,
        "best_step": best[1],
        "best_score": round(best[0], 6),
        "best_ov_dev": best[2],
        "best_ms_dev": best[3],
        "history": hist,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": vram,
    }


def run_joint_variant(cfg: JointTrainConfig, **kw: Any) -> dict[str, Any]:
    """Train one joint OpenViIC+MSVD-Vi SigLIP-2 LoRA variant and persist best dev adapter."""
    import torch

    dev = str(kw.get("device", "cuda"))
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    proc, model, params = load_joint_model(cfg.mode, dev, kw.get("warmstart_dir"))
    ov_ids, ov_paths, ov_qids, ov_qtexts, ov_qrels, _ = load_openviic_split(
        kw["ov_dev_root"][0], kw["ov_dev_root"][1], require_existing_images=True
    )
    opt, t0 = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.01), time.perf_counter()
    best, hist = _run_joint_loop(
        cfg,
        model,
        proc,
        opt,
        params,
        kw["ov_train"],
        (ov_ids, ov_paths, ov_qids, ov_qtexts, ov_qrels),
        kw["ms_train"],
        kw["ms_root"],
        kw["ms_dev_ctx"],
        float(kw.get("ms_r1_floor", 0.6339)),
        kw["save_dir"],
        dev,
        torch,
    )
    return _pack_joint_result(cfg, best, hist, t0, torch)
