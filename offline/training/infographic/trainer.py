"""Text-tower LoRA training loop for SigLIP-2 infographic retrieval fine-tuning."""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.vietmedia.config import canonical_json_sha256
from src.vietmedia.retrieval import unwrap_feature_tensor

from ..retrieval_losses import multi_positive_sigmoid_loss
from .checkpoint import restore_lora_ckpt, save_lora_ckpt, snapshot_vision_fingerprint
from .data import InfographicAnchor
from .runner_io import finalize_infographic_training


@dataclass(frozen=True)
class InfoTrainConfig:
    mode: str  # "smoke" | "train_e1" | "train_e2"
    lr: float = 2e-5
    epochs: int = 1
    b_info: int = 24
    b_msvd: int = 16
    grad_accum: int = 2
    replay_w: float = 0.5
    use_hard_negs: bool = False
    balance_pn: bool = False
    seed: int = 42
    max_candidates: int = 128
    num_random_negs: int = 24
    num_sem_per_anchor: int = 2
    num_lex_per_anchor: int = 1

    def config_hash(self, base_adapter_sha256: str) -> str:
        return canonical_json_sha256({**asdict(self), "base_adapter_sha256": base_adapter_sha256})


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_ratio: float = 0.05) -> float:
    warmup = max(1, int(round(total_steps * warmup_ratio)))
    if step <= warmup:
        return base_lr * (step / warmup)
    prog = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _verify_frozen_vision_and_params(model: Any) -> tuple[dict[str, float], int, list[Any]]:
    vis_fp = snapshot_vision_fingerprint(model)
    n_vis_grad = n_txt_grad = 0
    trainable: list[Any] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        trainable.append(p)
        n_vis_grad += int("vision_model" in name)
        n_txt_grad += int("text_model" in name)
    if n_vis_grad != 0:
        raise RuntimeError(f"Expected 0 trainable vision params, got {n_vis_grad}")
    if n_txt_grad == 0:
        raise RuntimeError("Expected trainable text-tower LoRA params")
    return vis_fp, sum(p.numel() for p in trainable), trainable


def _compute_msvd_replay_loss(
    model: Any,
    processor: Any,
    ms_batch: list[tuple[str, str]],
    ms_tr_id_to_idx: dict[str, int],
    ms_tr_tensor: Any,
    ls: Any,
    lb: Any,
    device: str,
    torch_mod: Any,
) -> dict[str, Any]:
    ms_vids = list(dict.fromkeys(v for v, _ in ms_batch))
    mv_idx = torch_mod.tensor([ms_tr_id_to_idx[v] for v in ms_vids], dtype=torch_mod.long, device=device)
    inp_mt = processor(
        text=[q for _, q in ms_batch], padding="max_length", max_length=64, truncation=True, return_tensors="pt"
    ).to(device)
    with torch_mod.amp.autocast(device_type="cuda", dtype=torch_mod.float16, enabled=(device == "cuda")):
        t_ms = unwrap_feature_tensor(model.get_text_features(**inp_mt))
    return multi_positive_sigmoid_loss(ms_tr_tensor[mv_idx], t_ms, ms_vids, [v for v, _ in ms_batch], ls, lb)


from .trainer_loop import assemble_loop_ctx, run_infographic_loop


def _step_infographic_opt(
    opt: Any,
    trainable_params: list[Any],
    cfg: InfoTrainConfig,
    opt_step: int,
    total_opt_steps: int,
    grad_norms: list[float],
    torch_mod: Any,
) -> int:
    opt_step += 1
    lr_now = cosine_lr(opt_step, total_opt_steps, cfg.lr)
    for pg in opt.param_groups:
        pg["lr"] = lr_now
    gn = float(torch_mod.nn.utils.clip_grad_norm_(trainable_params, 1.0))
    if not math.isfinite(gn):
        raise RuntimeError(f"[{cfg.mode}] Non-finite grad_norm at opt_step={opt_step}: {gn}")
    grad_norms.append(round(gn, 4))
    opt.step()
    opt.zero_grad(set_to_none=True)
    return opt_step


def _eval_and_save_best(
    model: Any,
    processor: Any,
    on_eval: Callable[[Any, Any], dict[str, Any]],
    e0_dev: dict[str, Any],
    best_score: float,
    best_dir: Path,
    eval_history: list[dict[str, Any]],
    micro: int,
    opt_step: int,
    mode: str,
) -> float:
    ev = on_eval(model, processor)
    eval_history.append({"micro_step": micro, "opt_step": opt_step, "dev": ev})
    print(f"[{mode}] EVAL micro={micro}: {json.dumps(ev)}", flush=True)
    vi_r5 = ev["viinfo_val300"]["Recall@5"]
    ov_drop = max(0.0, e0_dev["openviic_dev_t2i"]["Recall@1"] - ev["openviic_dev_t2i"]["Recall@1"])
    ms_drop = max(0.0, e0_dev["msvd_dev_t2v"]["Recall@1"] - ev["msvd_dev_t2v"]["Recall@1"])
    sel_score = vi_r5 - 2.0 * (ov_drop + ms_drop)
    if sel_score > best_score:
        best_score = sel_score
        best_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(best_dir))
    model.train()
    return best_score


def _next_training_batches(
    anchor_order: list[InfographicAnchor],
    ms_order: list[tuple[str, str]],
    cursor: int,
    ms_cursor: int,
    cfg: InfoTrainConfig,
    rng: random.Random,
) -> tuple[list[InfographicAnchor], list[tuple[str, str]], int, int]:
    if cursor + cfg.b_info > len(anchor_order):
        rng.shuffle(anchor_order)
        cursor = 0
    if ms_cursor + cfg.b_msvd > len(ms_order):
        rng.shuffle(ms_order)
        ms_cursor = 0
    return (
        anchor_order[cursor : cursor + cfg.b_info],
        ms_order[ms_cursor : ms_cursor + cfg.b_msvd],
        cursor + cfg.b_info,
        ms_cursor + cfg.b_msvd,
    )


def _init_training_state(
    model: Any,
    cfg: InfoTrainConfig,
    anchors: list[InfographicAnchor],
    ms_replay_pairs: list[tuple[str, str]],
    trainable_params: list[Any],
    resume_ckpt_dir: Path | None,
    dataset_hash: str,
    cfg_hash: str,
    torch_mod: Any,
) -> tuple[random.Random, list[InfographicAnchor], list[tuple[str, str]], Any, int, int, int, int, float]:
    random.seed(cfg.seed)
    torch_mod.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    anchor_order, ms_order = list(anchors), list(ms_replay_pairs)
    rng.shuffle(anchor_order)
    rng.shuffle(ms_order)
    opt = torch_mod.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=0.01)
    if resume_ckpt_dir is None:
        return rng, anchor_order, ms_order, opt, 1, 0, 0, 0, -1.0
    meta = restore_lora_ckpt(
        resume_ckpt_dir, model, opt, rng, expected_dataset_hash=dataset_hash, expected_config_hash=cfg_hash
    )
    start_micro = max(1, meta.exposure_count // max(cfg.b_info, 1) + 1)
    best_score = meta.best_val_metric if meta.best_val_metric is not None else -1.0
    return rng, anchor_order, ms_order, opt, start_micro, meta.global_step, meta.data_cursor, 0, best_score


def _build_infographic_loop_ctx(
    kw: dict[str, Any], torch_mod: Any
) -> tuple[dict[str, Any], dict[str, Any], int, Path, float]:
    model, processor, cfg, anchors, dataset_hash, out_dir = (
        kw["model"],
        kw["processor"],
        kw["cfg"],
        kw["anchors"],
        kw["dataset_hash"],
        kw["out_dir"],
    )
    vis_fp_before, n_txt_params, trainable_params = _verify_frozen_vision_and_params(model)
    total_micro = 6 if cfg.mode == "smoke" else max(1, math.ceil(len(anchors) / cfg.b_info)) * cfg.epochs
    total_opt, cfg_hash = max(1, math.ceil(total_micro / cfg.grad_accum)), cfg.config_hash(kw["base_adapter_sha256"])
    init_state = _init_training_state(
        model,
        cfg,
        anchors,
        kw["ms_replay_pairs"],
        trainable_params,
        kw.get("resume_ckpt_dir"),
        dataset_hash,
        cfg_hash,
        torch_mod,
    )
    on_eval = kw.get("on_eval")
    e0_dev = on_eval(model, processor) if (on_eval is not None and cfg.mode != "smoke") else {}
    best_dir, t_train = out_dir / "best_lora_adapter", time.perf_counter()
    init_state[3].zero_grad(set_to_none=True)
    model.train()
    hooks = (_compute_msvd_replay_loss, _next_training_batches, _step_infographic_opt, _eval_and_save_best)
    loop_ctx = assemble_loop_ctx(
        kw, (*init_state, trainable_params), (total_micro, total_opt, cfg_hash), e0_dev, best_dir, hooks, torch_mod
    )
    return loop_ctx, vis_fp_before, n_txt_params, best_dir, t_train


def run_infographic_training(**kw: Any) -> dict[str, Any]:
    """Run deterministic text-tower LoRA training with exact checkpoint resume & frozen vision check."""
    import torch

    ctx, vis_fp_before, n_txt_params, best_dir, t_train = _build_infographic_loop_ctx(kw, torch)
    opt_step, cursor, ms_cursor, best_score, eval_hist, losses, grad_norms, resume_diff = run_infographic_loop(ctx)
    return finalize_infographic_training(
        model=ctx["model"],
        opt=ctx["opt"],
        rng=ctx["rng"],
        cfg=ctx["cfg"],
        vis_fp_before=vis_fp_before,
        n_txt_params=n_txt_params,
        e0_dev=ctx["e0_dev"],
        eval_history=eval_hist,
        best_score=best_score,
        losses=losses,
        grad_norms=grad_norms,
        resume_loss_diff=resume_diff,
        opt_step=opt_step,
        cursor=cursor,
        ms_cursor=ms_cursor,
        total_micro_steps=ctx["total_micro_steps"],
        dataset_hash=ctx["dataset_hash"],
        cfg_hash=ctx["cfg_hash"],
        out_dir=ctx["out_dir"],
        best_dir=best_dir,
        t_train=t_train,
        torch_mod=torch,
        snapshot_fn=snapshot_vision_fingerprint,
        save_ckpt_fn=save_lora_ckpt,
        cfg_dict=asdict(ctx["cfg"]),
    )
