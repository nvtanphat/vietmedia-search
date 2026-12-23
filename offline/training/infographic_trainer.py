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

import numpy as np

from src.vietmedia.config import canonical_json_sha256
from src.vietmedia.retrieval import unwrap_feature_tensor

from .infographic_checkpoint import (
    restore_lora_ckpt,
    save_lora_ckpt,
    snapshot_vision_fingerprint,
)
from .infographic_data import InfographicAnchor
from .infographic_mining import assemble_batch_candidates
from .retrieval_losses import multi_positive_sigmoid_loss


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


def run_infographic_training(
    *,
    model: Any,
    processor: Any,
    cfg: InfoTrainConfig,
    anchors: list[InfographicAnchor],
    elig_ids: list[str],
    elig_embs: np.ndarray,
    ms_tr_ids: list[str],
    ms_tr_embs: np.ndarray,
    ms_replay_pairs: list[tuple[str, str]],
    sem_neg_map: dict[str, list[str]],
    lex_neg_map: dict[str, list[str]],
    base_adapter_sha256: str,
    dataset_hash: str,
    out_dir: Path,
    device: str = "cuda",
    on_eval: Callable[[Any, Any], dict[str, Any]] | None = None,
    resume_ckpt_dir: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic text-tower LoRA training with exact checkpoint resume & frozen vision check."""
    import torch

    vis_fp_before = snapshot_vision_fingerprint(model)
    n_vis_grad = sum(1 for n, p in model.named_parameters() if "vision_model" in n and p.requires_grad)
    n_txt_grad = sum(1 for n, p in model.named_parameters() if "text_model" in n and p.requires_grad)
    n_txt_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n_vis_grad != 0:
        raise RuntimeError(f"Expected 0 trainable vision params, got {n_vis_grad}")
    if n_txt_grad == 0:
        raise RuntimeError("Expected trainable text-tower LoRA params")

    elig_id_to_idx = {gid: i for i, gid in enumerate(elig_ids)}
    elig_tensor = torch.from_numpy(elig_embs).float().to(device)
    ms_tr_id_to_idx = {vid: i for i, vid in enumerate(ms_tr_ids)}
    ms_tr_tensor = torch.from_numpy(ms_tr_embs).float().to(device)

    steps_per_epoch = max(1, math.ceil(len(anchors) / cfg.b_info))
    total_micro_steps = 6 if cfg.mode == "smoke" else steps_per_epoch * cfg.epochs
    total_opt_steps = max(1, math.ceil(total_micro_steps / cfg.grad_accum))
    cfg_hash = cfg.config_hash(base_adapter_sha256)

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    anchor_order = list(anchors)
    rng.shuffle(anchor_order)
    ms_order = list(ms_replay_pairs)
    rng.shuffle(ms_order)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=0.01)
    logit_scale = model.base_model.model.logit_scale
    logit_bias = model.base_model.model.logit_bias

    start_micro, opt_step, cursor, ms_cursor, best_score = 1, 0, 0, 0, -1.0
    if resume_ckpt_dir is not None:
        meta = restore_lora_ckpt(
            resume_ckpt_dir, model, opt, rng, expected_dataset_hash=dataset_hash, expected_config_hash=cfg_hash
        )
        opt_step, cursor = meta.global_step, meta.data_cursor
        start_micro = max(1, meta.exposure_count // max(cfg.b_info, 1) + 1)
        if meta.best_val_metric is not None:
            best_score = meta.best_val_metric

    e0_dev = on_eval(model, processor) if (on_eval is not None and cfg.mode != "smoke") else {}
    best_dir = out_dir / "best_lora_adapter"
    smoke_ckpt_dir = out_dir / "smoke_ckpt"
    eval_history: list[dict[str, Any]] = []
    losses: list[float] = []
    grad_norms: list[float] = []
    resume_loss_diff = 0.0
    opt.zero_grad(set_to_none=True)
    t_train = time.perf_counter()

    def _run_micro(batch_anc: list[InfographicAnchor], ms_batch: list[tuple[str, str]]) -> tuple[Any, dict[str, Any]]:
        cand_ids, pos_np, ign_np = assemble_batch_candidates(
            batch_anc,
            elig_ids,
            rng,
            semantic_neg_map=sem_neg_map if cfg.use_hard_negs else None,
            lexical_neg_map=lex_neg_map if cfg.use_hard_negs else None,
            num_sem_per_anchor=cfg.num_sem_per_anchor if cfg.use_hard_negs else 0,
            num_lex_per_anchor=cfg.num_lex_per_anchor if cfg.use_hard_negs else 0,
            num_random_negs=cfg.num_random_negs,
            max_candidates=cfg.max_candidates,
        )
        v_idx = torch.tensor([elig_id_to_idx[c] for c in cand_ids], dtype=torch.long, device=device)
        inp_t = processor(
            text=[a.normalized_question for a in batch_anc],
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
            t_info = unwrap_feature_tensor(model.get_text_features(**inp_t))
        info_res = multi_positive_sigmoid_loss(
            elig_tensor[v_idx],
            t_info,
            cand_ids,
            [a.anchor_id for a in batch_anc],
            logit_scale,
            logit_bias,
            pos_mask_override=torch.from_numpy(pos_np).to(device),
            ignore_mask=torch.from_numpy(ign_np).to(device),
            balance_pos_neg=cfg.balance_pn,
        )
        ms_vids = list(dict.fromkeys(v for v, _ in ms_batch))
        mv_idx = torch.tensor([ms_tr_id_to_idx[v] for v in ms_vids], dtype=torch.long, device=device)
        inp_mt = processor(
            text=[q for _, q in ms_batch], padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        ).to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
            t_ms = unwrap_feature_tensor(model.get_text_features(**inp_mt))
        ms_res = multi_positive_sigmoid_loss(
            ms_tr_tensor[mv_idx], t_ms, ms_vids, [v for v, _ in ms_batch], logit_scale, logit_bias
        )
        return info_res["loss"] + cfg.replay_w * ms_res["loss"], {
            "info": float(info_res["loss"].item()),
            "msvd": float(ms_res["loss"].item()),
            "pos": info_res["pos_count"],
            "neg": info_res["neg_count"],
        }

    model.train()
    eval_every = max(1, total_micro_steps // 2)
    for micro in range(start_micro, total_micro_steps + 1):
        if cursor + cfg.b_info > len(anchor_order):
            rng.shuffle(anchor_order)
            cursor = 0
        if ms_cursor + cfg.b_msvd > len(ms_order):
            rng.shuffle(ms_order)
            ms_cursor = 0
        b_anc = anchor_order[cursor : cursor + cfg.b_info]
        cursor += cfg.b_info
        b_ms = ms_order[ms_cursor : ms_cursor + cfg.b_msvd]
        ms_cursor += cfg.b_msvd

        if cfg.mode == "smoke" and micro == 4:
            save_lora_ckpt(
                smoke_ckpt_dir,
                model=model,
                optimizer=opt,
                scheduler_state={"opt_step": opt_step, "ms_cursor": ms_cursor},
                rng=rng,
                global_step=opt_step,
                epoch=1,
                data_cursor=cursor,
                exposure_count=micro * cfg.b_info,
                dataset_hash=dataset_hash,
                config_hash=cfg_hash,
                best_val_metric=None,
            )
            saved_rng_state = rng.getstate()
            loss_raw, info = _run_micro(b_anc, b_ms)
            saved_loss = float(loss_raw.item())
            restore_lora_ckpt(
                smoke_ckpt_dir, model, opt, rng, expected_dataset_hash=dataset_hash, expected_config_hash=cfg_hash
            )
            model.train()
            with torch.inference_mode():
                l_recheck, _ = _run_micro(b_anc, b_ms)
            resume_loss_diff = abs(float(l_recheck.item()) - saved_loss)
            rng.setstate(saved_rng_state)
        else:
            loss_raw, info = _run_micro(b_anc, b_ms)

        if not torch.isfinite(loss_raw):
            raise RuntimeError(f"[{cfg.mode}] Non-finite loss at micro={micro}: {loss_raw.item()}")
        (loss_raw / cfg.grad_accum).backward()
        losses.append(round(float(loss_raw.item()), 5))

        if micro % cfg.grad_accum == 0 or micro == total_micro_steps:
            opt_step += 1
            lr_now = cosine_lr(opt_step, total_opt_steps, cfg.lr)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0))
            if not math.isfinite(gn):
                raise RuntimeError(f"[{cfg.mode}] Non-finite grad_norm at opt_step={opt_step}: {gn}")
            grad_norms.append(round(gn, 4))
            opt.step()
            opt.zero_grad(set_to_none=True)
            if opt_step % 25 == 0 or opt_step == total_opt_steps or cfg.mode == "smoke":
                print(
                    f"[{cfg.mode}] opt_step={opt_step}/{total_opt_steps} lr={lr_now:.2e} "
                    f"loss={losses[-1]:.4f} info={info['info']:.4f} msvd={info['msvd']:.4f} "
                    f"pos={info['pos']} neg={info['neg']} gn={gn:.3f} elapsed={time.perf_counter() - t_train:.1f}s",
                    flush=True,
                )

        if cfg.mode != "smoke" and on_eval is not None and (micro % eval_every == 0 or micro == total_micro_steps):
            ev = on_eval(model, processor)
            eval_history.append({"micro_step": micro, "opt_step": opt_step, "dev": ev})
            print(f"[{cfg.mode}] EVAL micro={micro}: {json.dumps(ev)}", flush=True)
            vi_r5 = ev["viinfo_val300"]["Recall@5"]
            ov_drop = max(0.0, e0_dev["openviic_dev_t2i"]["Recall@1"] - ev["openviic_dev_t2i"]["Recall@1"])
            ms_drop = max(0.0, e0_dev["msvd_dev_t2v"]["Recall@1"] - ev["msvd_dev_t2v"]["Recall@1"])
            sel_score = vi_r5 - 2.0 * (ov_drop + ms_drop)
            if sel_score > best_score:
                best_score = sel_score
                best_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(best_dir))
            model.train()

    vis_fp_after = snapshot_vision_fingerprint(model)
    vis_delta = abs(vis_fp_after["vision_l2_sq_sum"] - vis_fp_before["vision_l2_sq_sum"])
    if vis_delta != 0.0:
        raise RuntimeError(f"Vision tower drifted! delta={vis_delta}")
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0

    if cfg.mode != "smoke":
        save_lora_ckpt(
            out_dir / "final_resumable_ckpt",
            model=model,
            optimizer=opt,
            scheduler_state={"opt_step": opt_step, "ms_cursor": ms_cursor},
            rng=rng,
            global_step=opt_step,
            epoch=cfg.epochs,
            data_cursor=cursor,
            exposure_count=total_micro_steps * cfg.b_info,
            dataset_hash=dataset_hash,
            config_hash=cfg_hash,
            best_val_metric=round(best_score, 6),
        )

    return {
        "config": asdict(cfg),
        "config_hash": cfg_hash,
        "vision_l2_delta": vis_delta,
        "text_lora_trainable_params": n_txt_params,
        "step0_dev": e0_dev,
        "eval_history": eval_history,
        "best_selection_score": round(best_score, 6),
        "losses": losses,
        "grad_norms": grad_norms,
        "peak_vram_mb": peak_vram_mb,
        "train_s": round(time.perf_counter() - t_train, 2),
        "resume_recheck_loss_diff": round(resume_loss_diff, 6),
        "best_dir": best_dir if best_dir.is_dir() else None,
        "final_ckpt_dir": (out_dir / "final_resumable_ckpt") if (out_dir / "final_resumable_ckpt").is_dir() else None,
    }
