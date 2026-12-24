"""Micro-step and training loop helpers for infographic retrieval LoRA training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from offline.training.retrieval_losses import multi_positive_sigmoid_loss
from src.vietmedia.retrieval import unwrap_feature_tensor

from .checkpoint import restore_lora_ckpt, save_lora_ckpt
from .mining import assemble_batch_candidates


def _assemble_info_loss(
    ctx: dict[str, Any], batch_anc: list[Any], cand_ids: list[str], pos_np: Any, ign_np: Any
) -> dict[str, Any]:
    cfg, model, processor, device, torch_mod = (
        ctx["cfg"],
        ctx["model"],
        ctx["processor"],
        ctx["device"],
        ctx["torch_mod"],
    )
    v_idx = torch_mod.tensor([ctx["elig_id_to_idx"][c] for c in cand_ids], dtype=torch_mod.long, device=device)
    inp_t = processor(
        text=[a.normalized_question for a in batch_anc],
        padding="max_length",
        max_length=64,
        truncation=True,
        return_tensors="pt",
    ).to(device)
    with torch_mod.amp.autocast(device_type="cuda", dtype=torch_mod.float16, enabled=(device == "cuda")):
        t_info = unwrap_feature_tensor(model.get_text_features(**inp_t))
    ls, lb = model.base_model.model.logit_scale, model.base_model.model.logit_bias
    return multi_positive_sigmoid_loss(
        ctx["elig_tensor"][v_idx],
        t_info,
        cand_ids,
        [a.anchor_id for a in batch_anc],
        ls,
        lb,
        pos_mask_override=torch_mod.from_numpy(pos_np).to(device),
        ignore_mask=torch_mod.from_numpy(ign_np).to(device),
        balance_pos_neg=cfg.balance_pn,
    )


def compute_micro_loss(
    ctx: dict[str, Any], batch_anc: list[Any], ms_batch: list[tuple[str, str]]
) -> tuple[Any, dict[str, Any]]:
    """Compute combined multi-positive infographic + MSVD replay loss for one micro-batch."""
    cfg, model = ctx["cfg"], ctx["model"]
    cand_ids, pos_np, ign_np = assemble_batch_candidates(
        batch_anc,
        ctx["elig_ids"],
        ctx["rng"],
        semantic_neg_map=ctx["sem_neg_map"] if cfg.use_hard_negs else None,
        lexical_neg_map=ctx["lex_neg_map"] if cfg.use_hard_negs else None,
        num_sem_per_anchor=cfg.num_sem_per_anchor if cfg.use_hard_negs else 0,
        num_lex_per_anchor=cfg.num_lex_per_anchor if cfg.use_hard_negs else 0,
        num_random_negs=cfg.num_random_negs,
        max_candidates=cfg.max_candidates,
    )
    info_res = _assemble_info_loss(ctx, batch_anc, cand_ids, pos_np, ign_np)
    ls, lb = model.base_model.model.logit_scale, model.base_model.model.logit_bias
    ms_res = ctx["ms_replay_fn"](
        model,
        ctx["processor"],
        ms_batch,
        ctx["ms_tr_id_to_idx"],
        ctx["ms_tr_tensor"],
        ls,
        lb,
        ctx["device"],
        ctx["torch_mod"],
    )
    return info_res["loss"] + cfg.replay_w * ms_res["loss"], {
        "info": float(info_res["loss"].item()),
        "msvd": float(ms_res["loss"].item()),
        "pos": info_res["pos_count"],
        "neg": info_res["neg_count"],
    }


def run_smoke_resume_recheck(
    ctx: dict[str, Any], micro: int, b_anc: list[Any], b_ms: list[tuple[str, str]], micro_fn: Any
) -> tuple[Any, dict[str, Any], float]:
    """Verify exact checkpoint save/restore parity during smoke mode."""
    smoke_dir, cfg, model, opt, rng, torch_mod = (
        ctx["out_dir"] / "smoke_ckpt",
        ctx["cfg"],
        ctx["model"],
        ctx["opt"],
        ctx["rng"],
        ctx["torch_mod"],
    )
    save_lora_ckpt(
        smoke_dir,
        model=model,
        optimizer=opt,
        scheduler_state={"opt_step": ctx["opt_step"], "ms_cursor": ctx["ms_cursor"]},
        rng=rng,
        global_step=ctx["opt_step"],
        epoch=1,
        data_cursor=ctx["cursor"],
        exposure_count=micro * cfg.b_info,
        dataset_hash=ctx["dataset_hash"],
        config_hash=ctx["cfg_hash"],
        best_val_metric=None,
    )
    saved_rng = rng.getstate()
    loss_raw, info = micro_fn(b_anc, b_ms)
    saved_loss = float(loss_raw.item())
    restore_lora_ckpt(
        smoke_dir, model, opt, rng, expected_dataset_hash=ctx["dataset_hash"], expected_config_hash=ctx["cfg_hash"]
    )
    model.train()
    with torch_mod.inference_mode():
        l_recheck, _ = micro_fn(b_anc, b_ms)
    rng.setstate(saved_rng)
    return loss_raw, info, abs(float(l_recheck.item()) - saved_loss)


def _build_loop_tensors(kw: dict[str, Any], device: str, torch_mod: Any) -> dict[str, Any]:
    elig_ids, ms_tr_ids = kw["elig_ids"], kw["ms_tr_ids"]
    return {
        "elig_ids": elig_ids,
        "elig_id_to_idx": {g: i for i, g in enumerate(elig_ids)},
        "elig_tensor": torch_mod.from_numpy(kw["elig_embs"]).float().to(device),
        "ms_tr_id_to_idx": {v: i for i, v in enumerate(ms_tr_ids)},
        "ms_tr_tensor": torch_mod.from_numpy(kw["ms_tr_embs"]).float().to(device),
    }


def _init_loop_base(
    kw: dict[str, Any], state: tuple[Any, ...], totals: tuple[int, int, str], e0_dev: dict[str, Any], best_dir: Path
) -> dict[str, Any]:
    rng, anchor_order, ms_order, opt, start_micro, opt_step, cursor, ms_cursor, best_score, trainable_params = state
    total_micro, total_opt, cfg_hash = totals
    return {
        "model": kw["model"],
        "processor": kw["processor"],
        "cfg": kw["cfg"],
        "anchor_order": anchor_order,
        "ms_order": ms_order,
        "sem_neg_map": kw["sem_neg_map"],
        "lex_neg_map": kw["lex_neg_map"],
        "trainable_params": trainable_params,
        "opt": opt,
        "rng": rng,
        "start_micro": start_micro,
        "opt_step": opt_step,
        "cursor": cursor,
        "ms_cursor": ms_cursor,
        "best_score": best_score,
        "total_micro_steps": total_micro,
        "total_opt_steps": total_opt,
        "dataset_hash": kw["dataset_hash"],
        "cfg_hash": cfg_hash,
        "e0_dev": e0_dev,
        "out_dir": kw["out_dir"],
        "best_dir": best_dir,
        "on_eval": kw.get("on_eval"),
    }


def assemble_loop_ctx(
    kw: dict[str, Any],
    state: tuple[Any, ...],
    totals: tuple[int, int, str],
    e0_dev: dict[str, Any],
    best_dir: Path,
    hooks: tuple[Any, ...],
    torch_mod: Any,
) -> dict[str, Any]:
    """Assemble mutable training state and tensor caches for micro-step execution."""
    device = kw.get("device", "cuda")
    ctx = {
        **_build_loop_tensors(kw, device, torch_mod),
        **_init_loop_base(kw, state, totals, e0_dev, best_dir),
        "device": device,
        "torch_mod": torch_mod,
    }
    for name, fn in zip(("ms_replay_fn", "next_batch_fn", "step_opt_fn", "eval_save_fn"), hooks, strict=True):
        ctx[name] = fn
    return ctx


def _step_and_eval_micro(ctx: dict[str, Any], micro: int) -> None:
    cfg, torch_mod = ctx["cfg"], ctx["torch_mod"]
    if micro % cfg.grad_accum == 0 or micro == ctx["total_micro_steps"]:
        ctx["opt_step"] = ctx["step_opt_fn"](
            ctx["opt"],
            ctx["trainable_params"],
            cfg,
            ctx["opt_step"],
            ctx["total_opt_steps"],
            ctx["grad_norms"],
            torch_mod,
        )
    eval_every = max(1, ctx["total_micro_steps"] // 2)
    if (
        cfg.mode != "smoke"
        and ctx["on_eval"] is not None
        and (micro % eval_every == 0 or micro == ctx["total_micro_steps"])
    ):
        ctx["best_score"] = ctx["eval_save_fn"](
            ctx["model"],
            ctx["processor"],
            ctx["on_eval"],
            ctx["e0_dev"],
            ctx["best_score"],
            ctx["best_dir"],
            ctx["eval_history"],
            micro,
            ctx["opt_step"],
            cfg.mode,
        )


def _run_one_micro(ctx: dict[str, Any], micro: int, micro_fn: Any) -> float | None:
    cfg, torch_mod = ctx["cfg"], ctx["torch_mod"]
    b_anc, b_ms, ctx["cursor"], ctx["ms_cursor"] = ctx["next_batch_fn"](
        ctx["anchor_order"], ctx["ms_order"], ctx["cursor"], ctx["ms_cursor"], cfg, ctx["rng"]
    )
    resume_diff: float | None = None
    if cfg.mode == "smoke" and micro == 4:
        loss_raw, _info, resume_diff = run_smoke_resume_recheck(ctx, micro, b_anc, b_ms, micro_fn)
    else:
        loss_raw, _info = micro_fn(b_anc, b_ms)
    if not torch_mod.isfinite(loss_raw):
        raise RuntimeError(f"[{cfg.mode}] Non-finite loss at micro={micro}: {loss_raw.item()}")
    (loss_raw / cfg.grad_accum).backward()
    ctx["losses"].append(round(float(loss_raw.item()), 5))
    _step_and_eval_micro(ctx, micro)
    return resume_diff


def run_infographic_loop(
    ctx: dict[str, Any],
) -> tuple[int, int, int, float, list[dict[str, Any]], list[float], list[float], float]:
    """Run micro-step infographic training loop and return final state metrics."""
    ctx["eval_history"], ctx["losses"], ctx["grad_norms"], resume_loss_diff = [], [], [], 0.0

    def micro_fn(ba: Any, bm: Any) -> Any:
        return compute_micro_loss(ctx, ba, bm)

    for micro in range(ctx["start_micro"], ctx["total_micro_steps"] + 1):
        rd = _run_one_micro(ctx, micro, micro_fn)
        if rd is not None:
            resume_loss_diff = rd
    return (
        ctx["opt_step"],
        ctx["cursor"],
        ctx["ms_cursor"],
        ctx["best_score"],
        ctx["eval_history"],
        ctx["losses"],
        ctx["grad_norms"],
        resume_loss_diff,
    )
