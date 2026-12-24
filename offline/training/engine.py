"""Canonical unified training loop supporting fresh, warm-start, exact resume, and graceful stop.

Used by BOTH the thin Kaggle entrypoint (offline/kaggle/kernels/training/qwen_qlora.py)
and local CPU end-to-end interrupted-vs-uninterrupted integration tests.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .qlora import SessionTimeBudget
from .qlora_ckpt import (
    build_cosine_warmup_scheduler,
    maybe_eval_and_ckpt,
    restore_loop_resume_state,
    save_atomic_training_checkpoint,
)

__all__ = ["TrainingRunResult", "build_cosine_warmup_scheduler", "run_training_loop"]


@dataclass
class TrainingRunResult:
    status: str  # "COMPLETE" | "RESUMABLE_STOP"
    opt_steps: int
    data_cursor: int
    exposure_count: int
    best_val_metric: float | None
    losses: list[float]
    lr_history: list[float]
    seen_indices: list[int]
    last_checkpoint_dir: Path | None


def _step_optimizer_if_boundary(
    is_boundary: bool,
    trainable_params: list[Any],
    optimizer: Any,
    scheduler: Any,
    torch_mod: Any,
    max_grad_norm: float,
    lr_history: list[float],
    opt_steps: int,
    step: int,
) -> int:
    if not is_boundary:
        return opt_steps
    grad_norm = float(torch_mod.nn.utils.clip_grad_norm_(trainable_params, max_norm=max_grad_norm))
    if not math.isfinite(grad_norm):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError(f"Non-finite gradient norm at step={step} opt_step={opt_steps}: {grad_norm}")
    lr_history.append(float(optimizer.param_groups[0]["lr"]))
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return opt_steps + 1


def _execute_single_step(
    idx: int,
    total_samples: int,
    grad_accum: int,
    dataset: list[Any],
    loss_fn: Callable[[Any], Any],
    trainable_params: list[Any],
    optimizer: Any,
    scheduler: Any,
    torch_mod: Any,
    max_grad_norm: float,
    losses: list[float],
    lr_history: list[float],
    seen_indices: list[int],
    opt_steps: int,
) -> tuple[int, bool]:
    step = idx + 1
    win_size = min(grad_accum, total_samples - (idx // grad_accum) * grad_accum)
    raw_loss = loss_fn(dataset[idx])
    scaled_loss = raw_loss / win_size
    if not torch_mod.isfinite(scaled_loss):
        raise RuntimeError(f"Non-finite loss at step={step}: {float(raw_loss.item())}")
    scaled_loss.backward()
    losses.append(round(float(raw_loss.item()), 6))
    seen_indices.append(idx)
    is_boundary = (step % grad_accum == 0) or (step == total_samples)
    opt_steps = _step_optimizer_if_boundary(
        is_boundary, trainable_params, optimizer, scheduler, torch_mod, max_grad_norm, lr_history, opt_steps, step
    )
    return opt_steps, is_boundary


def _maybe_stop_early(
    is_boundary: bool,
    time_budget: SessionTimeBudget | None,
    step: int,
    total_samples: int,
    out_dir: Path,
    ckpt_common: dict[str, Any],
    state: tuple[int, int, float | None, list[float], list[float], list[int]],
) -> TrainingRunResult | None:
    if not (is_boundary and time_budget is not None and time_budget.should_stop() and step < total_samples):
        return None
    opt_steps, exposure_count, best_val_metric, losses, lr_history, seen_indices = state
    ckpt_dir = out_dir / f"checkpoint_step_{step}"
    save_atomic_training_checkpoint(
        ckpt_dir,
        **ckpt_common,
        global_step=opt_steps,
        epoch=1,
        data_cursor=step,
        exposure_count=exposure_count,
        best_val_metric=best_val_metric,
    )
    return TrainingRunResult(
        "RESUMABLE_STOP", opt_steps, step, exposure_count, best_val_metric, losses, lr_history, seen_indices, ckpt_dir
    )


def _step_and_log(
    idx: int,
    step: int,
    total_samples: int,
    log_every: int,
    t0: float,
    step_args: tuple[Any, ...],
    losses: list[float],
    lr_history: list[float],
    seen_indices: list[int],
    opt_steps: int,
) -> tuple[int, bool]:
    opt_steps, is_boundary = _execute_single_step(
        idx, total_samples, *step_args, losses, lr_history, seen_indices, opt_steps
    )
    if log_every > 0 and (step % log_every == 0 or step == total_samples):
        recent = losses[-log_every:]
        print(
            f"[train] step={step}/{total_samples} opt_step={opt_steps} recent_loss={sum(recent) / max(len(recent), 1):.4f} elapsed_s={time.perf_counter() - t0:.1f}",
            flush=True,
        )
    return opt_steps, is_boundary


def _handle_step_boundary(
    is_boundary: bool,
    kw: dict[str, Any],
    step: int,
    total_samples: int,
    out_dir: Path,
    ckpt_common: dict[str, Any],
    state: tuple[int, int, float | None, list[float], list[float], list[int]],
) -> tuple[float | None, TrainingRunResult | None]:
    opt_steps, exposure_count, best_val_metric, losses, lr_history, seen_indices = state
    early = _maybe_stop_early(is_boundary, kw.get("time_budget"), step, total_samples, out_dir, ckpt_common, state)
    if early is not None:
        return best_val_metric, early
    new_best = maybe_eval_and_ckpt(
        is_boundary,
        step,
        total_samples,
        kw.get("ckpt_every", 400),
        kw.get("on_eval"),
        opt_steps,
        best_val_metric,
        out_dir,
        ckpt_common,
        exposure_count,
    )
    return new_best, None


def _build_step_base(kw: dict[str, Any], dataset: list[Any], grad_accum: int) -> tuple[Any, ...]:
    return (
        grad_accum,
        dataset,
        kw["loss_fn"],
        kw["trainable_params"],
        kw["optimizer"],
        kw["scheduler"],
        kw["torch_mod"],
        kw.get("max_grad_norm", 1.0),
    )


def _run_loop_steps(
    kw: dict[str, Any],
    start_cursor: int,
    total_samples: int,
    counters: tuple[int, int, float | None],
    ckpt_common: dict[str, Any],
) -> tuple[int, int, float | None, list[float], list[float], list[int], TrainingRunResult | None]:
    opt_steps, exposure_count, best_val_metric = counters
    dataset, grad_accum, out_dir = kw["dataset"], kw.get("grad_accum", 1), kw["out_dir"]
    losses, lr_history, seen_indices, t0 = [], [], [], time.perf_counter()
    step_base = _build_step_base(kw, dataset, grad_accum)
    log_every = kw.get("log_every", 100)
    for idx in range(start_cursor, total_samples):
        step, exposure_count = idx + 1, exposure_count + 1
        opt_steps, is_boundary = _step_and_log(
            idx, step, total_samples, log_every, t0, step_base, losses, lr_history, seen_indices, opt_steps
        )
        state = (opt_steps, exposure_count, best_val_metric, losses, lr_history, seen_indices)
        best_val_metric, early = _handle_step_boundary(
            is_boundary, kw, step, total_samples, out_dir, ckpt_common, state
        )
        if early is not None:
            return opt_steps, exposure_count, best_val_metric, losses, lr_history, seen_indices, early
    return opt_steps, exposure_count, best_val_metric, losses, lr_history, seen_indices, None


def _build_ckpt_common(kw: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "weights_writer",
        "optimizer",
        "scheduler",
        "torch_mod",
        "base_model_id",
        "base_model_revision",
        "dataset_hash",
        "config_hash",
        "manifest_ordered_qid_sha256",
    )
    return {k: kw.get(k) for k in keys}


def _finalize_complete_run(
    out_dir: Path,
    ckpt_common: dict[str, Any],
    opt_steps: int,
    total_samples: int,
    exposure_count: int,
    best_val_metric: float | None,
    losses: list[float],
    lr_history: list[float],
    seen_indices: list[int],
) -> TrainingRunResult:
    save_atomic_training_checkpoint(
        out_dir / "checkpoint_final",
        **ckpt_common,
        global_step=opt_steps,
        epoch=1,
        data_cursor=total_samples,
        exposure_count=exposure_count,
        best_val_metric=best_val_metric,
    )
    return TrainingRunResult(
        "COMPLETE",
        opt_steps,
        total_samples,
        exposure_count,
        best_val_metric,
        losses,
        lr_history,
        seen_indices,
        out_dir / "checkpoint_final",
    )


def run_training_loop(**kw: Any) -> TrainingRunResult:
    """Execute deterministic training loop with exact resume, atomic checkpoints, and graceful stop."""
    dataset, grad_accum, out_dir = kw["dataset"], kw.get("grad_accum", 1), kw["out_dir"]
    if grad_accum <= 0:
        raise ValueError("grad_accum must be positive")
    total_samples = len(dataset)
    start_cursor, opt_steps, exposure_count, best_val_metric, _ = restore_loop_resume_state(
        kw.get("resume_ckpt_dir"),
        kw["optimizer"],
        kw["scheduler"],
        kw["torch_mod"],
        kw["dataset_hash"],
        kw["config_hash"],
        kw["base_model_revision"],
    )
    kw["optimizer"].zero_grad(set_to_none=True)
    ckpt_common = _build_ckpt_common(kw)
    opt_steps, exposure_count, best_val_metric, losses, lr_history, seen_indices, early = _run_loop_steps(
        kw, start_cursor, total_samples, (opt_steps, exposure_count, best_val_metric), ckpt_common
    )
    if early is not None:
        return early
    return _finalize_complete_run(
        out_dir,
        ckpt_common,
        opt_steps,
        total_samples,
        exposure_count,
        best_val_metric,
        losses,
        lr_history,
        seen_indices,
    )
