"""Canonical unified training loop supporting fresh, warm-start, exact resume, and graceful stop.

Used by BOTH the thin Kaggle entrypoint (offline/kaggle/kernels/training/qwen_qlora.py)
and local CPU end-to-end interrupted-vs-uninterrupted integration tests.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.vietmedia.config import file_sha256

from .checkpoint import CheckpointMetadata, commit_checkpoint_directory
from .qlora import SessionTimeBudget, restore_resumable_checkpoint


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


def build_cosine_warmup_scheduler(
    torch_mod: Any, optimizer: Any, total_opt_steps: int, warmup_ratio: float = 0.05
) -> Any:
    """Create deterministic cosine-with-linear-warmup LR scheduler."""
    total_opt_steps = max(1, int(total_opt_steps))
    warmup_steps = max(1, int(warmup_ratio * total_opt_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    return torch_mod.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


def save_atomic_training_checkpoint(
    ckpt_dir: Path,
    *,
    weights_writer: Callable[[Path], str],
    optimizer: Any,
    scheduler: Any,
    torch_mod: Any,
    base_model_id: str,
    base_model_revision: str,
    global_step: int,
    epoch: int,
    dataset_hash: str,
    config_hash: str,
    data_cursor: int,
    exposure_count: int = 0,
    best_val_metric: float | None = None,
    manifest_ordered_qid_sha256: str | None = None,
) -> CheckpointMetadata:
    """Atomically stage, checksum, validate, and commit a full v2 resumable checkpoint."""

    def _stage(staging: Path) -> CheckpointMetadata:
        weights_file = weights_writer(staging)
        weights_path = staging / weights_file
        if not weights_path.is_file():
            raise FileNotFoundError(f"weights_writer did not produce {weights_path}")

        opt_file = "optimizer.pt"
        sched_file = "scheduler.pt"
        rng_file = "rng.pt"
        torch_mod.save(optimizer.state_dict(), staging / opt_file)
        torch_mod.save(scheduler.state_dict(), staging / sched_file)
        rng_state: dict[str, Any] = {
            "python_random": random.getstate(),
            "torch_cpu": torch_mod.get_rng_state(),
            "torch_cuda": torch_mod.cuda.get_rng_state_all() if torch_mod.cuda.is_available() else [],
        }
        try:
            import numpy as np

            rng_state["numpy"] = np.random.get_state()
        except ImportError:
            pass
        torch_mod.save(rng_state, staging / rng_file)

        return CheckpointMetadata(
            checkpoint_kind="resumable_training",
            schema_version=2,
            base_model_id=base_model_id,
            base_model_revision=base_model_revision,
            global_step=global_step,
            epoch=epoch,
            dataset_hash=dataset_hash,
            config_hash=config_hash,
            adapter_weights_file=weights_file,
            adapter_weights_sha256=file_sha256(weights_path),
            optimizer_state_file=opt_file,
            optimizer_state_sha256=file_sha256(staging / opt_file),
            scheduler_state_file=sched_file,
            scheduler_state_sha256=file_sha256(staging / sched_file),
            rng_state_file=rng_file,
            rng_state_sha256=file_sha256(staging / rng_file),
            data_cursor=data_cursor,
            exposure_count=exposure_count,
            best_val_metric=best_val_metric,
            manifest_ordered_qid_sha256=manifest_ordered_qid_sha256,
        )

    return commit_checkpoint_directory(ckpt_dir, _stage)


def run_training_loop(
    *,
    dataset: list[Any],
    loss_fn: Callable[[Any], Any],
    weights_writer: Callable[[Path], str],
    trainable_params: list[Any],
    optimizer: Any,
    scheduler: Any,
    torch_mod: Any,
    out_dir: Path,
    base_model_id: str,
    base_model_revision: str,
    dataset_hash: str,
    config_hash: str,
    grad_accum: int = 1,
    ckpt_every: int = 400,
    max_grad_norm: float = 1.0,
    resume_ckpt_dir: Path | None = None,
    time_budget: SessionTimeBudget | None = None,
    on_eval: Callable[[int, int], float | None] | None = None,
    manifest_ordered_qid_sha256: str | None = None,
    log_every: int = 100,
) -> TrainingRunResult:
    """Execute deterministic training loop with exact resume, atomic checkpoints, and graceful stop."""
    if grad_accum <= 0:
        raise ValueError("grad_accum must be positive")
    total_samples = len(dataset)
    start_cursor = 0
    opt_steps = 0
    exposure_count = 0
    best_val_metric: float | None = None
    last_ckpt: Path | None = None

    if resume_ckpt_dir is not None:
        meta = restore_resumable_checkpoint(
            resume_ckpt_dir,
            optimizer,
            scheduler,
            torch_mod,
            expected_dataset_hash=dataset_hash,
            expected_config_hash=config_hash,
            expected_base_model_revision=base_model_revision,
        )
        start_cursor = meta.data_cursor
        opt_steps = meta.global_step
        exposure_count = meta.exposure_count
        best_val_metric = meta.best_val_metric
        last_ckpt = resume_ckpt_dir

    optimizer.zero_grad(set_to_none=True)
    losses: list[float] = []
    lr_history: list[float] = []
    seen_indices: list[int] = []
    status = "COMPLETE"
    t0 = time.perf_counter()

    for idx in range(start_cursor, total_samples):
        step = idx + 1
        win_start = (idx // grad_accum) * grad_accum
        win_size = min(grad_accum, total_samples - win_start)

        raw_loss = loss_fn(dataset[idx])
        scaled_loss = raw_loss / win_size
        if not torch_mod.isfinite(scaled_loss):
            raise RuntimeError(f"Non-finite loss at step={step}: {float(raw_loss.item())}")
        scaled_loss.backward()
        losses.append(round(float(raw_loss.item()), 6))
        seen_indices.append(idx)
        exposure_count += 1

        is_boundary = (step % grad_accum == 0) or (step == total_samples)
        if is_boundary:
            grad_norm = float(torch_mod.nn.utils.clip_grad_norm_(trainable_params, max_norm=max_grad_norm))
            if not math.isfinite(grad_norm):
                optimizer.zero_grad(set_to_none=True)
                raise RuntimeError(f"Non-finite gradient norm at step={step} opt_step={opt_steps}: {grad_norm}")
            lr_history.append(float(optimizer.param_groups[0]["lr"]))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            opt_steps += 1

        if log_every > 0 and (step % log_every == 0 or step == total_samples):
            recent = losses[-log_every:]
            avg_l = sum(recent) / max(len(recent), 1)
            print(
                f"[train] step={step}/{total_samples} opt_step={opt_steps} "
                f"recent_loss={avg_l:.4f} elapsed_s={time.perf_counter() - t0:.1f}",
                flush=True,
            )

        if is_boundary and time_budget is not None and time_budget.should_stop() and step < total_samples:
            ckpt_dir = out_dir / f"checkpoint_step_{step}"
            save_atomic_training_checkpoint(
                ckpt_dir,
                weights_writer=weights_writer,
                optimizer=optimizer,
                scheduler=scheduler,
                torch_mod=torch_mod,
                base_model_id=base_model_id,
                base_model_revision=base_model_revision,
                global_step=opt_steps,
                epoch=1,
                dataset_hash=dataset_hash,
                config_hash=config_hash,
                data_cursor=step,
                exposure_count=exposure_count,
                best_val_metric=best_val_metric,
                manifest_ordered_qid_sha256=manifest_ordered_qid_sha256,
            )
            last_ckpt = ckpt_dir
            status = "RESUMABLE_STOP"
            print(f"[train] graceful stop at step={step}/{total_samples} opt_step={opt_steps}", flush=True)
            return TrainingRunResult(
                status=status,
                opt_steps=opt_steps,
                data_cursor=step,
                exposure_count=exposure_count,
                best_val_metric=best_val_metric,
                losses=losses,
                lr_history=lr_history,
                seen_indices=seen_indices,
                last_checkpoint_dir=last_ckpt,
            )

        if is_boundary and ckpt_every > 0 and step % ckpt_every == 0 and step < total_samples:
            if on_eval is not None:
                val_score = on_eval(step, opt_steps)
                if val_score is not None and (best_val_metric is None or val_score > best_val_metric):
                    best_val_metric = val_score
            ckpt_dir = out_dir / f"checkpoint_step_{step}"
            save_atomic_training_checkpoint(
                ckpt_dir,
                weights_writer=weights_writer,
                optimizer=optimizer,
                scheduler=scheduler,
                torch_mod=torch_mod,
                base_model_id=base_model_id,
                base_model_revision=base_model_revision,
                global_step=opt_steps,
                epoch=1,
                dataset_hash=dataset_hash,
                config_hash=config_hash,
                data_cursor=step,
                exposure_count=exposure_count,
                best_val_metric=best_val_metric,
                manifest_ordered_qid_sha256=manifest_ordered_qid_sha256,
            )
            last_ckpt = ckpt_dir

    # Always save a FULL resumable final checkpoint (adapter + optimizer + scheduler + RNG + cursor).
    final_ckpt = out_dir / "checkpoint_final"
    save_atomic_training_checkpoint(
        final_ckpt,
        weights_writer=weights_writer,
        optimizer=optimizer,
        scheduler=scheduler,
        torch_mod=torch_mod,
        base_model_id=base_model_id,
        base_model_revision=base_model_revision,
        global_step=opt_steps,
        epoch=1,
        dataset_hash=dataset_hash,
        config_hash=config_hash,
        data_cursor=total_samples,
        exposure_count=exposure_count,
        best_val_metric=best_val_metric,
        manifest_ordered_qid_sha256=manifest_ordered_qid_sha256,
    )
    return TrainingRunResult(
        status=status,
        opt_steps=opt_steps,
        data_cursor=total_samples,
        exposure_count=exposure_count,
        best_val_metric=best_val_metric,
        losses=losses,
        lr_history=lr_history,
        seen_indices=seen_indices,
        last_checkpoint_dir=final_ckpt,
    )
