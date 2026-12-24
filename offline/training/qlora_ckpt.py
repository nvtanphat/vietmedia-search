"""Resumable QLoRA checkpoint save/restore and session time budget guard."""

from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Any

from offline.training.checkpoint import CheckpointMetadata, validate_resumable_checkpoint
from src.vietmedia.config import file_sha256


class SessionTimeBudget:
    """Graceful wall-clock stop guard so long sessions checkpoint cleanly before remote timeout."""

    def __init__(
        self, max_seconds: float, safety_margin_seconds: float = 900.0, start_time: float | None = None
    ) -> None:
        if max_seconds <= 0:
            raise ValueError("max_seconds must be positive")
        if safety_margin_seconds < 0 or safety_margin_seconds >= max_seconds:
            raise ValueError("safety_margin_seconds must be in [0, max_seconds)")
        self.max_seconds = float(max_seconds)
        self.safety_margin_seconds = float(safety_margin_seconds)
        self.start_time = time.perf_counter() if start_time is None else float(start_time)

    def remaining_seconds(self, now: float | None = None) -> float:
        cur = time.perf_counter() if now is None else float(now)
        return self.max_seconds - (cur - self.start_time)

    def should_stop(self, now: float | None = None) -> bool:
        return self.remaining_seconds(now) <= self.safety_margin_seconds


def _atomic_torch_save(torch_mod: Any, obj: Any, target: Path) -> str:
    tmp = target.with_suffix(target.suffix + ".tmp")
    try:
        torch_mod.save(obj, tmp)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return file_sha256(target)


def _capture_rng_state(torch_mod: Any) -> dict[str, Any]:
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
    return rng_state


def _build_ckpt_meta(
    ckpt_dir: Path, weights_file: str, optimizer: Any, scheduler: Any, torch_mod: Any, kw: dict[str, Any]
) -> CheckpointMetadata:
    opt_file, sched_file, rng_file = "optimizer.pt", "scheduler.pt", "rng.pt"
    return CheckpointMetadata(
        checkpoint_kind="resumable_training",
        base_model_id=kw["base_model_id"],
        base_model_revision=kw["base_model_revision"],
        global_step=kw["global_step"],
        epoch=kw["epoch"],
        dataset_hash=kw["dataset_hash"],
        config_hash=kw["config_hash"],
        adapter_weights_file=weights_file,
        adapter_weights_sha256=file_sha256(ckpt_dir / weights_file),
        optimizer_state_file=opt_file,
        optimizer_state_sha256=_atomic_torch_save(torch_mod, optimizer.state_dict(), ckpt_dir / opt_file),
        scheduler_state_file=sched_file,
        scheduler_state_sha256=_atomic_torch_save(torch_mod, scheduler.state_dict(), ckpt_dir / sched_file),
        rng_state_file=rng_file,
        rng_state_sha256=_atomic_torch_save(torch_mod, _capture_rng_state(torch_mod), ckpt_dir / rng_file),
        data_cursor=kw["data_cursor"],
        exposure_count=kw["exposure_count"],
        best_val_metric=kw["best_val_metric"],
        sampler_state_hash=kw["sampler_state_hash"],
    )


def save_resumable_checkpoint(
    ckpt_dir: Path, model: Any, optimizer: Any, scheduler: Any, torch_mod: Any, **kw: Any
) -> CheckpointMetadata:
    """Save an atomic, fully checksummed resumable QLoRA checkpoint."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    weights_file = (
        "adapter_model.safetensors" if (ckpt_dir / "adapter_model.safetensors").is_file() else "adapter_model.bin"
    )
    if not (ckpt_dir / weights_file).is_file():
        raise FileNotFoundError(f"Saved adapter weights not found in {ckpt_dir}")
    meta = _build_ckpt_meta(ckpt_dir, weights_file, optimizer, scheduler, torch_mod, kw)
    meta.save(ckpt_dir)
    return meta


def _capture_rng_dict(torch_mod: Any) -> dict[str, Any]:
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
    return rng_state


def _save_state_dicts(
    staging: Path, weights_writer: Any, optimizer: Any, scheduler: Any, rng_dict: dict[str, Any], torch_mod: Any
) -> tuple[str, str, str, str]:
    weights_file = weights_writer(staging)
    if not (staging / weights_file).is_file():
        raise FileNotFoundError(f"weights_writer did not produce {staging / weights_file}")
    opt_file, sched_file, rng_file = "optimizer.pt", "scheduler.pt", "rng.pt"
    torch_mod.save(optimizer.state_dict(), staging / opt_file)
    torch_mod.save(scheduler.state_dict(), staging / sched_file)
    torch_mod.save(rng_dict, staging / rng_file)
    return weights_file, opt_file, sched_file, rng_file


def save_atomic_training_checkpoint(ckpt_dir: Path, **kw: Any) -> CheckpointMetadata:
    """Atomically stage, checksum, validate, and commit a full v2 resumable checkpoint."""
    from .checkpoint import commit_checkpoint_directory

    def _stage(staging: Path) -> CheckpointMetadata:
        wf, of, sf, rf = _save_state_dicts(
            staging,
            kw["weights_writer"],
            kw["optimizer"],
            kw["scheduler"],
            _capture_rng_dict(kw["torch_mod"]),
            kw["torch_mod"],
        )
        return CheckpointMetadata(
            checkpoint_kind="resumable_training",
            schema_version=2,
            base_model_id=kw["base_model_id"],
            base_model_revision=kw["base_model_revision"],
            global_step=kw["global_step"],
            epoch=kw["epoch"],
            dataset_hash=kw["dataset_hash"],
            config_hash=kw["config_hash"],
            adapter_weights_file=wf,
            adapter_weights_sha256=file_sha256(staging / wf),
            optimizer_state_file=of,
            optimizer_state_sha256=file_sha256(staging / of),
            scheduler_state_file=sf,
            scheduler_state_sha256=file_sha256(staging / sf),
            rng_state_file=rf,
            rng_state_sha256=file_sha256(staging / rf),
            data_cursor=kw["data_cursor"],
            exposure_count=kw.get("exposure_count", 0),
            best_val_metric=kw.get("best_val_metric"),
            manifest_ordered_qid_sha256=kw.get("manifest_ordered_qid_sha256"),
        )

    return commit_checkpoint_directory(ckpt_dir, _stage)


def restore_loop_resume_state(
    resume_ckpt_dir: Path | None,
    optimizer: Any,
    scheduler: Any,
    torch_mod: Any,
    dataset_hash: str,
    config_hash: str,
    base_model_revision: str,
) -> tuple[int, int, int, float | None, Path | None]:
    """Restore optimizer, scheduler, RNG, and cursor from a resumable checkpoint if present."""
    if resume_ckpt_dir is None:
        return 0, 0, 0, None, None
    meta = restore_resumable_checkpoint(
        resume_ckpt_dir,
        optimizer,
        scheduler,
        torch_mod,
        expected_dataset_hash=dataset_hash,
        expected_config_hash=config_hash,
        expected_base_model_revision=base_model_revision,
    )
    return meta.data_cursor, meta.global_step, meta.exposure_count, meta.best_val_metric, resume_ckpt_dir


def maybe_eval_and_ckpt(
    is_boundary: bool,
    step: int,
    total_samples: int,
    ckpt_every: int,
    on_eval: Any | None,
    opt_steps: int,
    best_val_metric: float | None,
    out_dir: Path,
    ckpt_common: dict[str, Any],
    exposure_count: int,
) -> float | None:
    """Run periodic dev evaluation and save an atomic checkpoint at step boundaries."""
    if not (is_boundary and ckpt_every > 0 and step % ckpt_every == 0 and step < total_samples):
        return best_val_metric
    if on_eval is not None and (val_score := on_eval(step, opt_steps)) is not None:
        best_val_metric = val_score if best_val_metric is None else max(best_val_metric, val_score)
    save_atomic_training_checkpoint(
        out_dir / f"checkpoint_step_{step}",
        **ckpt_common,
        global_step=opt_steps,
        epoch=1,
        data_cursor=step,
        exposure_count=exposure_count,
        best_val_metric=best_val_metric,
    )
    return best_val_metric


def _restore_rng_state(rng_state: dict[str, Any], torch_mod: Any) -> None:
    if "python_random" in rng_state:
        random.setstate(rng_state["python_random"])
    if "numpy" in rng_state:
        try:
            import numpy as np

            np.random.set_state(rng_state["numpy"])
        except ImportError:
            pass
    if "torch_cpu" in rng_state:
        torch_mod.set_rng_state(rng_state["torch_cpu"])
    if torch_mod.cuda.is_available() and rng_state.get("torch_cuda"):
        torch_mod.cuda.set_rng_state_all(rng_state["torch_cuda"])


def restore_resumable_checkpoint(
    ckpt_dir: Path,
    optimizer: Any,
    scheduler: Any,
    torch_mod: Any,
    *,
    expected_dataset_hash: str | None = None,
    expected_config_hash: str | None = None,
    expected_base_model_revision: str | None = None,
) -> CheckpointMetadata:
    """Validate and restore optimizer, scheduler, Python/NumPy/Torch/CUDA RNG states."""
    meta = validate_resumable_checkpoint(ckpt_dir)
    for label, expected, actual in (
        ("dataset_hash", expected_dataset_hash, meta.dataset_hash),
        ("config_hash", expected_config_hash, meta.config_hash),
        ("base_model_revision", expected_base_model_revision, meta.base_model_revision),
    ):
        if expected and actual != expected:
            raise ValueError(f"Checkpoint {label} mismatch: expected {expected}, got {actual}")
    optimizer.load_state_dict(torch_mod.load(ckpt_dir / str(meta.optimizer_state_file), map_location="cpu"))
    scheduler.load_state_dict(torch_mod.load(ckpt_dir / str(meta.scheduler_state_file), map_location="cpu"))
    _restore_rng_state(
        torch_mod.load(ckpt_dir / str(meta.rng_state_file), map_location="cpu", weights_only=False), torch_mod
    )
    return meta


def build_cosine_warmup_scheduler(
    torch_mod: Any, optimizer: Any, total_opt_steps: int, warmup_ratio: float = 0.05
) -> Any:
    """Create deterministic cosine-with-linear-warmup LR scheduler."""
    import math

    total_opt_steps = max(1, int(total_opt_steps))
    warmup_steps = max(1, int(warmup_ratio * total_opt_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    return torch_mod.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
