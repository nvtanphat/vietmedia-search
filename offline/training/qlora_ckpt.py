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


def save_resumable_checkpoint(
    ckpt_dir: Path,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    torch_mod: Any,
    *,
    base_model_id: str,
    base_model_revision: str,
    global_step: int,
    epoch: int,
    dataset_hash: str,
    config_hash: str,
    data_cursor: int = 0,
    exposure_count: int = 0,
    best_val_metric: float | None = None,
    sampler_state_hash: str | None = None,
) -> CheckpointMetadata:
    """Save an atomic, fully checksummed resumable QLoRA checkpoint."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))

    weights_file = "adapter_model.safetensors"
    if not (ckpt_dir / weights_file).is_file():
        weights_file = "adapter_model.bin"
    weights_path = ckpt_dir / weights_file
    if not weights_path.is_file():
        raise FileNotFoundError(f"Saved adapter weights not found in {ckpt_dir}")

    opt_file, sched_file, rng_file = "optimizer.pt", "scheduler.pt", "rng.pt"

    def _atomic_torch_save(obj: Any, target: Path) -> str:
        tmp = target.with_suffix(target.suffix + ".tmp")
        try:
            torch_mod.save(obj, tmp)
            os.replace(tmp, target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return file_sha256(target)

    opt_sha = _atomic_torch_save(optimizer.state_dict(), ckpt_dir / opt_file)
    sched_sha = _atomic_torch_save(scheduler.state_dict(), ckpt_dir / sched_file)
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
    rng_sha = _atomic_torch_save(rng_state, ckpt_dir / rng_file)

    meta = CheckpointMetadata(
        checkpoint_kind="resumable_training",
        base_model_id=base_model_id,
        base_model_revision=base_model_revision,
        global_step=global_step,
        epoch=epoch,
        dataset_hash=dataset_hash,
        config_hash=config_hash,
        adapter_weights_file=weights_file,
        adapter_weights_sha256=file_sha256(weights_path),
        optimizer_state_file=opt_file,
        optimizer_state_sha256=opt_sha,
        scheduler_state_file=sched_file,
        scheduler_state_sha256=sched_sha,
        rng_state_file=rng_file,
        rng_state_sha256=rng_sha,
        data_cursor=data_cursor,
        exposure_count=exposure_count,
        best_val_metric=best_val_metric,
        sampler_state_hash=sampler_state_hash,
    )
    meta.save(ckpt_dir)
    return meta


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
    if expected_dataset_hash and meta.dataset_hash != expected_dataset_hash:
        raise ValueError(f"Checkpoint dataset_hash mismatch: expected {expected_dataset_hash}, got {meta.dataset_hash}")
    if expected_config_hash and meta.config_hash != expected_config_hash:
        raise ValueError(f"Checkpoint config_hash mismatch: expected {expected_config_hash}, got {meta.config_hash}")
    if expected_base_model_revision and meta.base_model_revision != expected_base_model_revision:
        raise ValueError(
            f"Checkpoint base_model_revision mismatch: expected {expected_base_model_revision}, got {meta.base_model_revision}"
        )
    optimizer.load_state_dict(torch_mod.load(ckpt_dir / str(meta.optimizer_state_file), map_location="cpu"))
    scheduler.load_state_dict(torch_mod.load(ckpt_dir / str(meta.scheduler_state_file), map_location="cpu"))
    rng_state = torch_mod.load(ckpt_dir / str(meta.rng_state_file), map_location="cpu", weights_only=False)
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
    return meta
