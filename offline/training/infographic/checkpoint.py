"""Model loading, frozen-vision fingerprinting, atomic checkpoint resume, and WiSE-FT helpers."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from src.vietmedia.config import ReleaseLock, file_sha256

from ..checkpoint import (
    CheckpointMetadata,
    commit_checkpoint_directory,
    validate_resumable_checkpoint,
)

SIGLIP2_MODEL_ID = "google/siglip2-so400m-patch14-384"
SIGLIP2_MODEL_REV = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"


def interpolate_lora_state_dict(
    base_state: dict[str, Any],
    tuned_state: dict[str, Any],
    alpha: float,
) -> dict[str, Any]:
    """WiSE-FT-inspired linear interpolation strictly over matching trainable LoRA tensors."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if set(base_state.keys()) != set(tuned_state.keys()):
        missing = set(base_state.keys()) ^ set(tuned_state.keys())
        raise ValueError(f"LoRA state_dict keys mismatch: {sorted(missing)[:5]}")
    out: dict[str, Any] = {}
    for k in base_state:
        b_t, t_t = base_state[k], tuned_state[k]
        if hasattr(b_t, "float"):
            out[k] = ((1.0 - alpha) * b_t.float() + alpha * t_t.float()).to(b_t.dtype)
        else:
            out[k] = (1.0 - alpha) * b_t + alpha * t_t
    return out


def load_text_lora_siglip(
    lock_path: Path,
    *,
    device: str,
    adapter_dir: Path | None = None,
    precision: str = "float32",
) -> tuple[Any, Any, ReleaseLock, Path]:
    """Load SigLIP-2 + locked R2_dual_lora (verified SHA-256) with vision tower 100% frozen."""
    import torch
    from peft import PeftModel
    from transformers import AutoModel, AutoProcessor

    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=lock_path.parent)
    r2_path = lock.retrieval.adapter.verify_on_disk(lock_path.parent)
    target_dir = adapter_dir if adapter_dir is not None else r2_path.parent
    if adapter_dir is not None and not (adapter_dir / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Adapter weights missing: {adapter_dir / 'adapter_model.safetensors'}")

    dtype = torch.float16 if precision == "float16" else torch.float32
    processor = AutoProcessor.from_pretrained(SIGLIP2_MODEL_ID, revision=SIGLIP2_MODEL_REV)
    base = AutoModel.from_pretrained(SIGLIP2_MODEL_ID, revision=SIGLIP2_MODEL_REV, dtype=dtype).to(device)
    model = PeftModel.from_pretrained(base, str(target_dir), is_trainable=True)
    for name, p in model.named_parameters():
        p.requires_grad = ("text_model" in name) and ("lora_" in name)
    return model, processor, lock, r2_path


def snapshot_vision_fingerprint(model: Any) -> dict[str, float]:
    """Compute lightweight deterministic L2 norm summary of ALL vision-tower parameters."""
    import torch

    total_norm = 0.0
    count = 0
    with torch.inference_mode():
        for name, p in model.named_parameters():
            if "vision_model" in name:
                total_norm += float(p.detach().float().pow(2).sum().item())
                count += 1
    return {"vision_param_tensors": count, "vision_l2_sq_sum": total_norm}


def _save_ckpt_files(
    staging: Path, model: Any, optimizer: Any, scheduler_state: dict[str, Any], rng: random.Random, torch_mod: Any
) -> tuple[Path, Path, Path]:
    adapter_dir = staging / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    opt_p, sch_p, rng_p = staging / "optimizer.pt", staging / "scheduler.json", staging / "rng_state.pt"
    torch_mod.save(optimizer.state_dict(), opt_p)
    sch_p.write_text(json.dumps(scheduler_state, indent=2) + "\n", encoding="utf-8")
    rng_dict = {
        "python_random": rng.getstate(),
        "numpy_random": np.random.get_state(),
        "torch_cpu": torch_mod.get_rng_state(),
        "torch_cuda": torch_mod.cuda.get_rng_state_all() if torch_mod.cuda.is_available() else [],
    }
    torch_mod.save(rng_dict, rng_p)
    return opt_p, sch_p, rng_p


def _stage_lora_ckpt(
    staging: Path,
    model: Any,
    optimizer: Any,
    scheduler_state: dict[str, Any],
    rng: random.Random,
    global_step: int,
    epoch: int,
    data_cursor: int,
    exposure_count: int,
    dataset_hash: str,
    config_hash: str,
    best_val_metric: float | None,
    torch_mod: Any,
) -> CheckpointMetadata:
    opt_p, sch_p, rng_p = _save_ckpt_files(staging, model, optimizer, scheduler_state, rng, torch_mod)
    weights_rel = "adapter/adapter_model.safetensors"
    return CheckpointMetadata(
        checkpoint_kind="resumable_training",
        base_model_id=SIGLIP2_MODEL_ID,
        base_model_revision=SIGLIP2_MODEL_REV,
        global_step=global_step,
        epoch=epoch,
        dataset_hash=dataset_hash,
        config_hash=config_hash,
        adapter_weights_file=weights_rel,
        adapter_weights_sha256=file_sha256(staging / weights_rel),
        optimizer_state_file="optimizer.pt",
        optimizer_state_sha256=file_sha256(opt_p),
        scheduler_state_file="scheduler.json",
        scheduler_state_sha256=file_sha256(sch_p),
        rng_state_file="rng_state.pt",
        rng_state_sha256=file_sha256(rng_p),
        data_cursor=data_cursor,
        exposure_count=exposure_count,
        best_val_metric=best_val_metric,
    )


def save_lora_ckpt(
    ckpt_dir: Path,
    *,
    model: Any,
    optimizer: Any,
    scheduler_state: dict[str, Any],
    rng: random.Random,
    global_step: int,
    epoch: int,
    data_cursor: int,
    exposure_count: int,
    dataset_hash: str,
    config_hash: str,
    best_val_metric: float | None,
) -> CheckpointMetadata:
    import torch

    def _writer(staging: Path) -> CheckpointMetadata:
        return _stage_lora_ckpt(
            staging,
            model,
            optimizer,
            scheduler_state,
            rng,
            global_step,
            epoch,
            data_cursor,
            exposure_count,
            dataset_hash,
            config_hash,
            best_val_metric,
            torch,
        )

    return commit_checkpoint_directory(ckpt_dir, _writer)


def restore_lora_ckpt(
    ckpt_dir: Path,
    model: Any,
    optimizer: Any,
    rng: random.Random,
    *,
    expected_dataset_hash: str,
    expected_config_hash: str,
) -> CheckpointMetadata:
    import torch
    from safetensors.torch import load_file

    meta = validate_resumable_checkpoint(ckpt_dir)
    if meta.dataset_hash != expected_dataset_hash:
        raise ValueError(f"Resume dataset_hash mismatch: {meta.dataset_hash} != {expected_dataset_hash}")
    if meta.config_hash != expected_config_hash:
        raise ValueError(f"Resume config_hash mismatch: {meta.config_hash} != {expected_config_hash}")

    state = load_file(str(ckpt_dir / meta.adapter_weights_file))
    _missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        from peft import set_peft_model_state_dict

        set_peft_model_state_dict(model, state)

    optimizer.load_state_dict(
        torch.load(ckpt_dir / str(meta.optimizer_state_file), map_location="cpu", weights_only=False)
    )
    rng_payload = torch.load(ckpt_dir / str(meta.rng_state_file), map_location="cpu", weights_only=False)
    rng.setstate(rng_payload["python_random"])
    np.random.set_state(rng_payload["numpy_random"])
    torch.set_rng_state(rng_payload["torch_cpu"])
    if torch.cuda.is_available() and rng_payload.get("torch_cuda"):
        torch.cuda.set_rng_state_all(rng_payload["torch_cuda"])
    return meta
