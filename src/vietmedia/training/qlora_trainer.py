"""Reusable QLoRA utilities and checkpoint/VRAM helpers for Qwen3-VL-8B-Instruct on T4."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.vietmedia.configuration.schemas import file_sha256
from src.vietmedia.training.checkpoint import CheckpointMetadata


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def resize_image_max_side(img: Any, max_side: int = 768) -> Any:
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    scale = max_side / max(w, h)
    return img.resize((max(1, int(w * scale)), max(1, int(h * scale))))


def collect_per_device_vram(torch_mod: Any) -> dict[str, dict[str, Any]]:
    devices: dict[str, dict[str, Any]] = {}
    for idx in range(torch_mod.cuda.device_count()):
        devices[f"cuda:{idx}"] = {
            "name": torch_mod.cuda.get_device_name(idx),
            "max_allocated_mb": round(torch_mod.cuda.max_memory_allocated(idx) / (1024 * 1024), 1),
            "max_reserved_mb": round(torch_mod.cuda.max_memory_reserved(idx) / (1024 * 1024), 1),
        }
    return devices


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
) -> CheckpointMetadata:
    """Save a truly resumable QLoRA checkpoint (adapter + optimizer + scheduler + RNG state)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))

    # Locate primary saved adapter weights file
    weights_file = "adapter_model.safetensors"
    if not (ckpt_dir / weights_file).is_file():
        weights_file = "adapter_model.bin"
    weights_path = ckpt_dir / weights_file
    if not weights_path.is_file():
        raise FileNotFoundError(f"Saved adapter weights not found in {ckpt_dir}")

    opt_file = "optimizer.pt"
    sched_file = "scheduler.pt"
    rng_file = "rng.pt"
    torch_mod.save(optimizer.state_dict(), ckpt_dir / opt_file)
    torch_mod.save(scheduler.state_dict(), ckpt_dir / sched_file)
    rng_state = {
        "torch_cpu": torch_mod.get_rng_state(),
        "torch_cuda": torch_mod.cuda.get_rng_state_all() if torch_mod.cuda.is_available() else [],
    }
    torch_mod.save(rng_state, ckpt_dir / rng_file)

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
        scheduler_state_file=sched_file,
        rng_state_file=rng_file,
        data_cursor=data_cursor,
    )
    meta.save(ckpt_dir)
    return meta
