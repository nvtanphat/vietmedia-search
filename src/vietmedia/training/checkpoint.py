"""Resumable QLoRA checkpoint contract vs deployable adapter export."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.vietmedia.configuration.schemas import file_sha256

REQUIRED_RESUME_FIELDS = (
    "checkpoint_kind",
    "base_model_id",
    "base_model_revision",
    "global_step",
    "epoch",
    "dataset_hash",
    "config_hash",
    "adapter_weights_sha256",
    "optimizer_state_file",
    "scheduler_state_file",
    "rng_state_file",
)


@dataclass(frozen=True)
class CheckpointMetadata:
    checkpoint_kind: str  # "resumable_training" | "deployable_adapter"
    base_model_id: str
    base_model_revision: str
    global_step: int
    epoch: int
    dataset_hash: str
    config_hash: str
    adapter_weights_file: str
    adapter_weights_sha256: str
    optimizer_state_file: str | None = None
    scheduler_state_file: str | None = None
    rng_state_file: str | None = None
    data_cursor: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, ckpt_dir: Path) -> Path:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        out = ckpt_dir / "checkpoint_metadata.json"
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return out


def validate_resumable_checkpoint(ckpt_dir: Path) -> CheckpointMetadata:
    """Validate that a checkpoint directory is complete and safe to resume training from."""
    meta_path = ckpt_dir / "checkpoint_metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint metadata: {meta_path}")
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    if raw.get("checkpoint_kind") != "resumable_training":
        raise ValueError(
            f"Checkpoint is {raw.get('checkpoint_kind')!r}, not 'resumable_training' — cannot resume"
        )
    for key in REQUIRED_RESUME_FIELDS:
        if not raw.get(key) and raw.get(key) != 0:
            raise ValueError(f"Resumable checkpoint missing required field: {key}")
    adapter_path = ckpt_dir / raw["adapter_weights_file"]
    if not adapter_path.is_file():
        raise FileNotFoundError(f"Missing adapter weights: {adapter_path}")
    actual_sha = file_sha256(adapter_path)
    if actual_sha != raw["adapter_weights_sha256"]:
        raise ValueError(f"Adapter weights checksum mismatch in {ckpt_dir}")
    for state_key in ("optimizer_state_file", "scheduler_state_file", "rng_state_file"):
        state_file = ckpt_dir / str(raw[state_key])
        if not state_file.is_file():
            raise FileNotFoundError(f"Missing resumable state file ({state_key}): {state_file}")
    return CheckpointMetadata(**raw)
