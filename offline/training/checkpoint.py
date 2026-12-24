"""Atomic whole-directory resumable checkpoint transaction (v2) with full SHA-256 verification."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.vietmedia.config import file_sha256

REQUIRED_RESUME_FIELDS = (
    "checkpoint_kind",
    "base_model_id",
    "base_model_revision",
    "global_step",
    "epoch",
    "dataset_hash",
    "config_hash",
    "adapter_weights_file",
    "adapter_weights_sha256",
    "optimizer_state_file",
    "scheduler_state_file",
    "rng_state_file",
)


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> Path:
    """Write text atomically via same-directory temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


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
    schema_version: int = 2
    optimizer_state_file: str | None = None
    optimizer_state_sha256: str | None = None
    scheduler_state_file: str | None = None
    scheduler_state_sha256: str | None = None
    rng_state_file: str | None = None
    rng_state_sha256: str | None = None
    data_cursor: int = 0
    exposure_count: int = 0
    best_val_metric: float | None = None
    manifest_ordered_qid_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, ckpt_dir: Path) -> Path:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        return atomic_write_text(
            ckpt_dir / "checkpoint_metadata.json",
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
        )


def commit_checkpoint_directory(
    ckpt_dir: Path,
    stage_writer: Callable[[Path], CheckpointMetadata],
) -> CheckpointMetadata:
    """Whole-directory atomic checkpoint transaction.

    1. Writes all artifacts into a sibling staging directory.
    2. Saves checkpoint_metadata.json and verifies every file + SHA-256 checksum.
    3. Writes COMPLETE marker.
    4. Atomically swaps staging directory into ckpt_dir (cleans staging on any failure).
    """
    ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{ckpt_dir.name}.staging-", dir=str(ckpt_dir.parent)))
    backup: Path | None = None
    try:
        meta = stage_writer(staging)
        meta.save(staging)
        # Validate staging BEFORE exposing ckpt_dir!
        validate_resumable_checkpoint(staging)
        atomic_write_text(staging / "COMPLETE", f"step={meta.global_step} cursor={meta.data_cursor}\n")
        if ckpt_dir.exists():
            backup = Path(tempfile.mkdtemp(prefix=f".{ckpt_dir.name}.old-", dir=str(ckpt_dir.parent)))
            backup.rmdir()
            os.replace(ckpt_dir, backup)
        os.replace(staging, ckpt_dir)
        if backup is not None and backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
        return meta
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        if backup is not None and backup.exists() and not ckpt_dir.exists():
            os.replace(backup, ckpt_dir)
        raise


def _verify_resume_state_files(ckpt_dir: Path, raw: dict[str, Any]) -> None:
    schema_ver = int(raw.get("schema_version", 1))
    for state_key, sha_key in (
        ("optimizer_state_file", "optimizer_state_sha256"),
        ("scheduler_state_file", "scheduler_state_sha256"),
        ("rng_state_file", "rng_state_sha256"),
    ):
        state_file = ckpt_dir / str(raw[state_key])
        if not state_file.is_file():
            raise FileNotFoundError(f"Missing resumable state file ({state_key}): {state_file}")
        expected_sha = raw.get(sha_key)
        if schema_ver >= 2 and not expected_sha:
            raise ValueError(f"Schema v2 checkpoint missing required checksum field: {sha_key}")
        if expected_sha and file_sha256(state_file) != expected_sha:
            raise ValueError(f"State file checksum mismatch for {state_key} in {ckpt_dir}")


def validate_resumable_checkpoint(ckpt_dir: Path) -> CheckpointMetadata:
    """Validate completeness and SHA-256 integrity of every state file in a resumable checkpoint."""
    meta_path = ckpt_dir / "checkpoint_metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint metadata: {meta_path}")
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    if raw.get("checkpoint_kind") != "resumable_training":
        raise ValueError(f"Checkpoint is {raw.get('checkpoint_kind')!r}, not 'resumable_training' — cannot resume")
    for key in REQUIRED_RESUME_FIELDS:
        if not raw.get(key) and raw.get(key) != 0:
            raise ValueError(f"Resumable checkpoint missing required field: {key}")
    adapter_path = ckpt_dir / raw["adapter_weights_file"]
    if not adapter_path.is_file():
        raise FileNotFoundError(f"Missing adapter weights: {adapter_path}")
    if file_sha256(adapter_path) != raw["adapter_weights_sha256"]:
        raise ValueError(f"Adapter weights checksum mismatch in {ckpt_dir}")
    _verify_resume_state_files(ckpt_dir, raw)
    return CheckpointMetadata(**raw)
