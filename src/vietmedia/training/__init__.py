"""Training utilities and checkpoint contracts."""
from .checkpoint import CheckpointMetadata, atomic_write_text, validate_resumable_checkpoint
from .qlora_trainer import (
    SessionTimeBudget,
    build_multimodal_sft_batch,
    collect_per_device_vram,
    compute_config_hash,
    compute_dataset_hash,
    evaluate_qa_subset,
    extract_canonical_qa_pair,
    load_jsonl,
    resize_image_max_side,
    resolve_image_path,
    restore_resumable_checkpoint,
    save_resumable_checkpoint,
)

__all__ = [
    "CheckpointMetadata",
    "SessionTimeBudget",
    "atomic_write_text",
    "build_multimodal_sft_batch",
    "collect_per_device_vram",
    "compute_config_hash",
    "compute_dataset_hash",
    "evaluate_qa_subset",
    "extract_canonical_qa_pair",
    "load_jsonl",
    "resize_image_max_side",
    "resolve_image_path",
    "restore_resumable_checkpoint",
    "save_resumable_checkpoint",
    "validate_resumable_checkpoint",
]
