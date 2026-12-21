"""Training engine, atomic checkpoint contracts, and QLoRA helpers."""
from .checkpoint import (
    CheckpointMetadata,
    atomic_write_text,
    commit_checkpoint_directory,
    validate_resumable_checkpoint,
)
from .engine import (
    TrainingRunResult,
    build_cosine_warmup_scheduler,
    run_training_loop,
    save_atomic_training_checkpoint,
)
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

from .unseen_corpus import (
    build_canonical_unseen_manifest,
    download_viinfographic_annotations,
)

__all__ = [
    "CheckpointMetadata",
    "SessionTimeBudget",
    "TrainingRunResult",
    "atomic_write_text",
    "build_canonical_unseen_manifest",
    "build_cosine_warmup_scheduler",
    "build_multimodal_sft_batch",
    "collect_per_device_vram",
    "commit_checkpoint_directory",
    "compute_config_hash",
    "compute_dataset_hash",
    "download_viinfographic_annotations",
    "evaluate_qa_subset",
    "extract_canonical_qa_pair",
    "load_jsonl",
    "resize_image_max_side",
    "resolve_image_path",
    "restore_resumable_checkpoint",
    "run_training_loop",
    "save_atomic_training_checkpoint",
    "save_resumable_checkpoint",
    "validate_resumable_checkpoint",
]
