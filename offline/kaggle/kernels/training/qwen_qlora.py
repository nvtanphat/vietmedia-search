"""Canonical thin Kaggle entrypoint for Qwen3-VL-8B-Instruct QLoRA training.

Delegates ALL training loop logic, cosine LR scheduling, atomic whole-directory
checkpointing, exact resume, and graceful wall-clock stopping to:
  offline.training.engine.run_training_loop

Modes via env VMS_TRAIN_MODE:
  - fresh:        initialize new LoRA adapter from base model
  - warm_start:   initialize trainable LoRA from VMS_WARMSTART_ADAPTER (verified SHA-256)
  - exact_resume: resume optimizer, scheduler, RNG, cursor, and exposure from VMS_RESUME_CKPT

Zero hardcoded run IDs, adapter SHAs, or sample counts.
"""

from __future__ import annotations

import hashlib
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from offline.training import (
    SessionTimeBudget,
    build_canonical_unseen_manifest,
    build_cosine_warmup_scheduler,
    build_multimodal_sft_batch,
    collect_per_device_vram,
    compute_config_hash,
    compute_dataset_hash,
    download_viinfographic_annotations,
    load_jsonl,
    run_training_loop,
)
from offline.training.qlora_config import QLoRAConfig
from offline.training.qlora_model import load_qlora_model, write_qlora_outputs
from src.vietmedia.config import QAConfig


def _install_deps() -> None:
    pkgs = [
        "transformers>=4.57.0",
        "bitsandbytes>=0.45.0",
        "accelerate>=1.0.0",
        "peft>=0.14.0",
        "huggingface_hub>=0.27.0",
        "pillow",
        "qwen-vl-utils",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def _find_manifest(name: str) -> Path:
    explicit = os.environ.get("VMS_CORPUS_ROOT", "").strip()
    if explicit:
        cand = Path(explicit) / name
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"Expected {name} under VMS_CORPUS_ROOT={explicit}")
    for cand in sorted(Path("/kaggle/input").rglob(name)):
        return cand
    raise FileNotFoundError(f"Could not locate {name} under /kaggle/input")


def _load_qlora_dataset(
    out_dir: Path, train_split_name: str, manifest_name: str, max_samples_env: str
) -> tuple[Path, Path, str, list[dict[str, Any]], str]:
    reconstruct_unseen = os.environ.get("VMS_RECONSTRUCT_UNSEEN", "0").strip().lower() in ("1", "true", "yes")
    if reconstruct_unseen:
        hf_root = Path("/tmp/viinfographic_full")
        raw_dir = download_viinfographic_annotations(hf_root, include_images=True)
        manifest_path, _ = build_canonical_unseen_manifest(
            raw_dir,
            _find_manifest("dev_60.jsonl"),
            _find_manifest("train_pilot_1600.jsonl"),
            out_dir / "_canonical_manifest",
        )
        data_root, image_root, train_split_name = manifest_path.parent, hf_root, "unseen_remaining.jsonl"
    else:
        manifest_path = _find_manifest(manifest_name)
        data_root = image_root = manifest_path.parent
    dataset_hash = compute_dataset_hash(manifest_path)
    all_rows = load_jsonl(data_root / train_split_name)
    limit = int(max_samples_env) if max_samples_env else len(all_rows)
    dataset = all_rows[: max(1, min(limit, len(all_rows)))]
    ordered_qid_sha = hashlib.sha256("\n".join(str(r["question_id"]) for r in dataset).encode("utf-8")).hexdigest()
    return manifest_path, image_root, dataset_hash, dataset, ordered_qid_sha


def _build_effective_qlora_config(
    qa_cfg: QAConfig,
    qlora_cfg: QLoRAConfig,
    train_split: str,
    ordered_qid_sha: str,
    n_samples: int,
    params: dict[str, Any],
) -> dict[str, Any]:
    return {
        "base_model_id": qa_cfg.model_id,
        "base_model_revision": qa_cfg.model_revision,
        "train_split": train_split,
        "ordered_qid_sha256": ordered_qid_sha,
        "train_samples": n_samples,
        "seed": params["seed"],
        "lr": params["lr"],
        "grad_accum": params["grad_accum"],
        "lora_r": qlora_cfg.lora_r,
        "lora_alpha": qlora_cfg.lora_alpha,
        "lora_dropout": qlora_cfg.lora_dropout,
        "dynamic_resolution": params["dynamic_res"],
        "total_pixel_budget": params["pixel_budget"] if params["dynamic_res"] else None,
        "max_image_side": qa_cfg.max_image_side,
    }


def _make_qlora_callbacks(
    qa_cfg: QAConfig, model: Any, processor: Any, image_root: Path, params: dict[str, Any]
) -> tuple[Any, Any]:
    def _loss_fn(row: dict[str, Any]) -> Any:
        batch = build_multimodal_sft_batch(
            processor,
            image_root,
            row,
            qa_cfg.max_image_side,
            model.device,
            dynamic_resolution=params["dynamic_res"],
            total_pixel_budget=params["pixel_budget"],
        )[0]
        return model(**batch).loss

    def _weights_writer(staging_dir: Path) -> str:
        model.save_pretrained(str(staging_dir))
        return (
            "adapter_model.safetensors"
            if (staging_dir / "adapter_model.safetensors").is_file()
            else "adapter_model.bin"
        )

    return _loss_fn, _weights_writer


def _build_qlora_loop_kw(
    qa_cfg: QAConfig,
    model_ctx: tuple[Any, Any, Any, Any, list[Any]],
    data_ctx: tuple[list[dict[str, Any]], Path, Path, Path | None],
    hashes: tuple[str, str, str],
    params: dict[str, Any],
    session_start: float,
    torch_mod: Any,
) -> dict[str, Any]:
    model, processor, optimizer, scheduler, trainable = model_ctx
    dataset, image_root, out_dir, resume_ckpt_dir = data_ctx
    dataset_hash, config_hash, ordered_qid_sha = hashes
    loss_fn, weights_writer = _make_qlora_callbacks(qa_cfg, model, processor, image_root, params)
    budget = SessionTimeBudget(
        max_seconds=float(os.environ.get("VMS_MAX_WALL_CLOCK_S", "28800")),
        safety_margin_seconds=float(os.environ.get("VMS_STOP_MARGIN_S", "1200")),
        start_time=session_start,
    )
    return dict(
        dataset=dataset,
        loss_fn=loss_fn,
        weights_writer=weights_writer,
        trainable_params=trainable,
        optimizer=optimizer,
        scheduler=scheduler,
        torch_mod=torch_mod,
        out_dir=out_dir,
        base_model_id=qa_cfg.model_id,
        base_model_revision=qa_cfg.model_revision,
        dataset_hash=dataset_hash,
        config_hash=config_hash,
        grad_accum=params["grad_accum"],
        ckpt_every=params["ckpt_every"],
        resume_ckpt_dir=resume_ckpt_dir,
        time_budget=budget,
        manifest_ordered_qid_sha256=ordered_qid_sha,
    )


def _run_qlora_session(
    qa_cfg: QAConfig,
    model: Any,
    processor: Any,
    dataset: list[dict[str, Any]],
    image_root: Path,
    out_dir: Path,
    hashes: tuple[str, str, str],
    resume_ckpt_dir: Path | None,
    params: dict[str, Any],
    session_start: float,
    torch_mod: Any,
) -> Any:
    import bitsandbytes as bnb

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.PagedAdamW8bit(trainable, lr=params["lr"])
    steps = max(1, math.ceil(len(dataset) / params["grad_accum"]))
    scheduler = build_cosine_warmup_scheduler(torch_mod, optimizer, total_opt_steps=steps, warmup_ratio=0.05)
    model.train()
    model.config.use_cache = False
    loop_kw = _build_qlora_loop_kw(
        qa_cfg,
        (model, processor, optimizer, scheduler, trainable),
        (dataset, image_root, out_dir, resume_ckpt_dir),
        hashes,
        params,
        session_start,
        torch_mod,
    )
    return run_training_loop(**loop_kw)


def _execute_qlora_run(
    qa_cfg: QAConfig,
    qlora_cfg: QLoRAConfig,
    train_mode: str,
    out_dir: Path,
    meta: tuple[str, str, str],
    params: dict[str, Any],
    session_start: float,
) -> None:
    import torch

    run_id, stage, source_sha = meta
    random.seed(params["seed"])
    torch.manual_seed(params["seed"])
    train_split = os.environ.get("VMS_TRAIN_JSONL", "unseen_remaining.jsonl").strip()
    m_name, m_max = (
        os.environ.get("VMS_MANIFEST_JSON", "canonical_manifest.json").strip(),
        os.environ.get("VMS_MAX_TRAIN_SAMPLES", "").strip(),
    )
    _, image_root, dataset_hash, dataset, ordered_qid_sha = _load_qlora_dataset(out_dir, train_split, m_name, m_max)
    eff_cfg = _build_effective_qlora_config(qa_cfg, qlora_cfg, train_split, ordered_qid_sha, len(dataset), params)
    config_hash = compute_config_hash(eff_cfg)
    processor, model, resume_ckpt_dir = load_qlora_model(qa_cfg, qlora_cfg, train_mode, torch)
    if any(p.requires_grad and ("visual" in n.lower() or "vision" in n.lower()) for n, p in model.named_parameters()):
        raise RuntimeError("Vision encoder must remain frozen")
    hashes = (dataset_hash, config_hash, ordered_qid_sha)
    result = _run_qlora_session(
        qa_cfg, model, processor, dataset, image_root, out_dir, hashes, resume_ckpt_dir, params, session_start, torch
    )
    write_qlora_outputs(
        out_dir,
        (run_id, stage, source_sha, *hashes),
        eff_cfg,
        result,
        collect_per_device_vram(torch),
        session_start,
        torch,
    )


def main() -> None:
    session_start = time.perf_counter()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    meta = (os.environ["VMS_RUN_ID"], os.environ.get("VMS_STAGE", "qa-qlora"), os.environ["VMS_SOURCE_SHA256"])
    out_dir = Path(os.environ["VMS_OUTPUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    train_mode = os.environ.get("VMS_TRAIN_MODE", "fresh").strip().lower()
    if train_mode not in ("fresh", "warm_start", "exact_resume"):
        raise ValueError(f"Unsupported VMS_TRAIN_MODE={train_mode!r}")
    qa_cfg, qlora_cfg = QAConfig(), QLoRAConfig()
    params = {
        "seed": int(os.environ.get("VMS_SEED", str(qlora_cfg.seed))),
        "lr": float(os.environ.get("VMS_LR", str(qlora_cfg.learning_rate))),
        "grad_accum": int(os.environ.get("VMS_GRAD_ACCUM", str(qlora_cfg.gradient_accumulation_steps))),
        "ckpt_every": int(os.environ.get("VMS_CKPT_EVERY", "800")),
        "dynamic_res": os.environ.get("VMS_DYNAMIC_RESOLUTION", "0").strip().lower() in ("1", "true", "yes"),
        "pixel_budget": int(os.environ.get("VMS_TOTAL_PIXEL_BUDGET", str(qa_cfg.total_pixel_budget))),
    }
    _install_deps()
    _execute_qlora_run(qa_cfg, qlora_cfg, train_mode, out_dir, meta, params, session_start)


if __name__ == "__main__":
    main()
