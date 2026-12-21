"""Canonical thin Kaggle entrypoint for Qwen3-VL-8B-Instruct QLoRA training.

Delegates ALL training loop logic, cosine LR scheduling, atomic whole-directory
checkpointing, exact resume, and graceful wall-clock stopping to:
  src.vietmedia.training.engine.run_training_loop

Modes via env VMS_TRAIN_MODE:
  - fresh:        initialize new LoRA adapter from base model
  - warm_start:   initialize trainable LoRA from VMS_WARMSTART_ADAPTER (verified SHA-256)
  - exact_resume: resume optimizer, scheduler, RNG, cursor, and exposure from VMS_RESUME_CKPT

Zero hardcoded run IDs, adapter SHAs, or sample counts.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from src.vietmedia.configuration import QAConfig
from src.vietmedia.qa.qlora_config import QLoRAConfig
from src.vietmedia.training import (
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


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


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


def main() -> None:
    session_start = time.perf_counter()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "nb05-qa-qlora")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out_dir = Path(os.environ["VMS_OUTPUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_mode = os.environ.get("VMS_TRAIN_MODE", "fresh").strip().lower()
    if train_mode not in ("fresh", "warm_start", "exact_resume"):
        raise ValueError(f"Unsupported VMS_TRAIN_MODE={train_mode!r}")

    qa_cfg = QAConfig()
    qlora_cfg = QLoRAConfig()
    seed = int(os.environ.get("VMS_SEED", str(qlora_cfg.seed)))
    lr = float(os.environ.get("VMS_LR", str(qlora_cfg.learning_rate)))
    grad_accum = int(os.environ.get("VMS_GRAD_ACCUM", str(qlora_cfg.gradient_accumulation_steps)))
    ckpt_every = int(os.environ.get("VMS_CKPT_EVERY", "800"))
    max_samples_env = os.environ.get("VMS_MAX_TRAIN_SAMPLES", "").strip()
    train_split_name = os.environ.get("VMS_TRAIN_JSONL", "unseen_remaining.jsonl").strip()
    manifest_name = os.environ.get("VMS_MANIFEST_JSON", "canonical_manifest.json").strip()
    max_wall_s = float(os.environ.get("VMS_MAX_WALL_CLOCK_S", "28800"))
    safety_margin_s = float(os.environ.get("VMS_STOP_MARGIN_S", "1200"))
    dynamic_res = os.environ.get("VMS_DYNAMIC_RESOLUTION", "0").strip().lower() in ("1", "true", "yes")
    pixel_budget = int(os.environ.get("VMS_TOTAL_PIXEL_BUDGET", str(qa_cfg.total_pixel_budget)))
    warmstart_env = os.environ.get("VMS_WARMSTART_ADAPTER", "").strip()
    warmstart_sha = os.environ.get("VMS_WARMSTART_SHA256", "").strip()
    resume_env = os.environ.get("VMS_RESUME_CKPT", "").strip()

    _install_deps()
    import bitsandbytes as bnb
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    random.seed(seed)
    torch.manual_seed(seed)

    reconstruct_unseen = os.environ.get("VMS_RECONSTRUCT_UNSEEN", "0").strip().lower() in ("1", "true", "yes")
    if reconstruct_unseen:
        dev60_path = _find_manifest("dev_60.jsonl")
        pilot_path = _find_manifest("train_pilot_1600.jsonl")
        hf_root = Path("/tmp/viinfographic_full")
        raw_dir = download_viinfographic_annotations(hf_root, include_images=True)
        image_root = hf_root
        manifest_path, built_manifest = build_canonical_unseen_manifest(
            raw_dir,
            dev60_path,
            pilot_path,
            out_dir / "_canonical_manifest",
        )
        data_root = manifest_path.parent
        train_split_name = "unseen_remaining.jsonl"
        print(f"[train_qlora] reconstructed canonical manifest counts={built_manifest['counts']}", flush=True)
    else:
        manifest_path = _find_manifest(manifest_name)
        data_root = manifest_path.parent
        image_root = data_root
    dataset_hash = compute_dataset_hash(manifest_path)
    all_rows = load_jsonl(data_root / train_split_name)
    limit = int(max_samples_env) if max_samples_env else len(all_rows)
    dataset = all_rows[: max(1, min(limit, len(all_rows)))]
    ordered_qid_sha = hashlib.sha256("\n".join(str(r["question_id"]) for r in dataset).encode("utf-8")).hexdigest()

    effective_config = {
        "base_model_id": qa_cfg.model_id,
        "base_model_revision": qa_cfg.model_revision,
        "train_split": train_split_name,
        "ordered_qid_sha256": ordered_qid_sha,
        "train_samples": len(dataset),
        "seed": seed,
        "lr": lr,
        "grad_accum": grad_accum,
        "lora_r": qlora_cfg.lora_r,
        "lora_alpha": qlora_cfg.lora_alpha,
        "lora_dropout": qlora_cfg.lora_dropout,
        "dynamic_resolution": dynamic_res,
        "total_pixel_budget": pixel_budget if dynamic_res else None,
        "max_image_side": qa_cfg.max_image_side,
    }
    config_hash = compute_config_hash(effective_config)

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    n_gpus = torch.cuda.device_count()
    print(f"[train_qlora] cuda_devices={n_gpus} dynamic_res={dynamic_res} train_mode={train_mode}", flush=True)
    processor = AutoProcessor.from_pretrained(qa_cfg.model_id, revision=qa_cfg.processor_revision)
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        qa_cfg.model_id,
        revision=qa_cfg.model_revision,
        quantization_config=bnb_cfg,
        dtype=torch.float16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    if hasattr(base_model, "hf_device_map"):
        from collections import Counter

        print(f"[train_qlora] hf_device_map_counts={dict(Counter(str(v) for v in base_model.hf_device_map.values()))}", flush=True)
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)

    resume_ckpt_dir: Path | None = None
    if train_mode == "exact_resume":
        if not resume_env:
            raise ValueError("exact_resume requires VMS_RESUME_CKPT")
        resume_ckpt_dir = Path(resume_env)
        model = PeftModel.from_pretrained(base_model, str(resume_ckpt_dir), is_trainable=True)
    elif train_mode == "warm_start":
        if not warmstart_env:
            raise ValueError("warm_start requires VMS_WARMSTART_ADAPTER")
        ws_path = Path(warmstart_env)
        if warmstart_sha and _sha256_file(ws_path) != warmstart_sha:
            raise ValueError(f"Warm-start adapter SHA mismatch for {ws_path}")
        model = PeftModel.from_pretrained(base_model, str(ws_path.parent), is_trainable=True)
    else:
        lm_targets = [
            name
            for name, _ in base_model.named_modules()
            if any(name.endswith(t) for t in qlora_cfg.target_modules)
            and "visual" not in name.lower()
            and "vision_tower" not in name.lower()
        ]
        lora_cfg = LoraConfig(
            r=qlora_cfg.lora_r,
            lora_alpha=qlora_cfg.lora_alpha,
            lora_dropout=qlora_cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=lm_targets,
        )
        model = get_peft_model(base_model, lora_cfg)

    vision_trainable = sum(
        p.numel() for n, p in model.named_parameters() if p.requires_grad and ("visual" in n.lower() or "vision" in n.lower())
    )
    if vision_trainable != 0:
        raise RuntimeError(f"Vision encoder must remain frozen, found {vision_trainable} trainable params")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=lr)
    total_opt_steps = max(1, math.ceil(len(dataset) / grad_accum))
    scheduler = build_cosine_warmup_scheduler(torch, optimizer, total_opt_steps=total_opt_steps, warmup_ratio=0.05)

    def _loss_fn(row: dict[str, Any]) -> Any:
        batch, _, _ = build_multimodal_sft_batch(
            processor,
            image_root,
            row,
            qa_cfg.max_image_side,
            model.device,
            dynamic_resolution=dynamic_res,
            total_pixel_budget=pixel_budget,
        )
        return model(**batch).loss

    def _weights_writer(staging_dir: Path) -> str:
        model.save_pretrained(str(staging_dir))
        if (staging_dir / "adapter_model.safetensors").is_file():
            return "adapter_model.safetensors"
        return "adapter_model.bin"

    # CRITICAL: from_pretrained() leaves the model in eval() mode, which silently disables
    # gradient checkpointing and blows up activation VRAM on Tesla T4!
    model.train()
    model.config.use_cache = False
    budget = SessionTimeBudget(max_seconds=max_wall_s, safety_margin_seconds=safety_margin_s, start_time=session_start)
    result = run_training_loop(
        dataset=dataset,
        loss_fn=_loss_fn,
        weights_writer=_weights_writer,
        trainable_params=trainable_params,
        optimizer=optimizer,
        scheduler=scheduler,
        torch_mod=torch,
        out_dir=out_dir,
        base_model_id=qa_cfg.model_id,
        base_model_revision=qa_cfg.model_revision,
        dataset_hash=dataset_hash,
        config_hash=config_hash,
        grad_accum=grad_accum,
        ckpt_every=ckpt_every,
        resume_ckpt_dir=resume_ckpt_dir,
        time_budget=budget,
        manifest_ordered_qid_sha256=ordered_qid_sha,
    )
    vram = collect_per_device_vram(torch)
    report = {
        "schema_version": 2,
        "kind": "canonical_qlora_training",
        "stage": stage,
        "run_id": run_id,
        "status": result.status,
        "core_sha256": os.environ.get("VMS_CORE_SHA256"),
        "dataset_hash": dataset_hash,
        "config_hash": config_hash,
        "ordered_qid_sha256": ordered_qid_sha,
        "effective_config": effective_config,
        "opt_steps": result.opt_steps,
        "data_cursor": result.data_cursor,
        "exposure_count": result.exposure_count,
        "best_val_metric": result.best_val_metric,
        "elapsed_s": round(time.perf_counter() - session_start, 2),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "per_device_vram": vram,
        "losses": result.losses,
    }
    rp = out_dir / "train_report.json"
    _write_json(rp, report)
    files: dict[str, str] = {"train_report.json": _sha256_file(rp)}
    for ckpt_dir in sorted(out_dir.glob("checkpoint_*")):
        if ckpt_dir.is_dir():
            for fp in sorted(ckpt_dir.rglob("*")):
                if fp.is_file():
                    files[fp.relative_to(out_dir).as_posix()] = _sha256_file(fp)
    _write_json(
        out_dir / "manifest.json",
        {
            "schema_version": 2,
            "kind": "canonical_qlora_training",
            "stage": stage,
            "run_id": run_id,
            "source_sha256": source_sha,
            "dataset_hash": dataset_hash,
            "config_hash": config_hash,
            "status": result.status,
            "files": files,
        },
    )
    (out_dir / "SUCCESS").write_text(f"{run_id}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
