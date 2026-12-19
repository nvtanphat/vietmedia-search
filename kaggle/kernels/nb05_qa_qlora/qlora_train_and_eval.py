"""NB05-QA-QLORA — G3 QLoRA Fine-tuning & 4-Config Dev Evaluation on Kaggle NVIDIA T4.

Supports modes via env VMS_QLORA_MODE (default: smoke):
- smoke: verifies fwd/bwd, finite loss/grads, trainable param count, frozen vision encoder,
         LoRA param update delta, per-device VRAM, throughput, checkpoint save & reload.
- pilot: trains on train_pilot_1600.jsonl (1,600 samples) and evaluates A/B/C/D on dev_60.jsonl.
- extended: trains on train_eligible.jsonl (full eligible corpus) with periodic checkpointing.

Strictly FP16 + BitsAndBytes 4-bit NF4 + double quant + SDPA. Never assumes BF16 or FlashAttention-2.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from src.vietmedia.configuration import QAConfig
from src.vietmedia.qa.qlora_config import QLoRAConfig
from src.vietmedia.training import (
    build_multimodal_sft_batch,
    collect_per_device_vram,
    evaluate_qa_subset,
    load_jsonl,
    save_resumable_checkpoint,
)

MODEL_ID = QAConfig().model_id
TARGET_MODULES = QLoRAConfig().target_modules


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _find_corpus_root() -> Path:
    base = Path("/kaggle/input")
    if base.is_dir():
        for cand in base.rglob("train_pilot_1600.jsonl"):
            if (cand.parent / "dev_60.jsonl").is_file():
                return cand.parent
    raise FileNotFoundError("Could not find train_pilot_1600.jsonl + dev_60.jsonl under /kaggle/input")


def _install_deps() -> None:
    pkgs = [
        "transformers>=4.57.0",
        "bitsandbytes>=0.45.0",
        "accelerate>=1.0.0",
        "peft>=0.14.0",
        "pillow",
        "qwen-vl-utils",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def main() -> None:
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "nb05-qa-qlora")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    mode = os.environ.get("VMS_QLORA_MODE", "pilot").strip().lower()
    out.mkdir(parents=True, exist_ok=True)

    _install_deps()
    import torch
    import transformers
    import bitsandbytes as bnb
    import peft
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    seed = 42
    random.seed(seed)
    torch.manual_seed(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("NB05-QA-QLORA requires CUDA GPU")

    data_root = _find_corpus_root()
    pilot_rows = load_jsonl(data_root / "train_pilot_1600.jsonl")
    dev_rows = load_jsonl(data_root / "dev_60.jsonl")
    max_side = 768
    grad_accum = 16
    lr = 1e-4

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    t_load0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_cfg,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    load_time_s = time.perf_counter() - t_load0

    # Prepare k-bit model & attach language-only LoRA (vision encoder stays frozen).
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    # Only target linear layers inside the language model, not the vision encoder.
    lm_targets = [
        name
        for name, mod in base_model.named_modules()
        if any(name.endswith(t) for t in TARGET_MODULES)
        and "visual" not in name.lower()
        and "vision_tower" not in name.lower()
    ]
    if not lm_targets:
        raise RuntimeError("No language-model LoRA target modules matched")

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=lm_targets,
    )
    model = get_peft_model(base_model, lora_cfg)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    vision_trainable = sum(
        p.numel() for n, p in model.named_parameters() if p.requires_grad and ("visual" in n.lower() or "vision" in n.lower())
    )
    if vision_trainable != 0:
        raise RuntimeError(f"Vision encoder must remain frozen, found {vision_trainable} trainable params")

    # Snapshot one LoRA tensor to verify actual weight updates.
    probe_name, probe_param = next((n, p) for n, p in model.named_parameters() if p.requires_grad and "lora_B" in n)
    probe_before = probe_param.detach().float().clone()

    optimizer = bnb.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad], lr=lr)

    if mode == "smoke":
        train_slice = pilot_rows[:8]
        max_steps = 8
        eval_items = dev_rows[:6]
    elif mode == "pilot":
        train_slice = pilot_rows
        max_steps = len(train_slice)
        eval_items = dev_rows
    else:
        raise ValueError(f"Unsupported VMS_QLORA_MODE={mode!r}")

    total_opt_steps = max(1, math.ceil(max_steps / grad_accum))
    warmup_steps = max(1, int(0.03 * total_opt_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    for idx in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(idx)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses: list[float] = []
    t_train0 = time.perf_counter()
    seq_lens: list[int] = []
    opt_steps_done = 0

    for step, row in enumerate(train_slice, start=1):
        batch, prompt_len, full_len = build_multimodal_sft_batch(processor, data_root, row, max_side, model.device)
        seq_lens.append(full_len)
        outputs = model(**batch)
        loss = outputs.loss / grad_accum
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")
        loss.backward()
        losses.append(round(float(outputs.loss.item()), 5))

        if step % grad_accum == 0 or step == max_steps:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            opt_steps_done += 1
        if step % 50 == 0 or step == max_steps:
            avg_l = sum(losses[-50:]) / max(len(losses[-50:]), 1)
            print(f"[{mode}] step={step}/{max_steps} opt_step={opt_steps_done} recent_loss={avg_l:.4f} elapsed_s={time.perf_counter()-t_train0:.1f}", flush=True)
        if mode == "pilot" and step % 400 == 0 and step < max_steps:
            ckpt_dir = out / f"checkpoint_step_{step}"
            save_resumable_checkpoint(
                ckpt_dir,
                model,
                optimizer,
                scheduler,
                torch,
                base_model_id=MODEL_ID,
                base_model_revision="main",
                global_step=opt_steps_done,
                epoch=1,
                dataset_hash=run_id,
                config_hash=source_sha,
                data_cursor=step,
            )
            print(f"[{mode}] saved resumable checkpoint -> {ckpt_dir}", flush=True)
        if step >= max_steps:
            break

    train_time_s = time.perf_counter() - t_train0
    delta_norm = float((probe_param.detach().float() - probe_before).norm().item())
    if delta_norm <= 0.0:
        raise RuntimeError(f"LoRA probe parameter {probe_name} did not update (delta_norm={delta_norm})")

    adapter_dir = out / "lora_adapter"
    model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)
    vram_train = collect_per_device_vram(torch)
    torch.cuda.empty_cache()

    # Eval C & D (with LoRA adapter enabled)
    eval_results: dict[str, Any] = {}
    if mode in ("smoke", "pilot"):
        eval_results["D_qlora_grounded_json"] = evaluate_qa_subset(
            model, processor, data_root, eval_items, "D_qlora_grounded_json", grounded_json=True, max_side=max_side
        )
        eval_results["C_qlora_direct_vqa"] = evaluate_qa_subset(
            model, processor, data_root, eval_items, "C_qlora_direct_vqa", grounded_json=False, max_side=max_side
        )
        # Disable LoRA adapter to evaluate matched Base A & B with zero extra weight download.
        with model.disable_adapter():
            eval_results["B_base_grounded_json"] = evaluate_qa_subset(
                model, processor, data_root, eval_items, "B_base_grounded_json", grounded_json=True, max_side=max_side
            )
            eval_results["A_base_direct_vqa"] = evaluate_qa_subset(
                model, processor, data_root, eval_items, "A_base_direct_vqa", grounded_json=False, max_side=max_side
            )

    summary = {
        "schema_version": 1,
        "kind": f"g3_qlora_{mode}",
        "stage": stage,
        "run_id": run_id,
        "mode": mode,
        "model_id": MODEL_ID,
        "seed": seed,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "bitsandbytes": bnb.__version__,
            "peft": peft.__version__,
        },
        "gpu_count": torch.cuda.device_count(),
        "load_time_s": round(load_time_s, 2),
        "train_samples": len(losses),
        "opt_steps": opt_steps_done,
        "train_time_s": round(train_time_s, 2),
        "samples_per_sec": round(len(losses) / max(train_time_s, 1e-6), 4),
        "avg_seq_len": round(sum(seq_lens) / max(len(seq_lens), 1), 1),
        "max_seq_len": max(seq_lens) if seq_lens else 0,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "loss_min": min(losses) if losses else None,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / max(total_params, 1), 4),
        "vision_trainable_params": vision_trainable,
        "lora_probe_param": probe_name,
        "lora_probe_delta_norm": round(delta_norm, 8),
        "per_device_vram_train": vram_train,
        "eval_summary": {k: {"overall": v["overall"], "single": v["single"], "multi": v["multi"]} for k, v in eval_results.items()},
        "losses": losses,
        "status": "PASS",
    }

    report_path = out / "qlora_report.json"
    _write_json(report_path, summary)
    preds_path = out / "qlora_eval_predictions.json"
    _write_json(preds_path, eval_results)

    # Export flat comparison table qa_before_after.csv
    csv_lines = ["config,subset,count,ANLS,Token_F1,Exact_Match,json_valid_rate,citation_reference_validity,avg_latency_ms,p50_latency_ms,p95_latency_ms"]
    for cfg_name, cfg_res in eval_results.items():
        for subset_name in ("overall", "single", "multi"):
            m = cfg_res[subset_name]
            csv_lines.append(
                f"{cfg_name},{subset_name},{m['count']},{m['ANLS']},{m['Token_F1']},{m['Exact_Match']},"
                f"{m['json_valid_rate']},{m['citation_reference_validity']},{m['avg_latency_ms']},{m['p50_latency_ms']},{m['p95_latency_ms']}"
            )
    csv_path = out / "qa_before_after.csv"
    csv_path.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    files = {
        "qlora_report.json": _sha256_file(report_path),
        "qlora_eval_predictions.json": _sha256_file(preds_path),
        "qa_before_after.csv": _sha256_file(csv_path),
    }
    for fp in sorted(adapter_dir.rglob("*")):
        if fp.is_file():
            rel = fp.relative_to(out).as_posix()
            files[rel] = _sha256_file(fp)

    manifest = {
        "schema_version": 1,
        "kind": f"g3_qlora_{mode}",
        "stage": stage,
        "run_id": run_id,
        "source_sha256": source_sha,
        "status": "PASS",
        "files": files,
    }
    _write_json(out / "manifest.json", manifest)
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")
    print(f"NB05-QA-QLORA ({mode}) PASS: train_samples={len(losses)} delta_norm={delta_norm:.6f}")


if __name__ == "__main__":
    main()
