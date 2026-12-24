"""Model and LoRA adapter setup helpers for Qwen3-VL QLoRA training."""

from __future__ import annotations

import os
import platform
import time
from pathlib import Path
from typing import Any

from offline.evaluation import sha256_file, write_json
from offline.training.qlora_config import QLoRAConfig
from src.vietmedia.config import QAConfig


def select_lm_lora_targets(base_model: Any, target_modules: tuple[str, ...]) -> list[str]:
    """Select language-model linear module names while excluding vision towers."""
    return [
        name
        for name, _ in base_model.named_modules()
        if "visual" not in name.lower()
        and "vision_tower" not in name.lower()
        and any(name.endswith(t) for t in target_modules)
    ]


def attach_qlora_adapter(base_model: Any, qlora_cfg: QLoRAConfig, train_mode: str) -> tuple[Any, Path | None]:
    """Attach a fresh, warm-started, or resumed LoRA adapter to the quantized base model."""
    from peft import LoraConfig, PeftModel, get_peft_model

    if train_mode == "exact_resume":
        resume_env = os.environ.get("VMS_RESUME_CKPT", "").strip()
        if not resume_env:
            raise ValueError("exact_resume requires VMS_RESUME_CKPT")
        ckpt_dir = Path(resume_env)
        return PeftModel.from_pretrained(base_model, str(ckpt_dir), is_trainable=True), ckpt_dir
    if train_mode == "warm_start":
        ws_env, ws_sha = (
            os.environ.get("VMS_WARMSTART_ADAPTER", "").strip(),
            os.environ.get("VMS_WARMSTART_SHA256", "").strip(),
        )
        if not ws_env:
            raise ValueError("warm_start requires VMS_WARMSTART_ADAPTER")
        ws_path = Path(ws_env)
        if ws_sha and sha256_file(ws_path) != ws_sha:
            raise ValueError(f"Warm-start adapter SHA mismatch for {ws_path}")
        return PeftModel.from_pretrained(base_model, str(ws_path.parent), is_trainable=True), None
    lm_targets = select_lm_lora_targets(base_model, qlora_cfg.target_modules)
    cfg = LoraConfig(
        r=qlora_cfg.lora_r,
        lora_alpha=qlora_cfg.lora_alpha,
        lora_dropout=qlora_cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=lm_targets,
    )
    return get_peft_model(base_model, cfg), None


def load_qlora_model(
    qa_cfg: QAConfig, qlora_cfg: QLoRAConfig, train_mode: str, torch_mod: Any
) -> tuple[Any, Any, Path | None]:
    """Load 4-bit NF4 Qwen3-VL base model, processor, and trainable LoRA adapter."""
    from peft import prepare_model_for_kbit_training
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch_mod.float16,
        bnb_4bit_use_double_quant=True,
    )
    processor = AutoProcessor.from_pretrained(qa_cfg.model_id, revision=qa_cfg.processor_revision)
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        qa_cfg.model_id,
        revision=qa_cfg.model_revision,
        quantization_config=bnb_cfg,
        dtype=torch_mod.float16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    model, resume_ckpt_dir = attach_qlora_adapter(base_model, qlora_cfg, train_mode)
    return processor, model, resume_ckpt_dir


def collect_qlora_ckpt_files(out_dir: Path, rp: Path) -> dict[str, str]:
    """Collect SHA-256 digests for train_report.json and saved checkpoint directories."""
    files = {"train_report.json": sha256_file(rp)}
    for ckpt_dir in sorted(out_dir.glob("checkpoint_*")):
        if ckpt_dir.is_dir():
            for fp in sorted(ckpt_dir.rglob("*")):
                if fp.is_file():
                    files[fp.relative_to(out_dir).as_posix()] = sha256_file(fp)
    return files


def _build_qlora_report(
    meta: tuple[str, str, str, str, str, str],
    effective_config: dict[str, Any],
    result: Any,
    vram: dict[str, Any],
    session_start: float,
    torch_mod: Any,
) -> dict[str, Any]:
    run_id, stage, _, dataset_hash, config_hash, ordered_qid_sha = meta
    return {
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
        "torch": torch_mod.__version__,
        "per_device_vram": vram,
        "losses": result.losses,
    }


def write_qlora_outputs(
    out_dir: Path,
    meta: tuple[str, str, str, str, str, str],
    effective_config: dict[str, Any],
    result: Any,
    vram: dict[str, Any],
    session_start: float,
    torch_mod: Any,
) -> None:
    """Write canonical QLoRA train_report.json, manifest.json, and SUCCESS marker."""
    run_id, stage, source_sha, dataset_hash, config_hash, _ = meta
    rp = out_dir / "train_report.json"
    write_json(rp, _build_qlora_report(meta, effective_config, result, vram, session_start, torch_mod))
    manifest = {
        "schema_version": 2,
        "kind": "canonical_qlora_training",
        "stage": stage,
        "run_id": run_id,
        "source_sha256": source_sha,
        "dataset_hash": dataset_hash,
        "config_hash": config_hash,
        "status": result.status,
        "files": collect_qlora_ckpt_files(out_dir, rp),
    }
    write_json(out_dir / "manifest.json", manifest)
    (out_dir / "SUCCESS").write_text(f"{run_id}\n", encoding="utf-8")


def build_qa_eval_row(
    item: dict[str, Any], gt: str, pred_ans: str, parsed: tuple[Any, ...], latency_ms: float, raw_text: str
) -> dict[str, Any]:
    """Build per-item QA evaluation record from parsed prediction and metrics."""
    from offline.evaluation.qa_metrics import compute_anls, compute_exact_match, compute_token_f1

    status, val_err, json_valid, ref_valid, complete, source_ok = parsed
    return {
        "question_id": item["question_id"],
        "kind": item["kind"],
        "status": status,
        "ground_truth": gt,
        "pred_answer": pred_ans,
        "anls": compute_anls(pred_ans, gt),
        "token_f1": compute_token_f1(pred_ans, gt),
        "exact_match": compute_exact_match(pred_ans, gt),
        "json_valid": json_valid,
        "citation_reference_valid": ref_valid,
        "citation_complete": complete,
        "source_correct": source_ok,
        "semantic_claim_support_status": "unannotated_not_evaluated",
        "validation_error": val_err,
        "latency_ms": round(latency_ms, 2),
        "raw_text": raw_text[:600],
    }


def run_single_qa_generation(
    model: Any, processor: Any, images: list[Any], prompt: str, max_new_tokens: int, torch_mod: Any
) -> tuple[str, float]:
    """Run greedy generation for one QA item and return decoded text and latency_ms."""
    content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in images] + [
        {"type": "text", "text": prompt}
    ]
    t0 = time.perf_counter()
    inputs = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    with torch_mod.inference_mode():
        gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    raw_text = processor.batch_decode(
        [o[len(i) :] for i, o in zip(inputs["input_ids"], gen)], skip_special_tokens=True
    )[0].strip()
    return raw_text, (time.perf_counter() - t0) * 1000.0
