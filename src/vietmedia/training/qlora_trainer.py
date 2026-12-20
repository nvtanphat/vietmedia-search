"""Canonical QLoRA training, multimodal collation, checkpointing, and dev evaluation.

Uses verified answer-level Vietnamese QA supervision (item['images'] / item['messages'])
instead of fabricated claim-level citation targets.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

from src.vietmedia.configuration.schemas import canonical_json_sha256, file_sha256
from src.vietmedia.eval.qa_metrics import compute_anls, compute_exact_match, compute_token_f1
from src.vietmedia.grounding.validation import EvidenceItem
from src.vietmedia.qa.contracts import build_grounded_qa_prompt, parse_structured_qa_output
from src.vietmedia.qa.preprocessing import (
    preprocess_qa_images,
    resize_image_max_side,
    resize_images_dynamic,
)
from src.vietmedia.training.checkpoint import CheckpointMetadata, validate_resumable_checkpoint


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def compute_dataset_hash(manifest_path: Path) -> str:
    """Compute canonical dataset fingerprint from manifest AND verified JSONL split checksums."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Corpus manifest required for dataset_hash not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sha_map = manifest.get("sha256")
    if not isinstance(sha_map, dict) or not sha_map:
        raise ValueError(f"Corpus manifest missing required non-empty 'sha256' map: {manifest_path}")
    base_dir = manifest_path.parent
    verified: dict[str, str] = {}
    for rel, expected_sha in sorted(sha_map.items()):
        fp = base_dir / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Dataset split listed in manifest missing: {fp}")
        actual_sha = file_sha256(fp)
        if actual_sha != expected_sha:
            raise ValueError(f"Dataset integrity mismatch for {rel}: expected {expected_sha}, got {actual_sha}")
        verified[rel] = actual_sha
    return canonical_json_sha256({"manifest_sha256": file_sha256(manifest_path), "files": verified})


def compute_config_hash(effective_config: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 hash of the effective validated training configuration."""
    return canonical_json_sha256(effective_config)


def resolve_image_path(data_root: Path, ref: str) -> Path:
    """Resolve an image path relative to data_root (handles nested Kaggle zip extraction)."""
    p = data_root / ref
    if p.is_file():
        return p
    alt = data_root / "images" / ref
    if alt.is_file():
        return alt
    raise FileNotFoundError(f"Image not found for ref={ref!r} under {data_root}")


def extract_canonical_qa_pair(item: dict[str, Any]) -> tuple[list[str], str, str]:
    """Extract (image_paths, question_vi, answer_vi) from single canonical corpus record."""
    img_refs = list(item.get("image_paths") or [])
    if not img_refs:
        raise ValueError(f"Sample {item.get('question_id')} has no image_paths")
    user_q = str(item.get("question", "")).strip()
    assistant_a = str(item.get("answer", "")).strip()
    if not user_q or not assistant_a:
        raise ValueError(f"Sample {item.get('question_id')} has empty question or answer")
    return img_refs, user_q, assistant_a


def build_multimodal_sft_batch(
    processor: Any,
    data_root: Path,
    item: dict[str, Any],
    max_side: int,
    device: Any,
    dynamic_resolution: bool = False,
    total_pixel_budget: int = 1_200_000,
    ocr_context: str | None = None,
) -> tuple[dict[str, Any], int, int]:
    """Build single-example Qwen3-VL batch from canonical answer-level QA supervision.

    Supports both fixed max-side resizing (E1 baseline) and aspect-ratio-preserving
    dynamic pixel budgeting (E2/E4), plus optional provenance-tagged OCR context (E3/E4).
    Masks system/user prompt tokens to -100 so loss applies ONLY to assistant answer tokens.
    Rejects samples with zero valid supervised tokens.
    """
    from PIL import Image

    img_refs, question_vi, answer_vi = extract_canonical_qa_pair(item)
    raw_images = [Image.open(resolve_image_path(data_root, ref)).convert("RGB") for ref in img_refs]
    images = preprocess_qa_images(
        raw_images,
        dynamic_resolution=dynamic_resolution,
        max_image_side=max_side,
        total_pixel_budget=total_pixel_budget,
    )

    text_prompt = f"OCR trích xuất:\n{ocr_context}\n\nCâu hỏi: {question_vi}" if ocr_context else question_vi
    user_content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in images]
    user_content.append({"type": "text", "text": text_prompt})

    prompt_msgs = [{"role": "user", "content": user_content}]
    full_msgs = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": [{"type": "text", "text": answer_vi}]},
    ]

    prompt_inputs = processor.apply_chat_template(
        prompt_msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    )
    full_inputs = processor.apply_chat_template(
        full_msgs, tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt"
    )
    prompt_len = int(prompt_inputs["input_ids"].shape[-1])
    full_len = int(full_inputs["input_ids"].shape[-1])
    if full_len <= prompt_len:
        raise ValueError(
            f"Sample {item.get('question_id')} produced zero supervised tokens "
            f"(prompt_len={prompt_len}, full_len={full_len})"
        )
    labels = full_inputs["input_ids"].clone()
    labels[:, :prompt_len] = -100
    full_inputs["labels"] = labels

    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in full_inputs.items()}
    return batch, prompt_len, full_len


def collect_per_device_vram(torch_mod: Any) -> dict[str, dict[str, Any]]:
    devices: dict[str, dict[str, Any]] = {}
    for idx in range(torch_mod.cuda.device_count()):
        devices[f"cuda:{idx}"] = {
            "name": torch_mod.cuda.get_device_name(idx),
            "max_allocated_mb": round(torch_mod.cuda.max_memory_allocated(idx) / (1024 * 1024), 1),
            "max_reserved_mb": round(torch_mod.cuda.max_memory_reserved(idx) / (1024 * 1024), 1),
        }
    return devices


def evaluate_qa_subset(
    model: Any,
    processor: Any,
    data_root: Path,
    items: list[dict[str, Any]],
    mode_name: str,
    grounded_json: bool,
    max_side: int = 768,
    max_new_tokens: int = 256,
    dynamic_resolution: bool = False,
    total_pixel_budget: int = 1_200_000,
) -> dict[str, Any]:
    """Evaluate supplied-image QA using canonical prompt builder, response parser, and metrics."""
    import torch
    from PIL import Image

    model.eval()
    preds: list[dict[str, Any]] = []
    for item in items:
        img_refs, question_vi, gt = extract_canonical_qa_pair(item)
        raw_images = [Image.open(resolve_image_path(data_root, ref)).convert("RGB") for ref in img_refs]
        if dynamic_resolution:
            images = resize_images_dynamic(raw_images, total_pixel_budget=total_pixel_budget)
        else:
            images = [resize_image_max_side(im, max_side=max_side) for im in raw_images]
        evidence = [
            EvidenceItem(evidence_id=f"ev_{i}", source_image_id=ref, media_type="image")
            for i, ref in enumerate(img_refs)
        ]
        prompt = (
            build_grounded_qa_prompt(question_vi, evidence)
            if grounded_json
            else f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {question_vi}"
        )
        content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]

        t0 = time.perf_counter()
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        )
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.inference_mode():
            gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = [o[len(i):] for i, o in zip(inputs["input_ids"], gen)]
        raw_text = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if grounded_json:
            resp = parse_structured_qa_output(
                raw_text,
                evidence,
                latency_ms=latency_ms,
                qa_mode="QA-S",
                annotated_relevant_sources=set(img_refs),
            )
            pred_ans = resp.answer_vi
            status = resp.status
            json_valid = resp.validation_error not in ("missing_json_object", "payload_not_object") and not (
                (resp.validation_error or "").startswith("json_decode_error")
            )
            audit = resp.grounding_audit
            ref_valid = bool(audit.citation_reference_valid) if audit else False
            complete = bool(audit.citation_complete) if audit else False
            source_ok = audit.source_correct if audit else None
            val_err = resp.validation_error
        else:
            pred_ans = raw_text
            status = "answered" if pred_ans else "invalid_output"
            json_valid = True
            ref_valid = False
            complete = False
            source_ok = None
            val_err = None

        preds.append(
            {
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
        )

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(len(sub), 1)
        lats = sorted(r["latency_ms"] for r in sub)
        p50 = lats[len(lats) // 2] if lats else 0.0
        p95 = lats[min(len(lats) - 1, int(0.95 * len(lats)))] if lats else 0.0
        return {
            "count": len(sub),
            "ANLS": round(sum(r["anls"] for r in sub) / n, 4),
            "Token_F1": round(sum(r["token_f1"] for r in sub) / n, 4),
            "Exact_Match": round(sum(r["exact_match"] for r in sub) / n, 4),
            "json_valid_rate": round(sum(r["json_valid"] for r in sub) / n, 4),
            "citation_reference_validity": round(sum(r["citation_reference_valid"] for r in sub) / n, 4),
            "invalid_output_count": sum(r["status"] == "invalid_output" for r in sub),
            "avg_latency_ms": round(sum(lats) / n, 1),
            "p50_latency_ms": round(p50, 1),
            "p95_latency_ms": round(p95, 1),
        }

    return {
        "config": mode_name,
        "qa_mode": "QA-S",
        "grounded_json": grounded_json,
        "overall": _agg(preds),
        "single": _agg([r for r in preds if r["kind"] == "single"]),
        "multi": _agg([r for r in preds if r["kind"] == "multi"]),
        "predictions": preds,
    }


class SessionTimeBudget:
    """Graceful wall-clock stop guard so long sessions checkpoint cleanly before remote timeout."""

    def __init__(self, max_seconds: float, safety_margin_seconds: float = 900.0, start_time: float | None = None) -> None:
        if max_seconds <= 0:
            raise ValueError("max_seconds must be positive")
        if safety_margin_seconds < 0 or safety_margin_seconds >= max_seconds:
            raise ValueError("safety_margin_seconds must be in [0, max_seconds)")
        self.max_seconds = float(max_seconds)
        self.safety_margin_seconds = float(safety_margin_seconds)
        self.start_time = time.perf_counter() if start_time is None else float(start_time)

    def remaining_seconds(self, now: float | None = None) -> float:
        cur = time.perf_counter() if now is None else float(now)
        return self.max_seconds - (cur - self.start_time)

    def should_stop(self, now: float | None = None) -> bool:
        return self.remaining_seconds(now) <= self.safety_margin_seconds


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
    exposure_count: int = 0,
    best_val_metric: float | None = None,
    sampler_state_hash: str | None = None,
) -> CheckpointMetadata:
    """Save an atomic, fully checksummed resumable QLoRA checkpoint."""
    import os

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))

    weights_file = "adapter_model.safetensors"
    if not (ckpt_dir / weights_file).is_file():
        weights_file = "adapter_model.bin"
    weights_path = ckpt_dir / weights_file
    if not weights_path.is_file():
        raise FileNotFoundError(f"Saved adapter weights not found in {ckpt_dir}")

    opt_file = "optimizer.pt"
    sched_file = "scheduler.pt"
    rng_file = "rng.pt"

    def _atomic_torch_save(obj: Any, target: Path) -> str:
        tmp = target.with_suffix(target.suffix + ".tmp")
        try:
            torch_mod.save(obj, tmp)
            os.replace(tmp, target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return file_sha256(target)

    opt_sha = _atomic_torch_save(optimizer.state_dict(), ckpt_dir / opt_file)
    sched_sha = _atomic_torch_save(scheduler.state_dict(), ckpt_dir / sched_file)
    rng_state: dict[str, Any] = {
        "python_random": random.getstate(),
        "torch_cpu": torch_mod.get_rng_state(),
        "torch_cuda": torch_mod.cuda.get_rng_state_all() if torch_mod.cuda.is_available() else [],
    }
    try:
        import numpy as np

        rng_state["numpy"] = np.random.get_state()
    except ImportError:
        pass
    rng_sha = _atomic_torch_save(rng_state, ckpt_dir / rng_file)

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
        optimizer_state_sha256=opt_sha,
        scheduler_state_file=sched_file,
        scheduler_state_sha256=sched_sha,
        rng_state_file=rng_file,
        rng_state_sha256=rng_sha,
        data_cursor=data_cursor,
        exposure_count=exposure_count,
        best_val_metric=best_val_metric,
        sampler_state_hash=sampler_state_hash,
    )
    meta.save(ckpt_dir)
    return meta


def restore_resumable_checkpoint(
    ckpt_dir: Path,
    optimizer: Any,
    scheduler: Any,
    torch_mod: Any,
    *,
    expected_dataset_hash: str | None = None,
    expected_config_hash: str | None = None,
    expected_base_model_revision: str | None = None,
) -> CheckpointMetadata:
    """Validate and restore optimizer, scheduler, Python/NumPy/Torch/CUDA RNG states."""
    meta = validate_resumable_checkpoint(ckpt_dir)
    if expected_dataset_hash and meta.dataset_hash != expected_dataset_hash:
        raise ValueError(
            f"Checkpoint dataset_hash mismatch: expected {expected_dataset_hash}, got {meta.dataset_hash}"
        )
    if expected_config_hash and meta.config_hash != expected_config_hash:
        raise ValueError(
            f"Checkpoint config_hash mismatch: expected {expected_config_hash}, got {meta.config_hash}"
        )
    if expected_base_model_revision and meta.base_model_revision != expected_base_model_revision:
        raise ValueError(
            f"Checkpoint base_model_revision mismatch: expected {expected_base_model_revision}, got {meta.base_model_revision}"
        )
    optimizer.load_state_dict(torch_mod.load(ckpt_dir / str(meta.optimizer_state_file), map_location="cpu"))
    scheduler.load_state_dict(torch_mod.load(ckpt_dir / str(meta.scheduler_state_file), map_location="cpu"))
    rng_state = torch_mod.load(ckpt_dir / str(meta.rng_state_file), map_location="cpu", weights_only=False)
    if "python_random" in rng_state:
        random.setstate(rng_state["python_random"])
    if "numpy" in rng_state:
        try:
            import numpy as np

            np.random.set_state(rng_state["numpy"])
        except ImportError:
            pass
    if "torch_cpu" in rng_state:
        torch_mod.set_rng_state(rng_state["torch_cpu"])
    if torch_mod.cuda.is_available() and rng_state.get("torch_cuda"):
        torch_mod.cuda.set_rng_state_all(rng_state["torch_cuda"])
    return meta
