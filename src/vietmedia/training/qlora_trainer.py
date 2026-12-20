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
    base_dir = manifest_path.parent
    verified: dict[str, str] = {}
    for rel, expected_sha in sorted(manifest.get("sha256", {}).items()):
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


def resize_image_max_side(img: Any, max_side: int = 768) -> Any:
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    scale = max_side / max(w, h)
    return img.resize((max(1, int(w * scale)), max(1, int(h * scale))))


def allocate_dynamic_image_sizes(
    image_sizes: list[tuple[int, int]],
    total_pixel_budget: int = 1_200_000,
    per_image_min_pixels: int = 200_704,
    per_image_max_pixels: int = 1_003_520,
    patch_multiple: int = 28,
) -> list[tuple[int, int]]:
    """Allocate deterministic, aspect-ratio-preserving (width, height) targets under a shared pixel budget.

    Snaps dimensions to multiples of Qwen3-VL's spatial patch grid (28px). Preserves crisp
    infographic text for single images while keeping multi-image batches within T4 16GB VRAM.
    """
    if not image_sizes:
        raise ValueError("image_sizes must be non-empty")
    if total_pixel_budget <= 0 or patch_multiple <= 0:
        raise ValueError("total_pixel_budget and patch_multiple must be positive")
    n = len(image_sizes)
    target_per_img = min(per_image_max_pixels, max(per_image_min_pixels, total_pixel_budget // n))
    # Ensure total never exceeds budget excessively when n is large.
    if target_per_img * n > total_pixel_budget:
        target_per_img = max(patch_multiple * patch_multiple, total_pixel_budget // n)

    out: list[tuple[int, int]] = []
    for w, h in image_sizes:
        w = max(1, int(w))
        h = max(1, int(h))
        area = w * h
        scale = 1.0 if area <= target_per_img else (target_per_img / area) ** 0.5
        tw = max(patch_multiple, int(round((w * scale) / patch_multiple)) * patch_multiple)
        th = max(patch_multiple, int(round((h * scale) / patch_multiple)) * patch_multiple)
        out.append((tw, th))
    return out


def resize_images_dynamic(
    images: list[Any],
    total_pixel_budget: int = 1_200_000,
    per_image_min_pixels: int = 200_704,
    per_image_max_pixels: int = 1_003_520,
    patch_multiple: int = 28,
) -> list[Any]:
    """Resize PIL images using allocate_dynamic_image_sizes() (same contract for train & inference)."""
    targets = allocate_dynamic_image_sizes(
        [im.size for im in images],
        total_pixel_budget=total_pixel_budget,
        per_image_min_pixels=per_image_min_pixels,
        per_image_max_pixels=per_image_max_pixels,
        patch_multiple=patch_multiple,
    )
    resized = []
    for im, (tw, th) in zip(images, targets):
        resized.append(im if im.size == (tw, th) else im.resize((tw, th)))
    return resized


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
    if dynamic_resolution:
        images = resize_images_dynamic(raw_images, total_pixel_budget=total_pixel_budget)
    else:
        images = [resize_image_max_side(im, max_side=max_side) for im in raw_images]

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
    """Save a truly resumable QLoRA checkpoint (adapter + optimizer + scheduler + RNG + cursor)."""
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
    torch_mod.save(optimizer.state_dict(), ckpt_dir / opt_file)
    torch_mod.save(scheduler.state_dict(), ckpt_dir / sched_file)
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


def restore_resumable_checkpoint(
    ckpt_dir: Path,
    optimizer: Any,
    scheduler: Any,
    torch_mod: Any,
    *,
    expected_dataset_hash: str | None = None,
    expected_config_hash: str | None = None,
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
