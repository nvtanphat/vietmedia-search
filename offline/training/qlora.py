"""Canonical QLoRA data collation, dataset hashing, and dev evaluation helpers."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from offline.evaluation.qa_metrics import compute_anls, compute_exact_match, compute_token_f1
from offline.training.qlora_ckpt import (
    SessionTimeBudget,
    restore_resumable_checkpoint,
    save_resumable_checkpoint,
)
from src.vietmedia.config import canonical_json_sha256, file_sha256
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.qa.contracts import build_grounded_qa_prompt, parse_structured_qa_output
from src.vietmedia.qa.preprocessing import (
    preprocess_qa_images,
    resize_image_max_side,
    resize_images_dynamic,
)

__all__ = [
    "SessionTimeBudget",
    "build_multimodal_sft_batch",
    "collect_per_device_vram",
    "compute_config_hash",
    "compute_dataset_hash",
    "evaluate_qa_subset",
    "extract_canonical_qa_pair",
    "load_jsonl",
    "resolve_image_path",
    "restore_resumable_checkpoint",
    "save_resumable_checkpoint",
]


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
    """Build single-example Qwen3-VL batch from canonical answer-level QA supervision."""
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
    """Collect per-CUDA-device peak allocated/reserved memory in MB."""
    devices: dict[str, dict[str, Any]] = {}
    for idx in range(torch_mod.cuda.device_count()):
        devices[f"cuda:{idx}"] = {
            "name": torch_mod.cuda.get_device_name(idx),
            "max_allocated_mb": round(torch_mod.cuda.max_memory_allocated(idx) / (1024 * 1024), 1),
            "max_reserved_mb": round(torch_mod.cuda.max_memory_reserved(idx) / (1024 * 1024), 1),
        }
    return devices


def _agg_qa_preds(sub: list[dict[str, Any]]) -> dict[str, Any]:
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
        images = (
            resize_images_dynamic(raw_images, total_pixel_budget=total_pixel_budget)
            if dynamic_resolution
            else [resize_image_max_side(im, max_side=max_side) for im in raw_images]
        )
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
        t0 = time.perf_counter()
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.inference_mode():
            gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = [o[len(i) :] for i, o in zip(inputs["input_ids"], gen)]
        raw_text = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if grounded_json:
            resp = parse_structured_qa_output(
                raw_text, evidence, latency_ms=latency_ms, qa_mode="QA-S", annotated_relevant_sources=set(img_refs)
            )
            pred_ans, status, val_err = resp.answer_vi, resp.status, resp.validation_error
            json_valid = val_err not in ("missing_json_object", "payload_not_object") and not (
                (val_err or "").startswith("json_decode_error")
            )
            audit = resp.grounding_audit
            ref_valid = bool(audit.citation_reference_valid) if audit else False
            complete = bool(audit.citation_complete) if audit else False
            source_ok = audit.source_correct if audit else None
        else:
            pred_ans, status = raw_text, ("answered" if raw_text else "invalid_output")
            json_valid, ref_valid, complete, source_ok, val_err = True, False, False, None, None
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
    return {
        "config": mode_name,
        "qa_mode": "QA-S",
        "grounded_json": grounded_json,
        "overall": _agg_qa_preds(preds),
        "single": _agg_qa_preds([r for r in preds if r["kind"] == "single"]),
        "multi": _agg_qa_preds([r for r in preds if r["kind"] == "multi"]),
        "predictions": preds,
    }
