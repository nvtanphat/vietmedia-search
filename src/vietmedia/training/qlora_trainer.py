"""Reusable QLoRA utilities and checkpoint/VRAM helpers for Qwen3-VL-8B-Instruct on T4."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.vietmedia.configuration.schemas import file_sha256
from src.vietmedia.eval.qa_metrics import compute_anls, compute_exact_match, compute_token_f1
from src.vietmedia.training.checkpoint import CheckpointMetadata, validate_resumable_checkpoint


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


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


def build_multimodal_sft_batch(
    processor: Any,
    data_root: Path,
    item: dict[str, Any],
    max_side: int,
    device: Any,
    *,
    prompt_key: str = "sft_prompt",
    target_key: str = "sft_target_json",
) -> tuple[dict[str, Any], int, int]:
    """Build single-example Qwen3-VL multimodal batch with assistant-answer-only loss masking.

    Rejects samples with zero valid supervised tokens.
    """
    from PIL import Image

    images = [
        resize_image_max_side(Image.open(resolve_image_path(data_root, ref)).convert("RGB"), max_side=max_side)
        for ref in item["image_paths"]
    ]
    user_content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in images]
    user_content.append({"type": "text", "text": item[prompt_key]})

    prompt_msgs = [{"role": "user", "content": user_content}]
    full_msgs = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": [{"type": "text", "text": item[target_key]}]},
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
            f"Sample {item.get('question_id')} produced zero supervised tokens (prompt_len={prompt_len}, full_len={full_len})"
        )
    labels = full_inputs["input_ids"].clone()
    labels[:, :prompt_len] = -100
    full_inputs["labels"] = labels

    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in full_inputs.items()}
    return batch, prompt_len, full_len


def evaluate_qa_subset(
    model: Any,
    processor: Any,
    data_root: Path,
    items: list[dict[str, Any]],
    mode_name: str,
    grounded_json: bool,
    max_side: int = 768,
    max_new_tokens: int = 256,
) -> dict[str, Any]:
    """Canonical dev evaluator returning ANLS, Token-F1, EM, JSON validity, citation-ref validity, and latencies."""
    import re
    import time

    import torch
    from PIL import Image

    json_re = re.compile(r"\{.*\}", re.DOTALL)
    model.eval()
    preds: list[dict[str, Any]] = []
    for item in items:
        img_refs = item["image_paths"]
        allowed = {f"ev_{i}" for i in range(len(img_refs))}
        images = [
            resize_image_max_side(Image.open(resolve_image_path(data_root, ref)).convert("RGB"), max_side=max_side)
            for ref in img_refs
        ]
        prompt = item["sft_prompt"] if grounded_json else item["sft_direct_prompt"]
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
            m = json_re.search(raw_text)
            json_valid = False
            pred_ans = ""
            cited_ref_valid = False
            if m:
                try:
                    payload = json.loads(m.group(0))
                    json_valid = isinstance(payload, dict)
                    pred_ans = str(payload.get("answer_vi", "")).strip() if json_valid else ""
                    cids = [
                        eid
                        for c in (payload.get("claims", []) if json_valid else [])
                        if isinstance(c, dict)
                        for eid in c.get("evidence_ids", [])
                    ]
                    cited_ref_valid = bool(cids) and all(eid in allowed for eid in cids)
                except json.JSONDecodeError:
                    pass
        else:
            json_valid = True
            pred_ans = raw_text
            cited_ref_valid = False

        gt = str(item["answer"]).strip()
        preds.append(
            {
                "question_id": item["question_id"],
                "kind": item["kind"],
                "ground_truth": gt,
                "pred_answer": pred_ans,
                "anls": compute_anls(pred_ans, gt),
                "token_f1": compute_token_f1(pred_ans, gt),
                "exact_match": compute_exact_match(pred_ans, gt),
                "json_valid": json_valid,
                "citation_reference_valid": cited_ref_valid,
                "semantic_claim_support_status": "unannotated_not_evaluated",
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
            "avg_latency_ms": round(sum(lats) / n, 1),
            "p50_latency_ms": round(p50, 1),
            "p95_latency_ms": round(p95, 1),
        }

    return {
        "config": mode_name,
        "grounded_json": grounded_json,
        "overall": _agg(preds),
        "single": _agg([r for r in preds if r["kind"] == "single"]),
        "multi": _agg([r for r in preds if r["kind"] == "multi"]),
        "predictions": preds,
    }


def restore_resumable_checkpoint(
    ckpt_dir: Path,
    optimizer: Any,
    scheduler: Any,
    torch_mod: Any,
    *,
    expected_dataset_hash: str | None = None,
    expected_config_hash: str | None = None,
) -> CheckpointMetadata:
    """Validate and restore optimizer, scheduler, and RNG states from a resumable checkpoint."""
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
    rng_state = torch_mod.load(ckpt_dir / str(meta.rng_state_file), map_location="cpu")
    if "torch_cpu" in rng_state:
        torch_mod.set_rng_state(rng_state["torch_cpu"])
    if torch_mod.cuda.is_available() and rng_state.get("torch_cuda"):
        torch_mod.cuda.set_rng_state_all(rng_state["torch_cuda"])
    return meta


def collect_per_device_vram(torch_mod: Any) -> dict[str, dict[str, Any]]:
    devices: dict[str, dict[str, Any]] = {}
    for idx in range(torch_mod.cuda.device_count()):
        devices[f"cuda:{idx}"] = {
            "name": torch_mod.cuda.get_device_name(idx),
            "max_allocated_mb": round(torch_mod.cuda.max_memory_allocated(idx) / (1024 * 1024), 1),
            "max_reserved_mb": round(torch_mod.cuda.max_memory_reserved(idx) / (1024 * 1024), 1),
        }
    return devices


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
    """Save a truly resumable QLoRA checkpoint (adapter + optimizer + scheduler + RNG state)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))

    # Locate primary saved adapter weights file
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
    rng_state = {
        "torch_cpu": torch_mod.get_rng_state(),
        "torch_cuda": torch_mod.cuda.get_rng_state_all() if torch_mod.cuda.is_available() else [],
    }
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
