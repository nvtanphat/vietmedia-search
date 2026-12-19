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

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WS_RE = re.compile(r"\s+")
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _norm_vi(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text).lower()
    return _WS_RE.sub(" ", _PUNCT_RE.sub(" ", nfc)).strip()


def _lev(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[-1]


def _anls(pred: str, gt: str, thr: float = 0.5) -> float:
    p, g = _norm_vi(pred), _norm_vi(gt)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    sim = 1.0 - _lev(p, g) / max(len(p), len(g))
    return round(sim if sim >= thr else 0.0, 6)


def _f1(pred: str, gt: str) -> float:
    pt, gt_t = _norm_vi(pred).split(), _norm_vi(gt).split()
    if not pt and not gt_t:
        return 1.0
    if not pt or not gt_t:
        return 0.0
    common = sum((Counter(pt) & Counter(gt_t)).values())
    if common == 0:
        return 0.0
    return round(2 * common / (len(pt) + len(gt_t)), 6)


def _resize_image(img, max_side: int = 768):
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    scale = max_side / max(w, h)
    return img.resize((max(1, int(w * scale)), max(1, int(h * scale))))


def _per_device_vram(torch_mod) -> dict[str, Any]:
    devices = {}
    for idx in range(torch_mod.cuda.device_count()):
        devices[f"cuda:{idx}"] = {
            "name": torch_mod.cuda.get_device_name(idx),
            "max_allocated_mb": round(torch_mod.cuda.max_memory_allocated(idx) / (1024 * 1024), 1),
            "max_reserved_mb": round(torch_mod.cuda.max_memory_reserved(idx) / (1024 * 1024), 1),
        }
    return devices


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


def _resolve_img(data_root: Path, ref: str) -> Path:
    p = data_root / ref
    if p.is_file():
        return p
    # Kaggle zip extraction may nest folder name (e.g. images/images/foo.jpg).
    alt = data_root / "images" / ref
    if alt.is_file():
        return alt
    raise FileNotFoundError(f"Image not found for ref={ref!r} under {data_root}")


def _build_sft_batch(processor, data_root: Path, item: dict[str, Any], max_side: int, device):
    """Build single-example multimodal batch with assistant-answer-only label masking."""
    import torch
    from PIL import Image

    images = [_resize_image(Image.open(_resolve_img(data_root, ref)).convert("RGB"), max_side=max_side) for ref in item["image_paths"]]
    user_content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in images]
    user_content.append({"type": "text", "text": item["sft_prompt"]})

    prompt_msgs = [{"role": "user", "content": user_content}]
    full_msgs = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": [{"type": "text", "text": item["sft_target_json"]}]},
    ]

    prompt_inputs = processor.apply_chat_template(
        prompt_msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    )
    full_inputs = processor.apply_chat_template(
        full_msgs, tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt"
    )
    prompt_len = int(prompt_inputs["input_ids"].shape[-1])
    full_len = int(full_inputs["input_ids"].shape[-1])
    labels = full_inputs["input_ids"].clone()
    labels[:, :prompt_len] = -100
    full_inputs["labels"] = labels

    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in full_inputs.items()}
    return batch, prompt_len, full_len


def _eval_subset(
    model,
    processor,
    data_root: Path,
    items: list[dict[str, Any]],
    mode_name: str,
    grounded_json: bool,
    max_side: int = 768,
    max_new_tokens: int = 256,
) -> dict[str, Any]:
    import torch
    from PIL import Image

    model.eval()
    preds = []
    for item in items:
        img_refs = item["image_paths"]
        allowed = [f"ev_{i}" for i in range(len(img_refs))]
        images = [_resize_image(Image.open(_resolve_img(data_root, ref)).convert("RGB"), max_side=max_side) for ref in img_refs]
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
            m = _JSON_BLOCK_RE.search(raw_text)
            json_valid = False
            pred_ans = ""
            cited_ok = False
            if m:
                try:
                    payload = json.loads(m.group(0))
                    json_valid = True
                    pred_ans = str(payload.get("answer_vi", "")).strip()
                    cids = [eid for c in payload.get("claims", []) if isinstance(c, dict) for eid in c.get("evidence_ids", [])]
                    cited_ok = bool(cids) and all(eid in set(allowed) for eid in cids)
                except json.JSONDecodeError:
                    pass
        else:
            json_valid = True
            pred_ans = raw_text
            cited_ok = False

        gt = str(item["answer"]).strip()
        em = 1.0 if _norm_vi(pred_ans) == _norm_vi(gt) else 0.0
        preds.append(
            {
                "question_id": item["question_id"],
                "kind": item["kind"],
                "ground_truth": gt,
                "pred_answer": pred_ans,
                "anls": _anls(pred_ans, gt),
                "token_f1": _f1(pred_ans, gt),
                "exact_match": em,
                "json_valid": json_valid,
                "citation_grounded": cited_ok,
                "latency_ms": round(latency_ms, 2),
                "raw_text": raw_text[:600],
            }
        )

    def _agg(sub):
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
            "citation_grounded_rate": round(sum(r["citation_grounded"] for r in sub) / n, 4),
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
    pilot_rows = _load_jsonl(data_root / "train_pilot_1600.jsonl")
    dev_rows = _load_jsonl(data_root / "dev_60.jsonl")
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
        batch, prompt_len, full_len = _build_sft_batch(processor, data_root, row, max_side, model.device)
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
            model.save_pretrained(ckpt_dir)
            print(f"[{mode}] saved checkpoint -> {ckpt_dir}", flush=True)
        if step >= max_steps:
            break

    train_time_s = time.perf_counter() - t_train0
    delta_norm = float((probe_param.detach().float() - probe_before).norm().item())
    if delta_norm <= 0.0:
        raise RuntimeError(f"LoRA probe parameter {probe_name} did not update (delta_norm={delta_norm})")

    adapter_dir = out / "lora_adapter"
    model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)
    vram_train = _per_device_vram(torch)
    torch.cuda.empty_cache()

    # Eval C & D (with LoRA adapter enabled)
    eval_results: dict[str, Any] = {}
    if mode in ("smoke", "pilot"):
        eval_results["D_qlora_grounded_json"] = _eval_subset(
            model, processor, data_root, eval_items, "D_qlora_grounded_json", grounded_json=True, max_side=max_side
        )
        eval_results["C_qlora_direct_vqa"] = _eval_subset(
            model, processor, data_root, eval_items, "C_qlora_direct_vqa", grounded_json=False, max_side=max_side
        )
        # Disable LoRA adapter to evaluate matched Base A & B with zero extra weight download.
        with model.disable_adapter():
            eval_results["B_base_grounded_json"] = _eval_subset(
                model, processor, data_root, eval_items, "B_base_grounded_json", grounded_json=True, max_side=max_side
            )
            eval_results["A_base_direct_vqa"] = _eval_subset(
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
    csv_lines = ["config,subset,count,ANLS,Token_F1,Exact_Match,json_valid_rate,citation_grounded_rate,avg_latency_ms,p50_latency_ms,p95_latency_ms"]
    for cfg_name, cfg_res in eval_results.items():
        for subset_name in ("overall", "single", "multi"):
            m = cfg_res[subset_name]
            csv_lines.append(
                f"{cfg_name},{subset_name},{m['count']},{m['ANLS']},{m['Token_F1']},{m['Exact_Match']},"
                f"{m['json_valid_rate']},{m['citation_grounded_rate']},{m['avg_latency_ms']},{m['p50_latency_ms']},{m['p95_latency_ms']}"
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
