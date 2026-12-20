"""Experiment A — Coverage-aware Type-Stratified Mixed QLoRA (3,200 new samples warm-start from E1 -> 4,800 total).

Key design (grounded in Phase 1-3 root-cause evidence):
- Trains at fixed 768px (52% faster than 1.2M train; 2x2 ablation proved E1+dyn_1.2M beats E2+dyn_1.2M by +0.0339 ANLS).
- Evaluates BOTH val_300 (independent, unseen by E1/E2) and dev_60 (regression) at dyn_1.2M + Option C.
- Reports BOTH official paper ANLS and VietMedia normalized ANLS, plus per-answer_source breakdown.
- Warm-starts from verified E1 adapter (SHA-256 checked) with lower lr=5e-5 cosine schedule on 3,200 NEW
  image-group-isolated, answer_source-balanced QA pairs (zero overlap with val_300, dev_60, pilot_1600, test).
- Saves resumable checkpoints at step 1600 and final adapter compatible with kaggle_cli.py resume.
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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.vietmedia.eval.qa_metrics import compute_anls, compute_exact_match, compute_paper_anls, compute_token_f1
from src.vietmedia.grounding.validation import EvidenceItem
from src.vietmedia.qa.contracts import wrap_direct_answer_as_grounded_response
from src.vietmedia.qa.preprocessing import preprocess_qa_images
from src.vietmedia.training import (
    build_multimodal_sft_batch,
    collect_per_device_vram,
    compute_config_hash,
    load_jsonl,
    save_resumable_checkpoint,
)

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
BASE_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
DATASET_REPO = "duytranus/ViInfographicVQA"
DATASET_REV = "db06072eb8a65c0fd1ab37e8f1c7a30307baa9c2"
E1_SHA256 = "3543de5197f5c82b79d4e75a582340185dfe3c33061e2884894f8dbaa404064a"
SEED = 42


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


def _find_by_marker(marker: str, expected_sha: str | None = None) -> Path:
    for cand in sorted(Path("/kaggle/input").rglob(marker)):
        if expected_sha is None or _sha256_file(cand) == expected_sha:
            return cand
    raise FileNotFoundError(f"Could not find {marker} (sha256={expected_sha}) under /kaggle/input")


def _build_union_find(rows: list[dict[str, Any]]) -> dict[str, str]:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return parent.setdefault(x, x)

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for r in rows:
        imgs = r["image_paths"]
        find(imgs[0])
        for im in imgs[1:]:
            union(imgs[0], im)
    return {k: find(k) for k in list(parent.keys())}


def _stratified_pick(rows: list[dict[str, Any]], total: int, quotas: dict[str, int], rng: random.Random) -> list[dict[str, Any]]:
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_src[r["answer_source"]].append(r)
    for lst in by_src.values():
        rng.shuffle(lst)
    picked: list[dict[str, Any]] = []
    used: set[str] = set()
    for src, q in quotas.items():
        for r in by_src.get(src, [])[:q]:
            picked.append(r)
            used.add(r["question_id"])
    if len(picked) < total:
        rest = [r for r in rows if r["question_id"] not in used]
        rng.shuffle(rest)
        picked.extend(rest[: total - len(picked)])
    rng.shuffle(picked)
    return picked[:total]


def _build_splits(raw_dir: Path, corpus_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(SEED)
    single_raw = json.loads((raw_dir / "data" / "single_train.json").read_text(encoding="utf-8"))
    multi_raw = json.loads((raw_dir / "data" / "multi_train.json").read_text(encoding="utf-8"))
    single_test = json.loads((raw_dir / "data" / "single_test.json").read_text(encoding="utf-8"))
    multi_test = json.loads((raw_dir / "data" / "multi_test.json").read_text(encoding="utf-8"))

    test_imgs = {str(r["image_path"]).replace("\\", "/") for r in single_test}
    for r in multi_test:
        test_imgs.update(str(p).replace("\\", "/") for p in r.get("image_paths", []))

    dev60 = load_jsonl(corpus_dir / "dev_60.jsonl")
    pilot1600 = load_jsonl(corpus_dir / "train_pilot_1600.jsonl")
    dev60_imgs = {im for r in dev60 for im in r["image_paths"]}
    pilot_imgs = {im for r in pilot1600 for im in r["image_paths"]}

    all_rows: list[dict[str, Any]] = []
    meta_by_raw: dict[tuple[str, str], dict[str, str]] = {}
    for kind, src_rows in (("single", single_raw), ("multi", multi_raw)):
        for r in src_rows:
            imgs = [str(r["image_path"]).replace("\\", "/")] if kind == "single" else [str(p).replace("\\", "/") for p in r.get("image_paths", [])]
            q = str(r.get("question", "")).strip()
            a = str(r.get("answer", "")).strip()
            if not imgs or not q or not a:
                continue
            asrc = str(r.get("answer_source") or "unknown")
            itype = str(r.get("image_type") or "unknown")
            meta_by_raw[(kind, str(r["question_id"]))] = {"answer_source": asrc, "image_type": itype}
            all_rows.append(
                {
                    "schema_version": 2,
                    "question_id": f"{kind}::{r['question_id']}",
                    "kind": kind,
                    "image_paths": imgs,
                    "question": q,
                    "answer": a,
                    "answer_source": asrc,
                    "image_type": itype,
                }
            )

    for r in dev60:
        m = meta_by_raw.get((r["kind"], str(r["question_id"]).split(":")[-1]), {})
        r["answer_source"] = m.get("answer_source", "unknown")
        r["image_type"] = m.get("image_type", "unknown")

    uf = _build_union_find(all_rows)
    dev60_groups = {uf[im] for im in dev60_imgs if im in uf}
    pilot_groups = {uf[im] for im in pilot_imgs if im in uf}
    test_groups = {uf[im] for im in test_imgs if im in uf}

    # Independent val_300: never seen by E1/E2 or train_exp_a!
    val_excl = dev60_groups | pilot_groups | test_groups
    val_s = _stratified_pick([r for r in all_rows if r["kind"] == "single" and uf[r["image_paths"][0]] not in val_excl], 150, {"image-span": 38, "question-span": 37, "multi-span": 38, "non-extractive": 37}, rng)
    val_m = _stratified_pick([r for r in all_rows if r["kind"] == "multi" and uf[r["image_paths"][0]] not in val_excl], 150, {"Multi-Image Spans": 70, "Non-Span": 45, "Cross-Image Synthesis": 35}, rng)
    val_rows = val_s + val_m
    val_groups = {uf[im] for r in val_rows for im in r["image_paths"]}

    # 3,200 NEW samples (warm-starting E1 -> 4,800 total exposure), disjoint from pilot_1600, val_300, dev_60, test.
    tr_excl = val_groups | dev60_groups | pilot_groups | test_groups
    tr_s = _stratified_pick([r for r in all_rows if r["kind"] == "single" and uf[r["image_paths"][0]] not in tr_excl], 1600, {"image-span": 320, "question-span": 320, "multi-span": 520, "non-extractive": 440}, rng)
    tr_m = _stratified_pick([r for r in all_rows if r["kind"] == "multi" and uf[r["image_paths"][0]] not in tr_excl], 1600, {"Multi-Image Spans": 760, "Non-Span": 440, "Cross-Image Synthesis": 400}, rng)
    train_rows = tr_s + tr_m
    rng.shuffle(train_rows)

    train_imgs = {im for r in train_rows for im in r["image_paths"]}
    val_imgs = {im for r in val_rows for im in r["image_paths"]}
    assert not (train_imgs & val_imgs)
    assert not (train_imgs & dev60_imgs)
    assert not (train_imgs & pilot_imgs)
    assert not (train_imgs & test_imgs)
    assert not (val_imgs & pilot_imgs)
    assert not (val_imgs & dev60_imgs)
    assert not (val_imgs & test_imgs)

    meta = {
        "train_total": len(train_rows),
        "val_total": len(val_rows),
        "dev_total": len(dev60),
        "train_answer_source_dist": dict(Counter(r["answer_source"] for r in train_rows).most_common()),
        "val_answer_source_dist": dict(Counter(r["answer_source"] for r in val_rows).most_common()),
        "zero_overlap_verified": True,
    }
    return train_rows, val_rows, dev60, meta


def _eval_split(model: Any, processor: Any, raw_dir: Path, items: list[dict[str, Any]], label: str) -> dict[str, Any]:
    import torch
    from PIL import Image

    model.eval()
    rows_out: list[dict[str, Any]] = []
    for item in items:
        img_refs = list(item["image_paths"])
        q = str(item["question"]).strip()
        gt = str(item["answer"]).strip()
        raw_imgs = [Image.open(raw_dir / ref).convert("RGB") for ref in img_refs]
        images = preprocess_qa_images(raw_imgs, dynamic_resolution=True, total_pixel_budget=1_200_000)
        evidence = [EvidenceItem(evidence_id=f"ev_{i}", source_image_id=ref, media_type="image") for i, ref in enumerate(img_refs)]
        prompt = f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {q}"
        content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": prompt})
        t0 = time.perf_counter()
        inputs = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.inference_mode():
            gen = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        trimmed = [o[len(i):] for i, o in zip(inputs["input_ids"], gen)]
        raw_text = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        resp = wrap_direct_answer_as_grounded_response(raw_text, evidence, qa_mode="QA-S", latency_ms=latency_ms)
        rows_out.append(
            {
                "question_id": item["question_id"],
                "kind": item["kind"],
                "answer_source": item.get("answer_source", "unknown"),
                "ground_truth": gt,
                "pred_answer": resp.answer_vi,
                "anls": round(compute_anls(resp.answer_vi, gt), 4),
                "paper_anls": round(compute_paper_anls(resp.answer_vi, gt), 4),
                "token_f1": round(compute_token_f1(resp.answer_vi, gt), 4),
                "exact_match": round(compute_exact_match(resp.answer_vi, gt), 4),
                "latency_ms": round(latency_ms, 1),
            }
        )

    def _agg(rs: list[dict[str, Any]]) -> dict[str, Any]:
        if not rs:
            return {"count": 0}
        n = len(rs)
        lats = sorted(r["latency_ms"] for r in rs)
        return {
            "count": n,
            "ANLS": round(sum(r["anls"] for r in rs) / n, 4),
            "paper_ANLS": round(sum(r["paper_anls"] for r in rs) / n, 4),
            "Token_F1": round(sum(r["token_f1"] for r in rs) / n, 4),
            "Exact_Match": round(sum(r["exact_match"] for r in rs) / n, 4),
            "avg_latency_ms": round(sum(lats) / n, 1),
            "p50_latency_ms": round(lats[n // 2], 1),
            "p95_latency_ms": round(lats[min(n - 1, int(n * 0.95))], 1),
        }

    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows_out:
        by_src[f"{r['kind']}|{r['answer_source']}"].append(r)

    summary = {
        "overall": _agg(rows_out),
        "single": _agg([r for r in rows_out if r["kind"] == "single"]),
        "multi": _agg([r for r in rows_out if r["kind"] == "multi"]),
        "by_answer_source": {k: _agg(v) for k, v in sorted(by_src.items())},
    }
    print(f"[{label}] overall={summary['overall']} single={summary['single']['ANLS']} multi={summary['multi']['ANLS']}", flush=True)
    return {"label": label, "summary": summary, "predictions": rows_out}


def main() -> None:
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "nb05-qa-qlora")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    lr = float(os.environ.get("VMS_LR", "5e-5"))
    grad_accum = int(os.environ.get("VMS_GRAD_ACCUM", "16"))

    _install_deps()
    import bitsandbytes as bnb
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    random.seed(SEED)
    torch.manual_seed(SEED)

    corpus_dir = _find_by_marker("dev_60.jsonl").parent
    e1_adapter_path = _find_by_marker("adapter_model.safetensors", expected_sha=E1_SHA256)
    print(f"Downloading {DATASET_REPO}@{DATASET_REV}...", flush=True)
    raw_dir = Path(snapshot_download(repo_id=DATASET_REPO, repo_type="dataset", revision=DATASET_REV))

    train_rows, val_rows, dev60, split_meta = _build_splits(raw_dir, corpus_dir)
    print(f"Splits verified: {split_meta}", flush=True)
    _write_json(out / "exp_a_split_meta.json", split_meta)

    eff_cfg = {
        "experiment": "exp_a_warmstart_e1_3200_new_type_stratified",
        "base_model_id": MODEL_ID,
        "base_model_revision": BASE_REV,
        "dataset_revision": DATASET_REV,
        "warmstart_adapter_sha256": E1_SHA256,
        "seed": SEED,
        "lr": lr,
        "grad_accum": grad_accum,
        "train_max_image_side": 768,
        "eval_dynamic_resolution": True,
        "eval_total_pixel_budget": 1_200_000,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
    }
    config_hash = compute_config_hash(eff_cfg)
    dataset_hash = hashlib.sha256(json.dumps(split_meta, sort_keys=True).encode("utf-8")).hexdigest()

    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=BASE_REV)
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL_ID, revision=BASE_REV, quantization_config=bnb_cfg, dtype=torch.float16, attn_implementation="sdpa", device_map="auto")
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    model = PeftModel.from_pretrained(base_model, str(e1_adapter_path.parent), is_trainable=True)

    vision_trainable = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and ("visual" in n.lower() or "vision" in n.lower()))
    if vision_trainable != 0:
        raise RuntimeError(f"Vision encoder must remain frozen, found {vision_trainable}")

    # Baseline E1 evaluation on independent val_300 before warm-start updates!
    evals: dict[str, Any] = {}
    evals["E1_baseline_val300"] = _eval_split(model, processor, raw_dir, val_rows, "E1_baseline_val300")
    model.config.use_cache = False

    optimizer = bnb.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad], lr=lr)
    max_steps = len(train_rows)
    total_opt_steps = max(1, math.ceil(max_steps / grad_accum))
    warmup_steps = max(1, int(0.05 * total_opt_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses: list[float] = []
    opt_steps = 0
    t0 = time.perf_counter()
    for idx, row in enumerate(train_rows):
        step = idx + 1
        win_start = (idx // grad_accum) * grad_accum
        win_size = min(grad_accum, max_steps - win_start)
        batch, _, _ = build_multimodal_sft_batch(processor, raw_dir, row, 768, model.device, dynamic_resolution=False)
        outputs = model(**batch)
        loss = outputs.loss / win_size
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")
        loss.backward()
        losses.append(round(float(outputs.loss.item()), 5))

        is_boundary = (step % grad_accum == 0) or (step == max_steps)
        if is_boundary:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            opt_steps += 1

        if step % 100 == 0 or step == max_steps:
            avg_l = sum(losses[-100:]) / max(len(losses[-100:]), 1)
            print(f"[exp_a] step={step}/{max_steps} opt_step={opt_steps} recent_loss={avg_l:.4f} elapsed_s={time.perf_counter()-t0:.1f}", flush=True)

        if is_boundary and step == 1600:
            ckpt_dir = out / "checkpoint_step_1600"
            save_resumable_checkpoint(ckpt_dir, model, optimizer, scheduler, torch, base_model_id=MODEL_ID, base_model_revision=BASE_REV, global_step=opt_steps, epoch=1, dataset_hash=dataset_hash, config_hash=config_hash, data_cursor=step)
            evals["ExpA_step1600_val300"] = _eval_split(model, processor, raw_dir, val_rows, "ExpA_step1600_val300")
            model.config.use_cache = False
            model.train()

    train_time_s = round(time.perf_counter() - t0, 2)
    adapter_dir = out / "lora_adapter"
    model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)
    vram = collect_per_device_vram(torch)

    evals["ExpA_final_val300"] = _eval_split(model, processor, raw_dir, val_rows, "ExpA_final_val300")
    evals["ExpA_final_dev60"] = _eval_split(model, processor, raw_dir, dev60, "ExpA_final_dev60")

    report = {
        "schema_version": 2,
        "kind": "g3_exp_a_coverage_aware_qlora",
        "stage": stage,
        "run_id": run_id,
        "core_sha256": os.environ.get("VMS_CORE_SHA256"),
        "dataset_hash": dataset_hash,
        "config_hash": config_hash,
        "effective_config": eff_cfg,
        "split_meta": split_meta,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "train_samples": len(losses),
        "opt_steps": opt_steps,
        "train_time_s": train_time_s,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "per_device_vram": vram,
        "eval_summary": {k: v["summary"] for k, v in evals.items()},
        "losses": losses,
    }
    rp = out / "exp_a_report.json"
    pp = out / "exp_a_predictions.json"
    _write_json(rp, report)
    _write_json(pp, evals)
    files = {"exp_a_report.json": _sha256_file(rp), "exp_a_predictions.json": _sha256_file(pp), "exp_a_split_meta.json": _sha256_file(out / "exp_a_split_meta.json")}
    for fp in sorted(adapter_dir.rglob("*")):
        if fp.is_file():
            files[fp.relative_to(out).as_posix()] = _sha256_file(fp)
    _write_json(out / "manifest.json", {"schema_version": 1, "kind": "g3_exp_a_coverage_aware_qlora", "stage": stage, "run_id": run_id, "source_sha256": source_sha, "files": files})
    (out / "SUCCESS").write_text(run_id + "\n", encoding="utf-8")
    print("EXP A COMPLETE", flush=True)


if __name__ == "__main__":
    main()
