"""Unified Kaggle T4 trainer & evaluator for SigLIP-2 infographic retrieval fine-tuning.

Initializes strictly from locked `google/siglip2-so400m-patch14-384` + `R2_dual_lora`
(`ba3d0ceeb0529ac1c18326e8970f9bf4c8a8df2619a692d3d72b101177c08386`). Freezes the entire
vision tower (including locked R2 vision LoRA) and trains ONLY text-tower LoRA weights
(`r=16, alpha=32, dropout=0.05`) with MSVD-Vi replay, preserving exact serving parity.

Modes via env `VMS_INFO_MODE`:
  - smoke:       verifies frozen vision delta=0, text-LoRA grads, negative masks,
                 exact checkpoint resume round-trip, VRAM, and EasyOCR throughput.
  - baseline_e0: reproduces locked E0 on OpenViIC (dev+test), MSVD-Vi (dev+test),
                 ViInfographicVQA (val_300+dev_60+frozen_50) and caches frozen E0
                 vision embeddings + semantic hard negatives.
  - mine_ocr:    computes SHA-256 cached EasyOCR over eligible training images (shardable).
  - train_e1:    text-tower LoRA + multi-positive sigmoid + MSVD-Vi replay (exact resume).
  - train_e2:    E1 recipe + cached semantic & OCR-BM25 semi-hard negatives + FN mask
                 + balanced pos/neg sigmoid loss (exact same budget/seed/optimizer).
  - eval_final:  validation-only winner selection (+ optional bounded WiSE-FT sweep if
                 any old-task metric regresses), paired bootstrap 95% CIs, held-out test
                 evaluation, and ViInfographicVQA RAG comparison (BM25 vs visual vs RRF)
                 using the locked Qwen3-VL-8B FullCorpus_final checkpoint.
"""
from __future__ import annotations

import gc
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

import numpy as np

from offline.evaluation import (
    compute_similarity_matrix,
    evaluate_rankings,
    extract_unique_captions,
    load_msvd_queries,
    load_openviic_split,
    normalize_qa_items,
    score_qa_prediction,
    sha256_file,
    split_msvd_by_url_group,
    summarize_qa_predictions,
    write_json,
)
from offline.evaluation.validation.common import compute_paired_bootstrap_ci, find_input_file
from offline.training.checkpoint import (
    CheckpointMetadata,
    commit_checkpoint_directory,
    validate_resumable_checkpoint,
)
from offline.training.infographic_retrieval import (
    InfographicAnchor,
    assemble_infographic_batch_candidates,
    build_image_sha_canonical_map,
    build_infographic_anchors,
    interpolate_lora_state_dict,
    mine_lexical_hard_negatives,
    mine_semantic_hard_negatives,
    save_mining_cache,
)
from offline.training.retrieval_losses import multi_positive_sigmoid_loss
from src.vietmedia.config import ReleaseLock, canonical_json_sha256, file_sha256
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context
from src.vietmedia.qa import build_ocr_bm25_index, hybrid_retrieve_rrf, wrap_direct_answer_as_grounded_response
from src.vietmedia.retrieval import (
    aggregate_frame_embeddings,
    normalize_query_vi,
    sample_uniform_frames,
    unwrap_feature_tensor,
    validate_and_normalize_embeddings,
)
from src.vietmedia.serving.runtime import AIRuntime, ServingSettings

MODEL_ID = "google/siglip2-so400m-patch14-384"
MODEL_REV = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"
MSVD_REPO = "NTQAI/MSVD-Video-Captioning-Vi"
MSVD_REV = "aebe0f58168ce426ead23bb41c87dee3e6e1dd37"
VIINFO_REPO = "duytranus/ViInfographicVQA"
VIINFO_REV = "db06072eb8a65c0fd1ab37e8f1c7a30307baa9c2"
SEED = 42
SUPPORTED_MODES = ("smoke", "baseline_e0", "mine_ocr", "train_e1", "train_e2", "eval_final")


def _install_deps(*, need_ocr: bool = False, need_qa: bool = False) -> None:
    pkgs = [
        "transformers>=4.57.0" if need_qa else "transformers>=4.49.0",
        "peft>=0.14.0",
        "huggingface_hub>=0.27.0",
        "sentencepiece",
        "pillow",
        "opencv-python-headless",
        "pandas",
        "pyarrow",
    ]
    if need_ocr:
        pkgs.append("easyocr")
    if need_qa:
        pkgs.extend(["bitsandbytes>=0.45.0", "accelerate>=1.0.0", "qwen-vl-utils", "fastapi", "pydantic", "httpx"])
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_ratio: float = 0.05) -> float:
    warmup = max(1, int(round(total_steps * warmup_ratio)))
    if step <= warmup:
        return base_lr * (step / warmup)
    prog = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _find_input_dir_with(filename: str, substr: str) -> Path:
    return find_input_file(filename, substr).parent


def _load_locked_model_and_processor(
    lock_path: Path,
    *,
    device: str,
    adapter_dir: Path | None = None,
    precision: str = "float32",
) -> tuple[Any, Any, ReleaseLock, Path]:
    """Load SigLIP-2 + locked R2_dual_lora (verified SHA-256) with vision tower 100% frozen."""
    import torch
    from peft import PeftModel
    from transformers import AutoModel, AutoProcessor

    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=lock_path.parent)
    r2_path = lock.retrieval.adapter.verify_on_disk(lock_path.parent)
    target_dir = adapter_dir if adapter_dir is not None else r2_path.parent
    if adapter_dir is not None:
        if not (adapter_dir / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"Adapter weights missing: {adapter_dir / 'adapter_model.safetensors'}")

    dtype = torch.float16 if precision == "float16" else torch.float32
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REV)
    base = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=dtype).to(device)
    model = PeftModel.from_pretrained(base, str(target_dir), is_trainable=True)

    # Freeze EVERYTHING, then unfreeze strictly text-tower LoRA weights.
    for name, p in model.named_parameters():
        p.requires_grad = ("text_model" in name) and ("lora_" in name)
    return model, processor, lock, r2_path


def _snapshot_vision_fingerprint(model: Any) -> dict[str, float]:
    """Compute lightweight deterministic L2 norm summary of ALL vision-tower parameters."""
    import torch

    total_norm = 0.0
    count = 0
    with torch.inference_mode():
        for name, p in model.named_parameters():
            if "vision_model" in name:
                total_norm += float(p.detach().float().pow(2).sum().item())
                count += 1
    return {"vision_param_tensors": count, "vision_l2_sq_sum": total_norm}


def _encode_texts_torch(model: Any, processor: Any, texts: list[str], device: str, batch_size: int = 128) -> np.ndarray:
    import torch

    if not texts:
        return np.zeros((0, 1152), dtype=np.float32)
    model.eval()
    normed = [normalize_query_vi(t, lowercase=True) for t in texts]
    chunks: list[np.ndarray] = []
    for i in range(0, len(normed), batch_size):
        inp = processor(
            text=normed[i : i + batch_size], padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        ).to(device)
        with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
            feat = unwrap_feature_tensor(model.get_text_features(**inp)).float()
        chunks.append(torch.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
    return validate_and_normalize_embeddings(np.concatenate(chunks, axis=0), expected_dim=1152)


def _encode_images_torch(model: Any, processor: Any, paths: list[Path], device: str, batch_size: int = 64) -> np.ndarray:
    import concurrent.futures
    import torch
    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    if not paths:
        return np.zeros((0, 1152), dtype=np.float32)
    model.eval()
    chunks: list[np.ndarray] = []

    def _open_rgb(p: Path) -> Any:
        with Image.open(p) as im:
            if im.mode == "P" or "transparency" in im.info:
                return im.convert("RGBA").convert("RGB")
            return im.convert("RGB")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for i in range(0, len(paths), batch_size):
            batch_paths = paths[i : i + batch_size]
            imgs = list(ex.map(_open_rgb, batch_paths))
            inp = processor(images=imgs, return_tensors="pt").to(device)
            with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
                feat = unwrap_feature_tensor(model.get_image_features(**inp)).float()
            chunks.append(torch.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
            if (i + batch_size) % 512 == 0 or (i + batch_size) >= len(paths):
                print(f"[encode_img] {min(i + batch_size, len(paths))}/{len(paths)}", flush=True)
    return validate_and_normalize_embeddings(np.concatenate(chunks, axis=0), expected_dim=1152)


def _encode_videos_torch(model: Any, processor: Any, paths: list[Path], device: str, num_frames: int = 4, batch_size: int = 64) -> np.ndarray:
    import torch

    if not paths:
        return np.zeros((0, 1152), dtype=np.float32)
    model.eval()
    flat_frames = [im for p in paths for im in sample_uniform_frames(p, num_frames=num_frames)]
    chunks: list[np.ndarray] = []
    for i in range(0, len(flat_frames), batch_size):
        inp = processor(images=flat_frames[i : i + batch_size], return_tensors="pt").to(device)
        with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
            feat = unwrap_feature_tensor(model.get_image_features(**inp)).float()
        chunks.append(torch.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
    frame_embs = np.concatenate(chunks, axis=0).reshape(len(paths), num_frames, -1)
    clip_embs = np.stack([aggregate_frame_embeddings(frame_embs[i], method="mean") for i in range(len(paths))])
    return validate_and_normalize_embeddings(clip_embs, expected_dim=1152)


def _eval_viinfo_split(
    txt_embs: np.ndarray,
    img_embs: np.ndarray,
    img_ids: list[str],
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute Recall@1/5/10, AllRequiredRecall@5, Precision@3, MRR, nDCG@10 on ViInfographicVQA."""
    sim = compute_similarity_matrix(txt_embs, img_embs)
    qids = [str(it["question_id"]) for it in items]
    qrels = {str(it["question_id"]): set(it["image_paths"]) for it in items}
    metrics, per_q = evaluate_rankings(sim, qids, img_ids, qrels, ks=(1, 5, 10))
    all_req_5 = 0
    prec_3 = 0.0
    for it, row in zip(items, per_q):
        gt = set(it["image_paths"])
        top5 = set(row["top_k_docs"][:5])
        top3 = row["top_k_docs"][:3]
        if gt.issubset(top5):
            all_req_5 += 1
        prec_3 += sum(1 for d in top3 if d in gt) / 3.0
    n = max(len(items), 1)
    return {
        "Recall@1": metrics["Recall@1"],
        "Recall@5": metrics["Recall@5"],
        "Recall@10": metrics["Recall@10"],
        "AllRequiredRecall@5": round(all_req_5 / n, 6),
        "Precision@3": round(prec_3 / n, 6),
        "MRR": metrics["MRR"],
        "nDCG@10": metrics["nDCG@10"],
        "num_queries": len(items),
        "num_docs": len(img_ids),
    }, per_q


def _eval_all_dev(
    model: Any,
    processor: Any,
    device: str,
    *,
    ov_dev_ids: list[str],
    ov_dev_img_embs: np.ndarray,
    ov_dev_qids: list[str],
    ov_dev_qtexts: list[str],
    ov_dev_t2i_q: dict[str, set[str]],
    ov_dev_i2t_q: dict[str, set[str]],
    ms_dev_ids: list[str],
    ms_dev_clip_embs: np.ndarray,
    ms_dev_qids: list[str],
    ms_dev_qtexts: list[str],
    ms_dev_qrels: dict[str, set[str]],
    val300_items: list[dict[str, Any]],
    val300_img_ids: list[str],
    val300_img_embs: np.ndarray,
) -> dict[str, Any]:
    """Fast validation across all 3 datasets reusing frozen cached vision embeddings."""
    ov_t = _encode_texts_torch(model, processor, ov_dev_qtexts, device)
    ov_sim = compute_similarity_matrix(ov_t, ov_dev_img_embs)
    ov_t2i, _ = evaluate_rankings(ov_sim, ov_dev_qids, ov_dev_ids, ov_dev_t2i_q)
    ov_i2t, _ = evaluate_rankings(ov_sim.T, ov_dev_ids, ov_dev_qids, ov_dev_i2t_q)

    ms_t = _encode_texts_torch(model, processor, ms_dev_qtexts, device)
    ms_sim = compute_similarity_matrix(ms_t, ms_dev_clip_embs)
    ms_m, _ = evaluate_rankings(ms_sim, ms_dev_qids, ms_dev_ids, ms_dev_qrels)

    v_t = _encode_texts_torch(model, processor, [it["question"] for it in val300_items], device)
    v_m, _ = _eval_viinfo_split(v_t, val300_img_embs, val300_img_ids, val300_items)

    return {
        "openviic_dev_t2i": ov_t2i,
        "openviic_dev_i2t": ov_i2t,
        "msvd_dev_t2v": ms_m,
        "viinfo_val300": v_m,
    }


def _save_resumable_lora_ckpt(
    ckpt_dir: Path,
    *,
    model: Any,
    optimizer: Any,
    scheduler_state: dict[str, Any],
    rng: random.Random,
    global_step: int,
    epoch: int,
    data_cursor: int,
    exposure_count: int,
    dataset_hash: str,
    config_hash: str,
    best_val_metric: float | None,
) -> CheckpointMetadata:
    import torch

    def _writer(staging: Path) -> CheckpointMetadata:
        adapter_dir = staging / "adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_dir))
        opt_p = staging / "optimizer.pt"
        sch_p = staging / "scheduler.json"
        rng_p = staging / "rng_state.pt"
        torch.save(optimizer.state_dict(), opt_p)
        sch_p.write_text(json.dumps(scheduler_state, indent=2) + "\n", encoding="utf-8")
        rng_payload = {
            "python_random": rng.getstate(),
            "numpy_random": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }
        torch.save(rng_payload, rng_p)
        weights_rel = "adapter/adapter_model.safetensors"
        return CheckpointMetadata(
            checkpoint_kind="resumable_training",
            base_model_id=MODEL_ID,
            base_model_revision=MODEL_REV,
            global_step=global_step,
            epoch=epoch,
            dataset_hash=dataset_hash,
            config_hash=config_hash,
            adapter_weights_file=weights_rel,
            adapter_weights_sha256=file_sha256(staging / weights_rel),
            optimizer_state_file="optimizer.pt",
            optimizer_state_sha256=file_sha256(opt_p),
            scheduler_state_file="scheduler.json",
            scheduler_state_sha256=file_sha256(sch_p),
            rng_state_file="rng_state.pt",
            rng_state_sha256=file_sha256(rng_p),
            data_cursor=data_cursor,
            exposure_count=exposure_count,
            best_val_metric=best_val_metric,
        )

    return commit_checkpoint_directory(ckpt_dir, _writer)


def _restore_resumable_lora_ckpt(
    ckpt_dir: Path,
    model: Any,
    optimizer: Any,
    rng: random.Random,
    *,
    expected_dataset_hash: str,
    expected_config_hash: str,
) -> CheckpointMetadata:
    import torch
    from safetensors.torch import load_file

    meta = validate_resumable_checkpoint(ckpt_dir)
    if meta.dataset_hash != expected_dataset_hash:
        raise ValueError(f"Resume dataset_hash mismatch: {meta.dataset_hash} != {expected_dataset_hash}")
    if meta.config_hash != expected_config_hash:
        raise ValueError(f"Resume config_hash mismatch: {meta.config_hash} != {expected_config_hash}")

    state = load_file(str(ckpt_dir / meta.adapter_weights_file))
    missing, unexpected = model.load_state_dict(state, strict=False)
    del missing
    if unexpected:
        # PEFT safetensors keys omit '.default' adapter infix; load via PEFT set_peft_model_state_dict.
        from peft import set_peft_model_state_dict

        set_peft_model_state_dict(model, state)

    optimizer.load_state_dict(torch.load(ckpt_dir / str(meta.optimizer_state_file), map_location="cpu", weights_only=False))
    rng_payload = torch.load(ckpt_dir / str(meta.rng_state_file), map_location="cpu", weights_only=False)
    rng.setstate(rng_payload["python_random"])
    np.random.set_state(rng_payload["numpy_random"])
    torch.set_rng_state(rng_payload["torch_cpu"])
    if torch.cuda.is_available() and rng_payload.get("torch_cuda"):
        torch.cuda.set_rng_state_all(rng_payload["torch_cuda"])
    return meta


def _write_manifest(out: Path, kind: str, stage: str, run_id: str, source_sha: str, paths: list[Path], extra: dict[str, Any] | None = None) -> None:
    files: dict[str, str] = {}
    for fp in paths:
        if fp.is_file():
            files[fp.relative_to(out).as_posix()] = sha256_file(fp)
        elif fp.is_dir():
            for child in sorted(fp.rglob("*")):
                if child.is_file():
                    files[child.relative_to(out).as_posix()] = sha256_file(child)
    write_json(
        out / "manifest.json",
        {"schema_version": 2, "kind": kind, "stage": stage, "run_id": run_id, "source_sha256": source_sha, **(extra or {}), "files": files},
    )
    (out / "SUCCESS").write_text(f"{run_id}\n", encoding="utf-8")


def _load_splits_and_roots() -> dict[str, Any]:
    from huggingface_hub import snapshot_download
    import pandas as pd

    splits_dir = _find_input_dir_with("canonical_manifest.json", "vms-info-splits-private")
    vi_root = Path(snapshot_download(repo_id=VIINFO_REPO, repo_type="dataset", revision=VIINFO_REV))
    ms_root = Path(snapshot_download(repo_id=MSVD_REPO, repo_type="dataset", revision=MSVD_REV))
    df = pd.read_parquet(ms_root / "data" / "train.parquet")
    ms_all = [
        {"video": str(r["video"]), "captions": [str(x) for x in r["captions"]], "url": str(r.get("url") or r["video"])}
        for r in df.to_dict(orient="records")
    ]
    ms_train, ms_dev, _ = split_msvd_by_url_group(ms_all, seed=SEED, dev_ratio=0.15, test_ratio=0.15)
    elig = _load_jsonl(splits_dir / "eligible_full.jsonl")
    val300 = _load_jsonl(splits_dir / "val_300.jsonl")
    dev60 = _load_jsonl(splits_dir / "dev_60.jsonl")
    s_test = json.loads((vi_root / "data" / "single_test.json").read_text(encoding="utf-8"))
    m_test = json.loads((vi_root / "data" / "multi_test.json").read_text(encoding="utf-8"))
    test_imgs = {str(r["image_path"]).replace("\\", "/") for r in s_test}
    for r in m_test:
        test_imgs.update(str(p).replace("\\", "/") for p in r.get("image_paths", []))
    val_imgs = {p for r in val300 for p in r["image_paths"]}
    dev_imgs = {p for r in dev60 for p in r["image_paths"]}
    excl_imgs = val_imgs | dev_imgs | test_imgs
    return {
        "splits_dir": splits_dir,
        "vi_root": vi_root,
        "ms_root": ms_root,
        "ms_train": ms_train,
        "ms_dev": ms_dev,
        "eligible_full": elig,
        "val_300": val300,
        "dev_60": dev60,
        "excluded_imgs": excl_imgs,
    }


def _load_or_build_ocr_cache_map(splits_dir: Path) -> dict[str, str]:
    """Load merged EasyOCR cache JSON(s) mounted via Kaggle dataset inputs."""
    merged: dict[str, str] = {}
    for p in sorted(Path("/kaggle/input").rglob("ocr_cache*.json")):
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(payload.get("texts"), dict):
                merged.update({str(k): str(v) for k, v in payload["texts"].items()})
        except Exception:
            continue
    return merged


def _run_train_or_smoke(mode: str, out: Path, run_id: str, stage: str, source_sha: str) -> None:
    import torch

    t0 = time.perf_counter()
    device = "cuda"
    lock_path = find_input_file("release_lock.json", "vms-g4-locked-adapters-private")
    data = _load_splits_and_roots()
    vi_root, ms_root = data["vi_root"], data["ms_root"]

    elig_rels = sorted({p for r in data["eligible_full"] for p in r["image_paths"]})
    rel_to_canon, _rel_to_sha, dup_groups = build_image_sha_canonical_map(elig_rels, vi_root)
    canon_ids = sorted(set(rel_to_canon.values()))
    anchors, audit = build_infographic_anchors(
        data["eligible_full"],
        rel_to_canonical=rel_to_canon,
        max_positives_per_anchor=4,
        excluded_image_ids=data["excluded_imgs"],
    )
    print(f"[{mode}] audit={audit} dup_groups={len(dup_groups)}", flush=True)

    load_prec = "float16" if mode == "baseline_e0" else "float32"
    model, processor, lock, r2_path = _load_locked_model_and_processor(lock_path, device=device, precision=load_prec)
    vis_fp_before = _snapshot_vision_fingerprint(model)
    n_vis_grad = sum(1 for n, p in model.named_parameters() if "vision_model" in n and p.requires_grad)
    n_txt_grad = sum(1 for n, p in model.named_parameters() if "text_model" in n and p.requires_grad)
    n_txt_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    assert n_vis_grad == 0, f"Expected 0 trainable vision params, got {n_vis_grad}"
    assert n_txt_grad > 0, "Expected trainable text-tower LoRA params"
    print(f"[{mode}] frozen_vis_tensors={vis_fp_before['vision_param_tensors']} txt_lora_trainable={n_txt_params}/{total_params}", flush=True)

    # Check if cached frozen vision embeddings exist in mounted Kaggle inputs.
    def _try_load_cached_npz(filename: str) -> dict[str, Any] | None:
        cands = sorted(Path("/kaggle/input").rglob(filename))
        if not cands:
            return None
        z = np.load(cands[0], allow_pickle=False)
        return {k: z[k] for k in z.files}

    # Build/load frozen vision embeddings for eligible images + MSVD train clips + 3 dev splits.
    emb_cache = _try_load_cached_npz("e0_vision_cache.npz")
    if emb_cache is not None and "elig_ids" in emb_cache:
        print(f"[{mode}] Loaded frozen E0 vision cache from input", flush=True)
        elig_ids = [str(x) for x in emb_cache["elig_ids"].tolist()]
        elig_embs = emb_cache["elig_embs"].astype(np.float32)
        ms_tr_ids = [str(x) for x in emb_cache["ms_tr_ids"].tolist()]
        ms_tr_embs = emb_cache["ms_tr_embs"].astype(np.float32)
        ov_dev_ids = [str(x) for x in emb_cache["ov_dev_ids"].tolist()]
        ov_dev_embs = emb_cache["ov_dev_embs"].astype(np.float32)
        ms_dev_ids = [str(x) for x in emb_cache["ms_dev_ids"].tolist()]
        ms_dev_embs = emb_cache["ms_dev_embs"].astype(np.float32)
        v300_ids = [str(x) for x in emb_cache["v300_ids"].tolist()]
        v300_embs = emb_cache["v300_embs"].astype(np.float32)
    else:
        t_enc = time.perf_counter()
        if mode == "smoke":
            # Fast bounded smoke slice: keep all positives of the first 64 anchors + 32 MSVD clips.
            smoke_anc = anchors[:64]
            smoke_ids = sorted({pid for a in smoke_anc for pid in a.positive_image_ids} | set(canon_ids[:64]))
            elig_ids = smoke_ids
            anchors = smoke_anc
            elig_embs = _encode_images_torch(model, processor, [vi_root / r for r in elig_ids], device, batch_size=64)
            ms_tr_ids = [r["video"] for r in data["ms_train"][:32]]
            ms_tr_embs = _encode_videos_torch(model, processor, [ms_root / v for v in ms_tr_ids], device, num_frames=4, batch_size=64)
            ov_dev_ids, ov_dev_embs = [], np.zeros((0, 1152), dtype=np.float32)
            ms_dev_ids, ms_dev_embs = [], np.zeros((0, 1152), dtype=np.float32)
            v300_ids, v300_embs = [], np.zeros((0, 1152), dtype=np.float32)
        else:
            elig_ids = canon_ids
            elig_embs = _encode_images_torch(model, processor, [vi_root / r for r in elig_ids], device, batch_size=64)
            ms_tr_ids = [r["video"] for r in data["ms_train"]]
            ms_tr_embs = _encode_videos_torch(model, processor, [ms_root / v for v in ms_tr_ids], device, num_frames=4, batch_size=64)
            ov_dev_root = _find_input_dir_with("dev.json", "vms-openviic-dev")
            ov_dev_ids, ov_dev_paths, _, _, _, _ = load_openviic_split(ov_dev_root / "dev.json", ov_dev_root / "images", require_existing_images=True)
            ov_dev_embs = _encode_images_torch(model, processor, ov_dev_paths, device, batch_size=64)
            ms_dev_ids = [r["video"] for r in data["ms_dev"]]
            ms_dev_embs = _encode_videos_torch(model, processor, [ms_root / v for v in ms_dev_ids], device, num_frames=4, batch_size=64)
            v300_ids = sorted({p for r in data["val_300"] for p in r["image_paths"]})
            v300_embs = _encode_images_torch(model, processor, [vi_root / r for r in v300_ids], device, batch_size=64)
        print(f"[{mode}] Encoded frozen vision caches in {time.perf_counter()-t_enc:.1f}s (elig={len(elig_ids)} ms_tr={len(ms_tr_ids)} ov_dev={len(ov_dev_ids)})", flush=True)

    if mode != "smoke":
        ov_dev_root = _find_input_dir_with("dev.json", "vms-openviic-dev")
        ov_dev_ids_chk, _, ov_dev_qids, ov_dev_qtexts, ov_dev_t2i_q, ov_dev_i2t_q = load_openviic_split(
            ov_dev_root / "dev.json", ov_dev_root / "images", require_existing_images=True
        )
        assert ov_dev_ids_chk == ov_dev_ids
        ms_dev_ids_chk, ms_dev_qids, ms_dev_qtexts, ms_dev_qrels = load_msvd_queries(data["ms_dev"], max_captions_per_clip=5)
        assert ms_dev_ids_chk == ms_dev_ids
        dev_eval_kwargs = dict(
            ov_dev_ids=ov_dev_ids, ov_dev_img_embs=ov_dev_embs, ov_dev_qids=ov_dev_qids, ov_dev_qtexts=ov_dev_qtexts,
            ov_dev_t2i_q=ov_dev_t2i_q, ov_dev_i2t_q=ov_dev_i2t_q,
            ms_dev_ids=ms_dev_ids, ms_dev_clip_embs=ms_dev_embs, ms_dev_qids=ms_dev_qids, ms_dev_qtexts=ms_dev_qtexts,
            ms_dev_qrels=ms_dev_qrels, val300_items=data["val_300"], val300_img_ids=v300_ids, val300_img_embs=v300_embs,
        )
    else:
        dev_eval_kwargs = {}

    if mode == "baseline_e0":
        e0_dev = _eval_all_dev(model, processor, device, **dev_eval_kwargs)
        print(f"[baseline_e0] DEV={json.dumps(e0_dev)}", flush=True)
        # Cache E0 anchor text embeddings & semantic hard negatives for E2!
        q_embs = _encode_texts_torch(model, processor, [a.question for a in anchors], device, batch_size=128)
        sem_negs = mine_semantic_hard_negatives(q_embs, elig_embs, elig_ids, anchors, band_start=5, band_end=35, max_per_anchor=16)
        mine_path = out / "semantic_neg_cache.json"
        mine_sha = save_mining_cache(
            mine_path, kind="e0_semantic_hard_negatives",
            model_adapter_sha256=lock.retrieval.adapter.sha256,
            data_hash=sha256_file(data["splits_dir"] / "eligible_full.jsonl"),
            semantic_neg_map=sem_negs, lexical_neg_map={},
            meta={"band_start": 5, "band_end": 35, "num_anchors": len(anchors), "num_canon_images": len(elig_ids)},
        )
        # Also evaluate E0 on OpenViIC test + MSVD-Vi test + ViInfographicVQA dev_60 & frozen_50 gallery!
        ov_test_root = _find_input_dir_with("test.json", "vms-openviic-test")
        ov_t_ids, ov_t_paths, ov_t_qids, ov_t_qtexts, ov_t_t2i, ov_t_i2t = load_openviic_split(ov_test_root / "test.json", ov_test_root / "images")
        ov_t_img_embs = _encode_images_torch(model, processor, ov_t_paths, device)
        ov_t_txt_embs = _encode_texts_torch(model, processor, ov_t_qtexts, device)
        ov_t_sim = compute_similarity_matrix(ov_t_txt_embs, ov_t_img_embs)
        ov_t_t2i_m, _ = evaluate_rankings(ov_t_sim, ov_t_qids, ov_t_ids, ov_t_t2i)
        ov_t_i2t_m, _ = evaluate_rankings(ov_t_sim.T, ov_t_ids, ov_t_qids, ov_t_i2t)

        ms_test_root = _find_input_dir_with("test_rows.json", "vms-msvd-vi-test")
        ms_t_rows = json.loads((ms_test_root / "test_rows.json").read_text(encoding="utf-8"))
        ms_t_ids, ms_t_qids, ms_t_qtexts, ms_t_qrels = load_msvd_queries(ms_t_rows, max_captions_per_clip=5)
        ms_t_paths = [ms_test_root / cid if (ms_test_root / cid).is_file() else ms_test_root / "videos" / cid for cid in ms_t_ids]
        ms_t_clip_embs = _encode_videos_torch(model, processor, ms_t_paths, device)
        ms_t_txt_embs = _encode_texts_torch(model, processor, ms_t_qtexts, device)
        ms_t_m, _ = evaluate_rankings(compute_similarity_matrix(ms_t_txt_embs, ms_t_clip_embs), ms_t_qids, ms_t_ids, ms_t_qrels)

        e0_cache_path = out / "e0_vision_cache.npz"
        np.savez_compressed(
            e0_cache_path,
            elig_ids=np.array(elig_ids), elig_embs=elig_embs.astype(np.float16),
            ms_tr_ids=np.array(ms_tr_ids), ms_tr_embs=ms_tr_embs.astype(np.float16),
            ov_dev_ids=np.array(ov_dev_ids), ov_dev_embs=ov_dev_embs.astype(np.float16),
            ms_dev_ids=np.array(ms_dev_ids), ms_dev_embs=ms_dev_embs.astype(np.float16),
            v300_ids=np.array(v300_ids), v300_embs=v300_embs.astype(np.float16),
            ov_test_ids=np.array(ov_t_ids), ov_test_embs=ov_t_img_embs.astype(np.float16),
            ms_test_ids=np.array(ms_t_ids), ms_test_embs=ms_t_clip_embs.astype(np.float16),
        )
        rep_path = out / "baseline_e0_report.json"
        write_json(rep_path, {
            "schema_version": 1, "mode": "baseline_e0", "run_id": run_id,
            "r2_adapter_sha256": lock.retrieval.adapter.sha256,
            "audit": audit, "dup_groups": dup_groups,
            "semantic_neg_cache_sha256": mine_sha,
            "dev": e0_dev,
            "test_reproduced": {"openviic_test_t2i": ov_t_t2i_m, "openviic_test_i2t": ov_t_i2t_m, "msvd_test_t2v": ms_t_m},
            "elapsed_s": round(time.perf_counter() - t0, 2),
        })
        _write_manifest(out, "infographic_retrieval_baseline_e0", stage, run_id, source_sha, [rep_path, mine_path, e0_cache_path])
        return

    # Shared frozen embedding lookup tensors on GPU (fast, zero vision forward!).
    elig_id_to_idx = {gid: i for i, gid in enumerate(elig_ids)}
    elig_tensor = torch.from_numpy(elig_embs).float().to(device)
    ms_tr_id_to_idx = {vid: i for i, vid in enumerate(ms_tr_ids)}
    ms_tr_tensor = torch.from_numpy(ms_tr_embs).float().to(device)
    ms_tr_set = set(ms_tr_ids)
    ms_replay_pairs = [
        (r["video"], normalize_query_vi(txt, lowercase=True))
        for r in data["ms_train"]
        if r["video"] in ms_tr_set
        for txt in extract_unique_captions(r.get("captions", []), limit=4)
    ]

    # Load hard-negative maps for E2 (or smoke test).
    sem_neg_map: dict[str, list[str]] = {}
    lex_neg_map: dict[str, list[str]] = {}
    if mode in ("train_e2", "smoke"):
        sem_cands = sorted(Path("/kaggle/input").rglob("semantic_neg_cache.json"))
        if sem_cands:
            sem_neg_map = dict(json.loads(sem_cands[0].read_text(encoding="utf-8")).get("semantic_neg_map") or {})
        else:
            q_embs = _encode_texts_torch(model, processor, [a.question for a in anchors[: (64 if mode == "smoke" else len(anchors))]], device, batch_size=128)
            sem_neg_map = mine_semantic_hard_negatives(q_embs, elig_embs, elig_ids, anchors[: q_embs.shape[0]])
        ocr_texts = _load_or_build_ocr_cache_map(data["splits_dir"])
        if ocr_texts:
            canon_ocr = {gid: ocr_texts.get(gid, "") for gid in elig_ids}
            bm25 = build_ocr_bm25_index(canon_ocr)
            lex_neg_map = mine_lexical_hard_negatives(bm25, anchors, band_start=2, band_end=25, max_per_anchor=12)
        print(f"[{mode}] mined sem_anchors={len(sem_neg_map)} lex_anchors={len(lex_neg_map)} ocr_docs={len(ocr_texts)}", flush=True)
        if mode == "train_e2" and not lex_neg_map:
            print("[train_e2] WARNING: no OCR cache mounted; semantic hard negatives + in-batch only.", flush=True)

    # Verify zero positive leaks in mined hard negatives!
    fn_leaks = 0
    for anc in anchors:
        ps = set(anc.positive_image_ids)
        for nid in (sem_neg_map.get(anc.anchor_id) or []):
            if nid in ps:
                fn_leaks += 1
        for nid in (lex_neg_map.get(anc.anchor_id) or []):
            if nid in ps:
                fn_leaks += 1
    assert fn_leaks == 0, f"Hard negative mining leaked {fn_leaks} positives!"

    # Training hyperparameters (identical budget between E1 and E2!).
    lr = float(os.environ.get("VMS_INFO_LR", "2e-5"))
    epochs = int(os.environ.get("VMS_INFO_EPOCHS", "1"))
    b_info = int(os.environ.get("VMS_INFO_BATCH", "24"))
    b_msvd = int(os.environ.get("VMS_INFO_REPLAY_BATCH", "16"))
    grad_accum = int(os.environ.get("VMS_INFO_GRAD_ACCUM", "2"))
    replay_w = float(os.environ.get("VMS_INFO_REPLAY_WEIGHT", "0.5"))
    use_hard_negs = mode == "train_e2" or mode == "smoke"
    balance_pn = mode == "train_e2" or mode == "smoke"
    steps_per_epoch = max(1, math.ceil(len(anchors) / b_info))
    total_micro_steps = 6 if mode == "smoke" else steps_per_epoch * epochs
    total_opt_steps = max(1, math.ceil(total_micro_steps / grad_accum))
    ds_hash = sha256_file(data["splits_dir"] / "eligible_full.jsonl")
    cfg_hash = canonical_json_sha256({
        "mode": mode, "lr": lr, "epochs": epochs, "b_info": b_info, "b_msvd": b_msvd,
        "grad_accum": grad_accum, "replay_w": replay_w, "use_hard_negs": use_hard_negs, "balance_pn": balance_pn,
        "base_adapter_sha256": lock.retrieval.adapter.sha256, "seed": SEED,
    })

    random.seed(SEED)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    anchor_order = list(anchors)
    rng.shuffle(anchor_order)
    ms_order = list(ms_replay_pairs)
    rng.shuffle(ms_order)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    logit_scale = model.base_model.model.logit_scale
    logit_bias = model.base_model.model.logit_bias

    # Smoke test: measure EasyOCR speed on 10 train images + exact resume round-trip!
    ocr_bench_info: dict[str, Any] = {}
    if mode == "smoke":
        ocr_ad = VietnameseOCRAdapter(lang="vi", backend="easyocr", max_side=960)
        ocr_ad.load()
        t_ocr0 = time.perf_counter()
        non_empty = 0
        for rel in elig_ids[:10]:
            spans = ocr_ad.extract_text(vi_root / rel)
            if format_ocr_context(spans, source_image_id=None, min_confidence=0.25, max_chars=2400):
                non_empty += 1
        dt = time.perf_counter() - t_ocr0
        ocr_bench_info = {"images": 10, "max_side": 960, "elapsed_s": round(dt, 2), "avg_ms": round(dt * 100.0, 1), "non_empty": non_empty}
        del ocr_ad
        print(f"[smoke] EasyOCR@960: {ocr_bench_info}", flush=True)

    if mode != "smoke":
        e0_dev = _eval_all_dev(model, processor, device, **dev_eval_kwargs)
        print(f"[{mode}] STEP0_DEV={json.dumps(e0_dev)}", flush=True)
    else:
        e0_dev = {}

    losses: list[float] = []
    grad_norms: list[float] = []
    opt_step = 0
    cursor = 0
    ms_cursor = 0
    best_score = -1.0
    best_dir = out / "best_lora_adapter"
    eval_history: list[dict[str, Any]] = []
    smoke_ckpt_dir = out / "smoke_ckpt"
    resume_max_loss_diff = 0.0
    opt.zero_grad(set_to_none=True)
    t_train = time.perf_counter()

    def _run_micro(batch_anc: list[InfographicAnchor], ms_batch: list[tuple[str, str]]) -> tuple[Any, dict[str, Any]]:
        cand_ids, pos_np, ign_np = assemble_infographic_batch_candidates(
            batch_anc, elig_ids, rng,
            semantic_neg_map=sem_neg_map if use_hard_negs else None,
            lexical_neg_map=lex_neg_map if use_hard_negs else None,
            num_sem_per_anchor=2 if use_hard_negs else 0,
            num_lex_per_anchor=1 if use_hard_negs else 0,
            num_random_negs=24,
            max_candidates=128,
        )
        v_idx = torch.tensor([elig_id_to_idx[c] for c in cand_ids], dtype=torch.long, device=device)
        v_info = elig_tensor[v_idx]
        inp_t = processor(
            text=[a.normalized_question for a in batch_anc],
            padding="max_length", max_length=64, truncation=True, return_tensors="pt",
        ).to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            t_info = unwrap_feature_tensor(model.get_text_features(**inp_t))
        info_res = multi_positive_sigmoid_loss(
            v_info, t_info, cand_ids, [a.anchor_id for a in batch_anc],
            logit_scale, logit_bias,
            pos_mask_override=torch.from_numpy(pos_np).to(device),
            ignore_mask=torch.from_numpy(ign_np).to(device),
            balance_pos_neg=balance_pn,
        )
        ms_vids = list(dict.fromkeys(v for v, _ in ms_batch))
        mv_idx = torch.tensor([ms_tr_id_to_idx[v] for v in ms_vids], dtype=torch.long, device=device)
        v_ms = ms_tr_tensor[mv_idx]
        inp_mt = processor(
            text=[q for _, q in ms_batch], padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        ).to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            t_ms = unwrap_feature_tensor(model.get_text_features(**inp_mt))
        ms_res = multi_positive_sigmoid_loss(v_ms, t_ms, ms_vids, [v for v, _ in ms_batch], logit_scale, logit_bias)
        tot = info_res["loss"] + replay_w * ms_res["loss"]
        return tot, {"info": float(info_res["loss"].item()), "msvd": float(ms_res["loss"].item()), "pos": info_res["pos_count"], "neg": info_res["neg_count"], "cands": len(cand_ids)}

    model.train()
    eval_every = max(1, total_micro_steps // 2)
    for micro in range(1, total_micro_steps + 1):
        if cursor + b_info > len(anchor_order):
            rng.shuffle(anchor_order)
            cursor = 0
        if ms_cursor + b_msvd > len(ms_order):
            rng.shuffle(ms_order)
            ms_cursor = 0
        b_anc = anchor_order[cursor : cursor + b_info]
        cursor += b_info
        b_ms = ms_order[ms_cursor : ms_cursor + b_msvd]
        ms_cursor += b_msvd

        loss_raw, info = _run_micro(b_anc, b_ms)
        if not torch.isfinite(loss_raw):
            raise RuntimeError(f"[{mode}] Non-finite loss at micro={micro}: {loss_raw.item()}")
        (loss_raw / grad_accum).backward()
        losses.append(round(float(loss_raw.item()), 5))

        if micro % grad_accum == 0 or micro == total_micro_steps:
            opt_step += 1
            lr_now = _cosine_lr(opt_step, total_opt_steps, lr)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0))
            if not math.isfinite(gn):
                raise RuntimeError(f"[{mode}] Non-finite grad_norm at opt_step={opt_step}: {gn}")
            grad_norms.append(round(gn, 4))
            opt.step()
            opt.zero_grad(set_to_none=True)
            if opt_step % 25 == 0 or opt_step == total_opt_steps or mode == "smoke":
                print(f"[{mode}] opt_step={opt_step}/{total_opt_steps} lr={lr_now:.2e} loss={losses[-1]:.4f} info={info['info']:.4f} msvd={info['msvd']:.4f} pos={info['pos']} neg={info['neg']} gn={gn:.3f} elapsed={time.perf_counter()-t_train:.1f}s", flush=True)

        # Verify exact checkpoint resume round-trip in smoke mode!
        if mode == "smoke" and micro == 4:
            _save_resumable_lora_ckpt(
                smoke_ckpt_dir, model=model, optimizer=opt, scheduler_state={"opt_step": opt_step},
                rng=rng, global_step=opt_step, epoch=1, data_cursor=cursor, exposure_count=micro * b_info,
                dataset_hash=ds_hash, config_hash=cfg_hash, best_val_metric=None,
            )
            saved_loss = float(loss_raw.item())
            # Reload state into same model/opt & compare exact next micro loss (no step).
            _restore_resumable_lora_ckpt(
                smoke_ckpt_dir, model, opt, rng, expected_dataset_hash=ds_hash, expected_config_hash=cfg_hash
            )
            model.train()
            with torch.inference_mode():
                l_recheck, _ = _run_micro(b_anc, b_ms)
            resume_max_loss_diff = abs(float(l_recheck.item()) - saved_loss)
            print(f"[smoke] resume_recheck_loss_diff={resume_max_loss_diff:.6f}", flush=True)

        if mode != "smoke" and (micro % eval_every == 0 or micro == total_micro_steps):
            ev = _eval_all_dev(model, processor, device, **dev_eval_kwargs)
            eval_history.append({"micro_step": micro, "opt_step": opt_step, "dev": ev})
            print(f"[{mode}] EVAL micro={micro}: {json.dumps(ev)}", flush=True)
            # Selection score strictly on validation: prioritize ViInfo val_300 R@5 while penalizing any old-task drop!
            vi_r5 = ev["viinfo_val300"]["Recall@5"]
            ov_drop = max(0.0, e0_dev["openviic_dev_t2i"]["Recall@1"] - ev["openviic_dev_t2i"]["Recall@1"])
            ms_drop = max(0.0, e0_dev["msvd_dev_t2v"]["Recall@1"] - ev["msvd_dev_t2v"]["Recall@1"])
            sel_score = vi_r5 - 2.0 * (ov_drop + ms_drop)
            if sel_score > best_score:
                best_score = sel_score
                best_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(best_dir))
            model.train()

    vis_fp_after = _snapshot_vision_fingerprint(model)
    vis_delta = abs(vis_fp_after["vision_l2_sq_sum"] - vis_fp_before["vision_l2_sq_sum"])
    assert vis_delta == 0.0, f"Vision tower drifted! delta={vis_delta}"
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

    if mode != "smoke":
        _save_resumable_lora_ckpt(
            out / "final_resumable_ckpt", model=model, optimizer=opt, scheduler_state={"opt_step": opt_step},
            rng=rng, global_step=opt_step, epoch=epochs, data_cursor=cursor, exposure_count=total_micro_steps * b_info,
            dataset_hash=ds_hash, config_hash=cfg_hash, best_val_metric=round(best_score, 6),
        )

    rp = out / f"{mode}_report.json"
    write_json(rp, {
        "schema_version": 1, "mode": mode, "run_id": run_id,
        "base_adapter_sha256": lock.retrieval.adapter.sha256,
        "config": {"lr": lr, "epochs": epochs, "b_info": b_info, "b_msvd": b_msvd, "grad_accum": grad_accum, "replay_w": replay_w, "use_hard_negs": use_hard_negs, "balance_pn": balance_pn},
        "audit": audit, "dup_groups": dup_groups, "fn_leaks": fn_leaks,
        "vision_l2_delta": vis_delta, "text_lora_trainable_params": n_txt_params,
        "step0_dev": e0_dev, "eval_history": eval_history, "best_selection_score": round(best_score, 6),
        "losses": losses, "grad_norms": grad_norms,
        "peak_vram_mb": peak_vram_mb, "train_s": round(time.perf_counter() - t_train, 2),
        "ocr_bench": ocr_bench_info, "resume_recheck_loss_diff": round(resume_max_loss_diff, 6),
        "python": platform.python_version(), "torch": torch.__version__,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    })
    extra_paths = [rp]
    if best_dir.is_dir():
        extra_paths.append(best_dir)
    if (out / "final_resumable_ckpt").is_dir():
        extra_paths.append(out / "final_resumable_ckpt")
    _write_manifest(out, f"infographic_retrieval_{mode}", stage, run_id, source_sha, extra_paths)
    print(f"[{mode}] COMPLETE vis_delta={vis_delta} peak_vram_mb={peak_vram_mb} elapsed_s={time.perf_counter()-t0:.1f}", flush=True)


def _run_mine_ocr(out: Path, run_id: str, stage: str, source_sha: str) -> None:
    t0 = time.perf_counter()
    data = _load_splits_and_roots()
    vi_root = data["vi_root"]
    elig_rels = sorted({p for r in data["eligible_full"] for p in r["image_paths"]})
    rel_to_canon, _, _ = build_image_sha_canonical_map(elig_rels, vi_root)
    canon_ids = sorted(set(rel_to_canon.values()))
    shard_idx = int(os.environ.get("VMS_OCR_SHARD_IDX", "0"))
    num_shards = int(os.environ.get("VMS_OCR_NUM_SHARDS", "1"))
    max_side = int(os.environ.get("VMS_OCR_MAX_SIDE", "960"))
    todo = [gid for i, gid in enumerate(canon_ids) if i % num_shards == shard_idx]
    print(f"[mine_ocr] shard={shard_idx}/{num_shards} todo={len(todo)}/{len(canon_ids)} max_side={max_side}", flush=True)

    ad = VietnameseOCRAdapter(lang="vi", backend="easyocr", max_side=max_side)
    ad.load()
    texts: dict[str, str] = {}
    lats_ms: list[float] = []
    for idx, gid in enumerate(todo, start=1):
        ti = time.perf_counter()
        spans = ad.extract_text(vi_root / gid)
        lats_ms.append(round((time.perf_counter() - ti) * 1000.0, 1))
        texts[gid] = format_ocr_context(spans, source_image_id=None, min_confidence=0.25, max_chars=2400)
        if idx % 200 == 0 or idx == len(todo):
            print(f"[mine_ocr] {idx}/{len(todo)} avg_ms={sum(lats_ms)/len(lats_ms):.1f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    cp = out / f"ocr_cache_elig_s{shard_idx}of{num_shards}.json"
    write_json(cp, {
        "schema_version": 3, "backend": "easyocr", "max_side": max_side,
        "shard_idx": shard_idx, "num_shards": num_shards, "count": len(texts),
        "non_empty": sum(1 for v in texts.values() if v.strip()),
        "texts": texts, "avg_ms": round(sum(lats_ms) / max(len(lats_ms), 1), 1),
    })
    _write_manifest(out, "infographic_ocr_cache", stage, run_id, source_sha, [cp])


def _run_eval_final(out: Path, run_id: str, stage: str, source_sha: str) -> None:
    """Compare E0 vs candidate adapters on validation, optional WiSE-FT sweep, frozen tests, and RAG."""
    import torch
    from safetensors.torch import load_file, save_file

    t0 = time.perf_counter()
    device = "cuda"
    lock_path = find_input_file("release_lock.json", "vms-g4-locked-adapters-private")
    data = _load_splits_and_roots()
    vi_root, ms_root = data["vi_root"], data["ms_root"]

    model, processor, lock, r2_path = _load_locked_model_and_processor(lock_path, device=device, precision="float16")
    r2_state = load_file(str(r2_path))

    # Discover candidate adapters from mounted Kaggle inputs.
    cand_adapters: dict[str, Path] = {"E0_locked": r2_path.parent}
    for key, env_k in (("E1", "VMS_E1_ADAPTER_DIR"), ("E2", "VMS_E2_ADAPTER_DIR")):
        explicit = os.environ.get(env_k, "").strip()
        if explicit and Path(explicit).is_dir():
            cand_adapters[key] = Path(explicit)
    if len(cand_adapters) == 1:
        for p in sorted(Path("/kaggle/input").rglob("best_lora_adapter/adapter_model.safetensors")):
            tag = "E2" if "e2" in str(p).lower() else ("E1" if "e1" in str(p).lower() else p.parents[2].name)
            cand_adapters[tag] = p.parent
    print(f"[eval_final] candidates={list(cand_adapters.keys())}", flush=True)

    # Load or compute dev/test embeddings (vision tower is 100% frozen!).
    ov_dev_root = _find_input_dir_with("dev.json", "vms-openviic-dev")
    ov_dev_ids, ov_dev_paths, ov_dev_qids, ov_dev_qtexts, ov_dev_t2i, ov_dev_i2t = load_openviic_split(ov_dev_root / "dev.json", ov_dev_root / "images", require_existing_images=True)
    ov_dev_embs = _encode_images_torch(model, processor, ov_dev_paths, device)
    ms_dev_ids, ms_dev_qids, ms_dev_qtexts, ms_dev_qrels = load_msvd_queries(data["ms_dev"], max_captions_per_clip=5)
    ms_dev_embs = _encode_videos_torch(model, processor, [ms_root / v for v in ms_dev_ids], device)
    v300_ids = sorted({p for r in data["val_300"] for p in r["image_paths"]})
    v300_embs = _encode_images_torch(model, processor, [vi_root / r for r in v300_ids], device)

    def _eval_state(m: Any, proc: Any, st: dict[str, Any]) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
        from peft import set_peft_model_state_dict

        set_peft_model_state_dict(m, st)
        ov_t = _encode_texts_torch(m, proc, ov_dev_qtexts, device)
        ov_sim = compute_similarity_matrix(ov_t, ov_dev_embs)
        ov_t2i_m, ov_t2i_q = evaluate_rankings(ov_sim, ov_dev_qids, ov_dev_ids, ov_dev_t2i)
        ov_i2t_m, ov_i2t_q = evaluate_rankings(ov_sim.T, ov_dev_ids, ov_dev_qids, ov_dev_i2t)
        ms_t = _encode_texts_torch(m, proc, ms_dev_qtexts, device)
        ms_m, ms_q = evaluate_rankings(compute_similarity_matrix(ms_t, ms_dev_embs), ms_dev_qids, ms_dev_ids, ms_dev_qrels)
        v_t = _encode_texts_torch(m, proc, [it["question"] for it in data["val_300"]], device)
        v_m, v_q = _eval_viinfo_split(v_t, v300_embs, v300_ids, data["val_300"])
        return (
            {"openviic_dev_t2i": ov_t2i_m, "openviic_dev_i2t": ov_i2t_m, "msvd_dev_t2v": ms_m, "viinfo_val300": v_m},
            {"ov_t2i": ov_t2i_q, "ov_i2t": ov_i2t_q, "ms_t2v": ms_q, "vi_val300": v_q},
        )

    dev_results: dict[str, Any] = {}
    dev_per_q: dict[str, Any] = {}
    for name, ad_dir in cand_adapters.items():
        st = load_file(str(ad_dir / "adapter_model.safetensors"))
        res, pq = _eval_state(model, processor, st)
        dev_results[name] = res
        dev_per_q[name] = pq
        print(f"[eval_final] DEV[{name}]={json.dumps(res)}", flush=True)

    # Bounded WiSE-FT recovery on validation ONLY if best candidate regresses on OpenViIC or MSVD-Vi dev!
    e0_d = dev_results["E0_locked"]
    wise_results: dict[str, Any] = {}
    best_name = "E0_locked"
    best_state = r2_state
    best_vi_r5 = e0_d["viinfo_val300"]["Recall@5"]

    for name, ad_dir in cand_adapters.items():
        if name == "E0_locked":
            continue
        cand_d = dev_results[name]
        ok_old = (
            cand_d["openviic_dev_t2i"]["Recall@1"] >= e0_d["openviic_dev_t2i"]["Recall@1"] - 0.002
            and cand_d["openviic_dev_i2t"]["Recall@1"] >= e0_d["openviic_dev_i2t"]["Recall@1"] - 0.002
            and cand_d["msvd_dev_t2v"]["Recall@1"] >= e0_d["msvd_dev_t2v"]["Recall@1"] - 0.002
        )
        if ok_old and cand_d["viinfo_val300"]["Recall@5"] > best_vi_r5:
            best_name = name
            best_state = load_file(str(ad_dir / "adapter_model.safetensors"))
            best_vi_r5 = cand_d["viinfo_val300"]["Recall@5"]
        elif not ok_old:
            tuned_st = load_file(str(ad_dir / "adapter_model.safetensors"))
            for alpha in (0.2, 0.4, 0.6, 0.8):
                merged = interpolate_lora_state_dict(r2_state, tuned_st, alpha)
                w_key = f"{name}_wise_a{alpha}"
                wr, wpq = _eval_state(model, processor, merged)
                wise_results[w_key] = wr
                dev_results[w_key] = wr
                dev_per_q[w_key] = wpq
                w_ok = (
                    wr["openviic_dev_t2i"]["Recall@1"] >= e0_d["openviic_dev_t2i"]["Recall@1"] - 0.002
                    and wr["openviic_dev_i2t"]["Recall@1"] >= e0_d["openviic_dev_i2t"]["Recall@1"] - 0.002
                    and wr["msvd_dev_t2v"]["Recall@1"] >= e0_d["msvd_dev_t2v"]["Recall@1"] - 0.002
                )
                print(f"[eval_final] WISE[{w_key}] ok_old={w_ok} vi_r5={wr['viinfo_val300']['Recall@5']}", flush=True)
                if w_ok and wr["viinfo_val300"]["Recall@5"] > best_vi_r5:
                    best_name = w_key
                    best_state = merged
                    best_vi_r5 = wr["viinfo_val300"]["Recall@5"]

    # Freeze winner on validation! Save winning adapter dir cleanly before touching held-out test.
    win_dir = out / "winner_lora_adapter"
    win_dir.mkdir(parents=True, exist_ok=True)
    save_file(best_state, str(win_dir / "adapter_model.safetensors"))
    (win_dir / "adapter_config.json").write_text((r2_path.parent / "adapter_config.json").read_text(encoding="utf-8"), encoding="utf-8")

    # Paired bootstrap CIs vs E0 on validation.
    paired_cis: dict[str, Any] = {}
    if best_name != "E0_locked":
        for k, metric in (("ov_t2i", "recall_1"), ("ov_i2t", "recall_1"), ("ms_t2v", "recall_1"), ("vi_val300", "recall_5")):
            paired_cis[f"{best_name}_vs_E0_{k}_{metric}"] = compute_paired_bootstrap_ci(
                [r[metric] for r in dev_per_q[best_name][k]],
                [r[metric] for r in dev_per_q["E0_locked"][k]],
                seed=SEED,
            )

    # Held-out test evaluation (E0 vs frozen winner ONLY — zero test selection!).
    from peft import set_peft_model_state_dict

    ov_test_root = _find_input_dir_with("test.json", "vms-openviic-test")
    ov_t_ids, ov_t_paths, ov_t_qids, ov_t_qtexts, ov_t_t2i, ov_t_i2t = load_openviic_split(ov_test_root / "test.json", ov_test_root / "images")
    ov_t_img_embs = _encode_images_torch(model, processor, ov_t_paths, device)
    ms_test_root = _find_input_dir_with("test_rows.json", "vms-msvd-vi-test")
    ms_t_rows = json.loads((ms_test_root / "test_rows.json").read_text(encoding="utf-8"))
    ms_t_ids, ms_t_qids, ms_t_qtexts, ms_t_qrels = load_msvd_queries(ms_t_rows, max_captions_per_clip=5)
    ms_t_paths = [ms_test_root / cid if (ms_test_root / cid).is_file() else ms_test_root / "videos" / cid for cid in ms_t_ids]
    ms_t_clip_embs = _encode_videos_torch(model, processor, ms_t_paths, device)

    test_res: dict[str, Any] = {}
    for label, st in (("E0_locked", r2_state), (best_name, best_state)):
        if label in test_res:
            continue
        set_peft_model_state_dict(model, st)
        ot = _encode_texts_torch(model, processor, ov_t_qtexts, device)
        osim = compute_similarity_matrix(ot, ov_t_img_embs)
        o_t2i_m, _ = evaluate_rankings(osim, ov_t_qids, ov_t_ids, ov_t_t2i)
        o_i2t_m, _ = evaluate_rankings(osim.T, ov_t_ids, ov_t_qids, ov_t_i2t)
        mt = _encode_texts_torch(model, processor, ms_t_qtexts, device)
        m_m, _ = evaluate_rankings(compute_similarity_matrix(mt, ms_t_clip_embs), ms_t_qids, ms_t_ids, ms_t_qrels)
        test_res[label] = {"openviic_test_t2i": o_t2i_m, "openviic_test_i2t": o_i2t_m, "msvd_test_t2v": m_m}
        print(f"[eval_final] TEST[{label}]={json.dumps(test_res[label])}", flush=True)

    # End-to-end ViInfographicVQA frozen_50 RAG comparison (BM25 vs winner visual vs RRF) with locked Qwen3-VL!
    frozen_qa_p = find_input_file("frozen_qa.json", "vms-viinfographic-test")
    f_items = normalize_qa_items(json.loads(frozen_qa_p.read_text(encoding="utf-8")))
    f_root = frozen_qa_p.parent
    all_f_imgs = sorted(p for p in (f_root / "images").rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    f_gal_ids = [p.relative_to(f_root).as_posix() for p in all_f_imgs]
    f_gal_embs = _encode_images_torch(model, processor, all_f_imgs, device)
    set_peft_model_state_dict(model, best_state)
    f_q_embs = _encode_texts_torch(model, processor, [it["question"] for it in f_items], device)
    win_vis_m, win_vis_pq = _eval_viinfo_split(f_q_embs, f_gal_embs, f_gal_ids, f_items)

    # Unload SigLIP-2 before loading Qwen3-VL on 1x T4 (zero OOM).
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()

    ocr_cache = _load_or_build_ocr_cache_map(data["splits_dir"])
    if not all(gid in ocr_cache for gid in f_gal_ids):
        oad = VietnameseOCRAdapter(lang="vi", backend="easyocr", max_side=1280)
        oad.load()
        for gid in f_gal_ids:
            if gid not in ocr_cache:
                ocr_cache[gid] = format_ocr_context(oad.extract_text(f_root / gid), source_image_id=None, min_confidence=0.25, max_chars=2400)
        del oad
        gc.collect()
        torch.cuda.empty_cache()
    bm25_f = build_ocr_bm25_index({gid: ocr_cache.get(gid, "") for gid in f_gal_ids})

    # Rank lists for frozen_50 gallery.
    r1_top3 = [[d for d, _ in bm25_f.search(it["question"], top_k=10)][:3] for it in f_items]
    vis_top3 = [r["top_k_docs"][:3] for r in win_vis_pq]
    rrf_top3 = [[d for d, _ in hybrid_retrieve_rrf(it["question"], r["top_k_docs"][:20], bm25_f, rrf_k=60, top_n=10)][:3] for it, r in zip(f_items, win_vis_pq)]

    core_dir_env = os.environ.get("VMS_CORE_DIR", "").strip()
    rp_cand = (Path(core_dir_env) / "configs" / "releases" / "runtime_policy.json") if core_dir_env else Path("configs/releases/runtime_policy.json")
    rt = AIRuntime(
        ServingSettings(
            release_lock_path=lock_path,
            runtime_policy_path=rp_cand,
            release_base_dir=lock_path.parent,
            ai_device="cuda",
            ai_enable_local_load=True,
            ai_verify_adapter_files=True,
            ai_gpu_concurrency=1,
            ai_queue_max_size=4,
            ai_inference_timeout_s=60.0,
        )
    )
    rt.qa_adapter()
    from PIL import Image

    rag_cmp: dict[str, Any] = {}
    for rtag, top3_lists in (("R1_ocr_bm25_k3", r1_top3), ("R_visual_winner_k3", vis_top3), ("R2_rrf_winner_k3", rrf_top3)):
        preds = []
        for it, chosen in zip(f_items, top3_lists):
            imgs = [Image.open(f_root / rel).convert("RGB") for rel in chosen]
            ev = [EvidenceItem(f"ev_{k}", rel, "image", ocr_text=ocr_cache.get(rel) or None) for k, rel in enumerate(chosen)]
            prompt = f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {it['question']}"
            raw_ans, lt, _ = rt.generate_auxiliary_text(prompt=prompt, images=imgs, max_new_tokens=rt.effective_qa_config.max_new_tokens, use_adapter=True)
            resp = wrap_direct_answer_as_grounded_response(raw_ans, ev, qa_mode="QA-C0", latency_ms=lt)
            audit_r = resp.grounding_audit
            row = score_qa_prediction(
                it,
                pred_answer=resp.answer_vi,
                status=resp.status,
                latency_ms=lt,
                citation_reference_valid=bool(audit_r.citation_reference_valid) if audit_r else False,
                citation_complete=bool(audit_r.citation_complete) if audit_r else False,
                semantic_claim_support_status="unannotated_not_evaluated",
            )
            preds.append(row)
        rag_cmp[rtag] = summarize_qa_predictions(preds)["overall"]
        print(f"[eval_final] RAG[{rtag}]={rag_cmp[rtag]}", flush=True)
    rt.shutdown()

    rp = out / "eval_final_report.json"
    write_json(rp, {
        "schema_version": 1, "mode": "eval_final", "run_id": run_id,
        "selected_winner": best_name,
        "winner_adapter_sha256": file_sha256(win_dir / "adapter_model.safetensors"),
        "dev_results": dev_results, "wise_ft_results": wise_results,
        "paired_bootstrap_dev_vs_e0": paired_cis,
        "frozen_test_results": test_res,
        "viinfo_frozen50_visual_retrieval": win_vis_m,
        "viinfo_frozen50_rag_comparison": rag_cmp,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    })
    _write_manifest(out, "infographic_retrieval_eval_final", stage, run_id, source_sha, [rp, win_dir])


def main() -> None:
    run_id = os.environ["VMS_RUN_ID"]
    stage = os.environ.get("VMS_STAGE", "infographic-retrieval-ft")
    source_sha = os.environ["VMS_SOURCE_SHA256"]
    out = Path(os.environ["VMS_OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    mode = os.environ.get("VMS_INFO_MODE", "smoke").strip().lower()
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported VMS_INFO_MODE={mode!r}; expected one of {SUPPORTED_MODES}")
    _install_deps(need_ocr=mode in ("smoke", "mine_ocr", "eval_final"), need_qa=(mode == "eval_final"))
    if mode == "mine_ocr":
        _run_mine_ocr(out, run_id, stage, source_sha)
    elif mode == "eval_final":
        _run_eval_final(out, run_id, stage, source_sha)
    else:
        _run_train_or_smoke(mode, out, run_id, stage, source_sha)


if __name__ == "__main__":
    main()
