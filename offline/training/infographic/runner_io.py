"""Manifest writing, vision cache loading, dev eval kwargs, and OCR mining for infographic runs."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation import load_msvd_queries, load_openviic_split, sha256_file, write_json
from offline.evaluation.infographic_eval import encode_images, encode_videos
from offline.evaluation.validation.common import find_input_file
from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context

from .data import DEFAULT_SEED, build_image_sha_canonical_map, load_infographic_splits_and_roots


def write_info_manifest(out: Path, kind: str, stage: str, run_id: str, source_sha: str, paths: list[Path]) -> None:
    """Write deterministic SHA-256 manifest and SUCCESS marker for infographic runs."""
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
        {
            "schema_version": 2,
            "kind": kind,
            "stage": stage,
            "run_id": run_id,
            "source_sha256": source_sha,
            "files": files,
        },
    )
    (out / "SUCCESS").write_text(f"{run_id}\n", encoding="utf-8")


def _try_load_cached_npz(filename: str) -> dict[str, Any] | None:
    cands = sorted(Path("/kaggle/input").rglob(filename))
    if not cands:
        return None
    z = np.load(cands[0], allow_pickle=False)
    return {k: z[k] for k in z.files}


def load_dev_eval_kwargs(
    data: dict[str, Any],
    ov_dev_ids: list[str],
    ov_dev_embs: np.ndarray,
    ms_dev_ids: list[str],
    ms_dev_embs: np.ndarray,
    v300_ids: list[str],
    v300_embs: np.ndarray,
) -> dict[str, Any]:
    """Assemble dev-set evaluation tensors and query maps for eval_all_dev."""
    ov_dev_root = find_input_file("dev.json", "vms-openviic-dev").parent
    ov_ids_chk, _, ov_qids, ov_qtexts, ov_t2i, ov_i2t = load_openviic_split(
        ov_dev_root / "dev.json", ov_dev_root / "images", require_existing_images=True
    )
    assert ov_ids_chk == ov_dev_ids
    ms_ids_chk, ms_qids, ms_qtexts, ms_qrels = load_msvd_queries(data["ms_dev"], max_captions_per_clip=5)
    assert ms_ids_chk == ms_dev_ids
    return dict(
        ov_dev_ids=ov_dev_ids,
        ov_dev_img_embs=ov_dev_embs,
        ov_dev_qids=ov_qids,
        ov_dev_qtexts=ov_qtexts,
        ov_dev_t2i_q=ov_t2i,
        ov_dev_i2t_q=ov_i2t,
        ms_dev_ids=ms_dev_ids,
        ms_dev_clip_embs=ms_dev_embs,
        ms_dev_qids=ms_qids,
        ms_dev_qtexts=ms_qtexts,
        ms_dev_qrels=ms_qrels,
        val300_items=data["val_300"],
        val300_img_ids=v300_ids,
        val300_img_embs=v300_embs,
    )


def run_mine_ocr(out: Path, run_id: str, stage: str, source_sha: str) -> None:
    """Shard-extract and cache EasyOCR text for eligible ViInfographicVQA images."""
    splits_dir = find_input_file("canonical_manifest.json", "vms-info-splits-private").parent
    data = load_infographic_splits_and_roots(splits_dir, seed=DEFAULT_SEED)
    vi_root = data["vi_root"]
    elig_rels = sorted({p for r in data["eligible_full"] for p in r["image_paths"]})
    rel_to_canon, _, _ = build_image_sha_canonical_map(elig_rels, vi_root)
    canon_ids = sorted(set(rel_to_canon.values()))
    shard_idx, num_shards = (
        int(os.environ.get("VMS_OCR_SHARD_IDX", "0")),
        int(os.environ.get("VMS_OCR_NUM_SHARDS", "1")),
    )
    max_side = int(os.environ.get("VMS_OCR_MAX_SIDE", "960"))
    todo = [gid for i, gid in enumerate(canon_ids) if i % num_shards == shard_idx]
    ad = VietnameseOCRAdapter(lang="vi", backend="easyocr", max_side=max_side)
    ad.load()
    texts: dict[str, str] = {}
    lats_ms: list[float] = []
    for gid in todo:
        ti = time.perf_counter()
        spans = ad.extract_text(vi_root / gid)
        lats_ms.append(round((time.perf_counter() - ti) * 1000.0, 1))
        texts[gid] = format_ocr_context(spans, source_image_id=None, min_confidence=0.25, max_chars=2400)
    cp = out / f"ocr_cache_elig_s{shard_idx}of{num_shards}.json"
    write_json(
        cp,
        {
            "schema_version": 3,
            "backend": "easyocr",
            "max_side": max_side,
            "shard_idx": shard_idx,
            "num_shards": num_shards,
            "count": len(texts),
            "non_empty": sum(bool(v.strip()) for v in texts.values()),
            "texts": texts,
            "avg_ms": round(sum(lats_ms) / max(len(lats_ms), 1), 1),
        },
    )
    write_info_manifest(out, "infographic_ocr_cache", stage, run_id, source_sha, [cp])


def _unpack_vision_cache(anchors: list[Any], emb_cache: dict[str, Any]) -> tuple[Any, ...]:
    return (
        anchors,
        [str(x) for x in emb_cache["elig_ids"].tolist()],
        emb_cache["elig_embs"].astype(np.float32),
        [str(x) for x in emb_cache["ms_tr_ids"].tolist()],
        emb_cache["ms_tr_embs"].astype(np.float32),
        [str(x) for x in emb_cache["ov_dev_ids"].tolist()],
        emb_cache["ov_dev_embs"].astype(np.float32),
        [str(x) for x in emb_cache["ms_dev_ids"].tolist()],
        emb_cache["ms_dev_embs"].astype(np.float32),
        [str(x) for x in emb_cache["v300_ids"].tolist()],
        emb_cache["v300_embs"].astype(np.float32),
    )


def _encode_smoke_vision_cache(
    model: Any, processor: Any, data: dict[str, Any], anchors: list[Any], canon_ids: list[str], device: str
) -> tuple[Any, ...]:
    anchors = anchors[:64]
    elig_ids = sorted({pid for a in anchors for pid in a.positive_image_ids} | set(canon_ids[:64]))
    ms_tr_ids = [r["video"] for r in data["ms_train"][:32]]
    empty = np.zeros((0, 1152), dtype=np.float32)
    return (
        anchors,
        elig_ids,
        encode_images(model, processor, [data["vi_root"] / r for r in elig_ids], device),
        ms_tr_ids,
        encode_videos(model, processor, [data["ms_root"] / v for v in ms_tr_ids], device),
        [],
        empty,
        [],
        empty,
        [],
        empty,
    )


def _encode_full_vision_cache(
    model: Any, processor: Any, data: dict[str, Any], anchors: list[Any], canon_ids: list[str], device: str
) -> tuple[Any, ...]:
    vi_root, ms_root = data["vi_root"], data["ms_root"]
    ov_dev_root = find_input_file("dev.json", "vms-openviic-dev").parent
    ov_dev_ids, ov_dev_paths, *_ = load_openviic_split(
        ov_dev_root / "dev.json", ov_dev_root / "images", require_existing_images=True
    )
    ms_tr_ids = [r["video"] for r in data["ms_train"]]
    ms_dev_ids = [r["video"] for r in data["ms_dev"]]
    v300_ids = sorted({p for r in data["val_300"] for p in r["image_paths"]})
    return (
        anchors,
        canon_ids,
        encode_images(model, processor, [vi_root / r for r in canon_ids], device),
        ms_tr_ids,
        encode_videos(model, processor, [ms_root / v for v in ms_tr_ids], device),
        ov_dev_ids,
        encode_images(model, processor, ov_dev_paths, device),
        ms_dev_ids,
        encode_videos(model, processor, [ms_root / v for v in ms_dev_ids], device),
        v300_ids,
        encode_images(model, processor, [vi_root / r for r in v300_ids], device),
    )


def load_or_encode_vision_cache(
    mode: str, model: Any, processor: Any, data: dict[str, Any], anchors: list[Any], canon_ids: list[str], device: str
) -> tuple[Any, ...]:
    """Load precomputed E0 vision embeddings cache or encode the required splits once."""
    emb_cache = _try_load_cached_npz("e0_vision_cache.npz")
    if emb_cache is not None and "elig_ids" in emb_cache:
        return _unpack_vision_cache(anchors, emb_cache)
    if mode == "smoke":
        return _encode_smoke_vision_cache(model, processor, data, anchors, canon_ids, device)
    return _encode_full_vision_cache(model, processor, data, anchors, canon_ids, device)


def _save_final_info_ckpt(kw: dict[str, Any], cfg: Any, out_dir: Path) -> None:
    if cfg.mode == "smoke":
        return
    kw["save_ckpt_fn"](
        out_dir / "final_resumable_ckpt",
        model=kw["model"],
        optimizer=kw["opt"],
        scheduler_state={"opt_step": kw["opt_step"], "ms_cursor": kw["ms_cursor"]},
        rng=kw["rng"],
        global_step=kw["opt_step"],
        epoch=cfg.epochs,
        data_cursor=kw["cursor"],
        exposure_count=kw["total_micro_steps"] * cfg.b_info,
        dataset_hash=kw["dataset_hash"],
        config_hash=kw["cfg_hash"],
        best_val_metric=round(kw["best_score"], 6),
    )


def finalize_infographic_training(**kw: Any) -> dict[str, Any]:
    """Verify frozen vision tower invariants, save final resumable checkpoint, and return summary."""
    model, cfg, out_dir, best_dir, torch_mod = kw["model"], kw["cfg"], kw["out_dir"], kw["best_dir"], kw["torch_mod"]
    vis_delta = abs(kw["snapshot_fn"](model)["vision_l2_sq_sum"] - kw["vis_fp_before"]["vision_l2_sq_sum"])
    if vis_delta != 0.0:
        raise RuntimeError(f"Vision tower drifted! delta={vis_delta}")
    _save_final_info_ckpt(kw, cfg, out_dir)
    peak_vram = (
        round(torch_mod.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch_mod.cuda.is_available() else 0.0
    )
    final_ckpt = out_dir / "final_resumable_ckpt"
    return {
        "config": kw["cfg_dict"],
        "config_hash": kw["cfg_hash"],
        "vision_l2_delta": vis_delta,
        "text_lora_trainable_params": kw["n_txt_params"],
        "step0_dev": kw["e0_dev"],
        "eval_history": kw["eval_history"],
        "best_selection_score": round(kw["best_score"], 6),
        "losses": kw["losses"],
        "grad_norms": kw["grad_norms"],
        "peak_vram_mb": peak_vram,
        "train_s": round(time.perf_counter() - kw["t_train"], 2),
        "resume_recheck_loss_diff": round(kw["resume_loss_diff"], 6),
        "best_dir": best_dir if best_dir.is_dir() else None,
        "final_ckpt_dir": final_ckpt if final_ckpt.is_dir() else None,
    }
