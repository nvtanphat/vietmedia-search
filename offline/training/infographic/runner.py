"""Runner orchestration for SigLIP-2 infographic retrieval baseline and fine-tuning."""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation.validation.common import find_input_file, sha256_file
from src.vietmedia.perception.ocr_asr import VietnameseOCRAdapter, format_ocr_context

from .baseline_e0 import run_baseline_e0_stage
from .checkpoint import load_text_lora_siglip
from .data import (
    DEFAULT_SEED,
    build_image_sha_canonical_map,
    build_infographic_anchors,
    build_msvd_replay_pairs,
    load_infographic_splits_and_roots,
    load_ocr_cache_map,
)
from .eval_ops import eval_all_dev
from .mining import assert_zero_fn_leaks, mine_lexical_hard_negatives
from .runner_io import load_dev_eval_kwargs, load_or_encode_vision_cache, run_mine_ocr, write_info_manifest
from .trainer import InfoTrainConfig, run_infographic_training

__all__ = ["load_dev_eval_kwargs", "run_mine_ocr", "run_train_or_baseline", "write_info_manifest"]


def _write_train_report(
    out: Path,
    meta: tuple[str, str, str, str],
    adapter_sha: str,
    audit: dict[str, Any],
    dup_groups: list[list[str]],
    fn_leaks: int,
    ocr_bench_info: dict[str, Any],
    res: dict[str, Any],
    torch_mod: Any,
    t0: float,
) -> None:
    from offline.evaluation import write_json

    mode, run_id, stage, source_sha = meta
    rp = out / f"{mode}_report.json"
    report_extra = {k: v for k, v in res.items() if k not in ("best_dir", "final_ckpt_dir")}
    report = {
        "schema_version": 1,
        "mode": mode,
        "run_id": run_id,
        "base_adapter_sha256": adapter_sha,
        "audit": audit,
        "dup_groups": dup_groups,
        "fn_leaks": fn_leaks,
        "ocr_bench": ocr_bench_info,
        "python": platform.python_version(),
        "torch": torch_mod.__version__,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        **report_extra,
    }
    write_json(rp, report)
    write_info_manifest(
        out,
        f"infographic_retrieval_{mode}",
        stage,
        run_id,
        source_sha,
        [rp, *[res[k] for k in ("best_dir", "final_ckpt_dir") if res[k]]],
    )


def _build_train_kw(
    mode: str,
    model: Any,
    processor: Any,
    lock: Any,
    device: str,
    meta: tuple[Path, str, str, str, str],
    data: dict[str, Any],
    dev_kw: dict[str, Any],
    vision: tuple[Any, ...],
    negs: tuple[dict[str, list[str]], dict[str, list[str]]],
) -> dict[str, Any]:
    out, _, _, _, ds_hash = meta
    anchors, elig_ids, elig_embs, ms_tr_ids, ms_tr_embs = vision[:5]
    sem_neg_map, lex_neg_map = negs
    on_eval = (lambda m, p: eval_all_dev(m, p, device, **dev_kw)) if mode != "smoke" else None
    return dict(
        model=model,
        processor=processor,
        cfg=_build_info_train_cfg(mode),
        anchors=anchors,
        elig_ids=elig_ids,
        elig_embs=elig_embs,
        ms_tr_ids=ms_tr_ids,
        ms_tr_embs=ms_tr_embs,
        ms_replay_pairs=build_msvd_replay_pairs(data["ms_train"], set(ms_tr_ids)),
        sem_neg_map=sem_neg_map,
        lex_neg_map=lex_neg_map,
        base_adapter_sha256=lock.retrieval.adapter.sha256,
        dataset_hash=ds_hash,
        out_dir=out,
        device=device,
        on_eval=on_eval,
    )


def _run_train_stage(
    mode: str,
    model: Any,
    processor: Any,
    lock: Any,
    device: str,
    meta: tuple[Path, str, str, str, str],
    data: dict[str, Any],
    dev_kw: dict[str, Any],
    audit_info: tuple[dict[str, Any], list[list[str]]],
    vision: tuple[Any, ...],
    t0: float,
) -> None:
    import torch

    out, run_id, stage, source_sha, _ = meta
    anchors, elig_ids, elig_embs = vision[:3]
    sem_neg_map, lex_neg_map, fn_leaks = _prepare_hard_neg_maps(
        mode, model, processor, anchors, elig_embs, elig_ids, device
    )
    ocr_bench = _run_smoke_ocr_bench(data["vi_root"], elig_ids) if mode == "smoke" else {}
    res = run_infographic_training(
        **_build_train_kw(mode, model, processor, lock, device, meta, data, dev_kw, vision, (sem_neg_map, lex_neg_map))
    )
    _write_train_report(
        out,
        (mode, run_id, stage, source_sha),
        lock.retrieval.adapter.sha256,
        audit_info,
        fn_leaks,
        ocr_bench,
        res,
        torch,
        t0,
    )


def run_train_or_baseline(mode: str, out: Path, run_id: str, stage: str, source_sha: str) -> None:
    """Execute smoke, baseline_e0 caching, train_e1, or train_e2 infographic retrieval run."""
    t0, device = time.perf_counter(), "cuda"
    data, audit, dup_groups, model, processor, lock, vision, ds_hash = _prepare_model_and_anchors(mode, device)
    ov_dev_ids, ov_dev_embs, ms_dev_ids, ms_dev_embs, v300_ids, v300_embs = vision[5:]
    dev_kw = (
        {}
        if mode == "smoke"
        else load_dev_eval_kwargs(data, ov_dev_ids, ov_dev_embs, ms_dev_ids, ms_dev_embs, v300_ids, v300_embs)
    )
    meta = (out, run_id, stage, source_sha, ds_hash)
    if mode == "baseline_e0":
        run_baseline_e0_stage(model, processor, lock, device, meta, dev_kw, (audit, dup_groups), vision, t0)
        return
    _run_train_stage(mode, model, processor, lock, device, meta, data, dev_kw, (audit, dup_groups), vision, t0)


def _prepare_hard_neg_maps(
    mode: str, model: Any, processor: Any, anchors: list[Any], elig_embs: np.ndarray, elig_ids: list[str], device: str
) -> tuple[dict[str, list[str]], dict[str, list[str]], int]:
    from offline.evaluation.infographic_eval import encode_texts
    from src.vietmedia.qa import build_ocr_bm25_index

    from .mining import mine_semantic_hard_negatives

    sem_neg_map: dict[str, list[str]] = {}
    lex_neg_map: dict[str, list[str]] = {}
    if mode in ("train_e2", "smoke"):
        sem_cands = sorted(Path("/kaggle/input").rglob("semantic_neg_cache.json"))
        sem_neg_map = (
            dict(json.loads(sem_cands[0].read_text(encoding="utf-8")).get("semantic_neg_map") or {})
            if sem_cands
            else mine_semantic_hard_negatives(
                encode_texts(model, processor, [a.question for a in anchors], device), elig_embs, elig_ids, anchors
            )
        )
        ocr_texts = load_ocr_cache_map()
        if ocr_texts:
            lex_neg_map = mine_lexical_hard_negatives(
                build_ocr_bm25_index({gid: ocr_texts.get(gid, "") for gid in elig_ids}), anchors
            )
    return sem_neg_map, lex_neg_map, assert_zero_fn_leaks(anchors, sem_neg_map, lex_neg_map)


def _run_smoke_ocr_bench(vi_root: Path, elig_ids: list[str]) -> dict[str, Any]:
    ocr_ad = VietnameseOCRAdapter(lang="vi", backend="easyocr", max_side=960)
    ocr_ad.load()
    t_o0 = time.perf_counter()
    non_empty = sum(
        1
        for rel in elig_ids[:10]
        if format_ocr_context(
            ocr_ad.extract_text(vi_root / rel), source_image_id=None, min_confidence=0.25, max_chars=2400
        )
    )
    dt = time.perf_counter() - t_o0
    del ocr_ad
    return {
        "images": 10,
        "max_side": 960,
        "elapsed_s": round(dt, 2),
        "avg_ms": round(dt * 100.0, 1),
        "non_empty": non_empty,
    }


def _build_info_train_cfg(mode: str) -> InfoTrainConfig:
    return InfoTrainConfig(
        mode=mode,
        lr=float(os.environ.get("VMS_INFO_LR", "2e-5")),
        epochs=int(os.environ.get("VMS_INFO_EPOCHS", "1")),
        b_info=int(os.environ.get("VMS_INFO_BATCH", "24")),
        b_msvd=int(os.environ.get("VMS_INFO_REPLAY_BATCH", "16")),
        grad_accum=int(os.environ.get("VMS_INFO_GRAD_ACCUM", "2")),
        replay_w=float(os.environ.get("VMS_INFO_REPLAY_WEIGHT", "0.5")),
        use_hard_negs=mode in ("train_e2", "smoke"),
        balance_pn=mode in ("train_e2", "smoke"),
        seed=DEFAULT_SEED,
    )


def _prepare_model_and_anchors(mode: str, device: str) -> tuple[Any, ...]:
    lock_path = find_input_file("release_lock.json", "vms-g4-locked-adapters-private")
    splits_dir = find_input_file("canonical_manifest.json", "vms-info-splits-private").parent
    data = load_infographic_splits_and_roots(splits_dir, seed=DEFAULT_SEED)
    elig_rels = sorted({p for r in data["eligible_full"] for p in r["image_paths"]})
    rel_to_canon, _, dup_groups = build_image_sha_canonical_map(elig_rels, data["vi_root"])
    canon_ids = sorted(set(rel_to_canon.values()))
    anchors, audit = build_infographic_anchors(
        data["eligible_full"],
        rel_to_canonical=rel_to_canon,
        max_positives_per_anchor=4,
        excluded_image_ids=data["excluded_imgs"],
    )
    model, processor, lock, _ = load_text_lora_siglip(
        lock_path, device=device, precision="float16" if mode == "baseline_e0" else "float32"
    )
    vision = load_or_encode_vision_cache(mode, model, processor, data, anchors, canon_ids, device)
    ds_hash = sha256_file(splits_dir / "eligible_full.jsonl")
    return data, audit, dup_groups, model, processor, lock, vision, ds_hash
