"""Multi-hop Multimodal RAG ablation suite orchestrator (B0 -> B3 + LOO + frozen_50).

Protocol on 1x Tesla T4:
- Connected-component disjoint `val_300` splits (`selection=120 / calibration=60 / holdout=120`).
- Zero overlap audit vs `eligible_full` (16,119), `dev_60`, and `frozen_50`.
- Per-config CUDA peak VRAM reset so rejected variants do not skew winner VRAM gates.
- Separate gates for the locked production selective policy (`frozen_a2`) vs candidate refit.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation import normalize_qa_items
from src.vietmedia.qa import build_ocr_bm25_index
from src.vietmedia.retrieval import validate_and_normalize_embeddings
from src.vietmedia.serving.runtime import AIRuntime

from ..common import (
    THRESHOLDS,
    build_connected_component_splits,
    find_input_file,
    sha256_file,
)
from .eval_ops import build_retrieval_plans, eval_plan
from .ocr_plans import decompose_query, extract_or_load_ocr, load_jsonl

_MULTI_ANLS_MIN = THRESHOLDS["multi_anls_min"]
_CONFIGS: dict[str, dict[str, bool]] = {
    "B0_bm25_k3": {"r1": False, "r2": False, "r3": False},
    "B1_bm25_r1_k3": {"r1": True, "r2": False, "r3": False},
    "B2_no_r1_r2": {"r1": False, "r2": True, "r3": False},
    "B2_r1_r2": {"r1": True, "r2": True, "r3": False},
    "B3_r1_r2_r3": {"r1": True, "r2": True, "r3": True},
}


def _collect_item_images(items: list[dict[str, Any]]) -> set[str]:
    imgs: set[str] = set()
    for it in items:
        imgs.update(it.get("image_paths") or [])
    return imgs


def _load_val300_sources() -> tuple[dict[str, Path], dict[str, list[dict[str, Any]]]]:
    paths = {
        "val": find_input_file("val_300.jsonl", "vms-info-splits-private"),
        "dev": find_input_file("dev_60.jsonl", "vms-info-splits-private"),
        "elig": find_input_file("eligible_full.jsonl", "vms-info-splits-private"),
        "f50": find_input_file("frozen_qa.json", "vms-viinfographic-test"),
        "f50_ocr": find_input_file("ocr_cache_v3_frozen_50_easyocr.json", "vms-info-splits-private"),
    }
    items = {
        "val": normalize_qa_items(load_jsonl(paths["val"])),
        "dev": normalize_qa_items(load_jsonl(paths["dev"])),
        "elig": load_jsonl(paths["elig"]),
        "f50": normalize_qa_items(json.loads(paths["f50"].read_text(encoding="utf-8"))),
    }
    return paths, items


def _audit_and_split_val300() -> tuple[dict[str, Any], dict[str, str], Path, Path]:
    paths, raw = _load_val300_sources()
    val_items = raw["val"]
    val_imgs = _collect_item_images(val_items)
    leakage = {
        "val_vs_elig_img_overlap": len(val_imgs & _collect_item_images(raw["elig"])),
        "val_vs_dev_img_overlap": len(val_imgs & _collect_item_images(raw["dev"])),
        "val_vs_frozen50_img_overlap": len(val_imgs & _collect_item_images(raw["f50"])),
    }
    if leakage["val_vs_elig_img_overlap"] > 0 or leakage["val_vs_dev_img_overlap"] > 0:
        raise RuntimeError(f"Leakage detected in val_300: {leakage}")
    sel_idx, cal_idx, hold_idx = build_connected_component_splits(val_items, fractions=(0.4, 0.2, 0.4), seed=42)
    sel_items, cal_items, hold_items = (
        [val_items[i] for i in sel_idx],
        [val_items[i] for i in cal_idx],
        [val_items[i] for i in hold_idx],
    )
    si, ci, hi = _collect_item_images(sel_items), _collect_item_images(cal_items), _collect_item_images(hold_items)
    if (si & ci) or (si & hi) or (ci & hi):
        raise RuntimeError("Connected-component split produced overlapping images")
    ds_hashes = {
        k: sha256_file(p)
        for k, p in zip(
            ("val_300_jsonl", "dev_60_jsonl", "eligible_full_jsonl", "frozen_qa_json", "frozen_ocr_cache"),
            paths.values(),
        )
    }
    data = {
        "val_items": val_items,
        "sel_items": sel_items,
        "cal_items": cal_items,
        "hold_items": hold_items,
        "f50_items": raw["f50"],
        "val_gallery_ids": sorted(val_imgs),
        "leakage": leakage,
    }
    return data, ds_hashes, paths["f50"], paths["f50_ocr"]


def _decompose_gallery_questions(
    rt: AIRuntime, items: list[dict[str, Any]]
) -> tuple[dict[str, tuple[list[str], float, dict[str, Any]]], dict[str, int]]:
    subqs: dict[str, tuple[list[str], float, dict[str, Any]]] = {}
    decomp_stats: Counter[str] = Counter()
    for it in items:
        q = it["question"]
        if q in subqs:
            continue
        sqs, lms, dm = decompose_query(rt, q)
        subqs[q] = (sqs, lms, dm)
        decomp_stats["total"] += 1
        for flag in ("triggered", "parse_ok", "used_fallback"):
            decomp_stats[flag] += int(bool(dm.get(flag)))
        decomp_stats["dropped_drift"] += int(dm.get("dropped_drift", 0))
        decomp_stats["dropped_invented_number"] += int(dm.get("dropped_invented_number", 0))
    return subqs, dict(decomp_stats)


def _build_gallery_bundle(
    rt: AIRuntime,
    ret_enc: Any,
    items: list[dict[str, Any]],
    gallery_ids: list[str],
    img_map: dict[str, Path],
    ocr_cache_path: Path,
    *,
    tag: str,
) -> dict[str, Any]:
    ocr_map, ocr_meta = extract_or_load_ocr(gallery_ids, img_map, ocr_cache_path, tag=tag)
    gal_mat = validate_and_normalize_embeddings(
        ret_enc.encode_images([img_map[g] for g in gallery_ids]), expected_dim=rt.embedding_dim
    )
    subqs, decomp_stats = _decompose_gallery_questions(rt, items)
    all_qs = sorted({sq for sqs, _, _ in subqs.values() for sq in sqs})
    sim = validate_and_normalize_embeddings(ret_enc.encode_texts(all_qs), expected_dim=rt.embedding_dim) @ gal_mat.T
    vis_ranked = {q: [gallery_ids[int(j)] for j in np.argsort(-sim[i])[:25]] for i, q in enumerate(all_qs)}
    vis_scores = {q: [round(float(sim[i, int(j)]), 6) for j in np.argsort(-sim[i])[:25]] for i, q in enumerate(all_qs)}
    return {
        "ocr": ocr_map,
        "ocr_meta": ocr_meta,
        "bm25": build_ocr_bm25_index(ocr_map),
        "emb_by_id": {g: gal_mat[i] for i, g in enumerate(gallery_ids)},
        "subqs": subqs,
        "decomp_stats": decomp_stats,
        "vis_ranked": vis_ranked,
        "vis_scores": vis_scores,
    }


def _evaluate_configs(
    rt: AIRuntime,
    items: list[dict[str, Any]],
    bundle: dict[str, Any],
    img_map: dict[str, Path],
    config_names: list[str],
    **kw: Any,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], int]:
    results, rows_map, peak_bytes = {}, {}, 0
    for name in config_names:
        cfg = _CONFIGS[name]
        sids, rks, lats = build_retrieval_plans(
            items,
            vis_ranked_by_q=bundle["vis_ranked"],
            bm25_idx=bundle["bm25"],
            emb_by_id=bundle["emb_by_id"],
            ocr_by_id=bundle["ocr"],
            subqs_by_q=bundle["subqs"],
            use_r1=cfg["r1"],
            use_r2=cfg["r2"],
        )
        rows, summ, meta = eval_plan(
            rt,
            items,
            name,
            sel_ids_by_q=sids,
            ranked_by_q=rks,
            extra_lat_ms_by_q=lats,
            img_map=img_map,
            use_r3=cfg["r3"],
            qa_cache=kw["qa_cache"],
            r3_cache=kw["r3_cache"],
            preds_out=kw["preds_out"],
            split_tag=kw["split_tag"],
            torch_mod=kw["torch_mod"],
        )
        peak_bytes = max(peak_bytes, int(meta["peak_vram_reserved_bytes"]))
        results[name], rows_map[name] = {**summ, "meta": meta}, rows
    return results, rows_map, peak_bytes
