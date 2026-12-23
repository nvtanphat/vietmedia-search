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


def _audit_and_split_val300() -> tuple[dict[str, Any], dict[str, str], Path, Path]:
    val_p = find_input_file("val_300.jsonl", "vms-info-splits-private")
    dev_p = find_input_file("dev_60.jsonl", "vms-info-splits-private")
    elig_p = find_input_file("eligible_full.jsonl", "vms-info-splits-private")
    f50_p = find_input_file("frozen_qa.json", "vms-viinfographic-test")
    f50_ocr_p = find_input_file("ocr_cache_v3_frozen_50_easyocr.json", "vms-info-splits-private")

    val_items = normalize_qa_items(load_jsonl(val_p))
    dev_items = normalize_qa_items(load_jsonl(dev_p))
    elig_items = load_jsonl(elig_p)
    f50_items = normalize_qa_items(json.loads(f50_p.read_text(encoding="utf-8")))

    val_imgs = {p for it in val_items for p in it["image_paths"]}
    leakage = {
        "val_vs_elig_img_overlap": len(val_imgs & {p for it in elig_items for p in it.get("image_paths", [])}),
        "val_vs_dev_img_overlap": len(val_imgs & {p for it in dev_items for p in it["image_paths"]}),
        "val_vs_frozen50_img_overlap": len(val_imgs & {p for it in f50_items for p in it["image_paths"]}),
    }
    if leakage["val_vs_elig_img_overlap"] > 0 or leakage["val_vs_dev_img_overlap"] > 0:
        raise RuntimeError(f"Leakage detected in val_300: {leakage}")

    sel_idx, cal_idx, hold_idx = build_connected_component_splits(val_items, fractions=(0.4, 0.2, 0.4), seed=42)
    sel_items = [val_items[i] for i in sel_idx]
    cal_items = [val_items[i] for i in cal_idx]
    hold_items = [val_items[i] for i in hold_idx]
    si, ci, hi = ({p for x in grp for p in x["image_paths"]} for grp in (sel_items, cal_items, hold_items))
    if (si & ci) or (si & hi) or (ci & hi):
        raise RuntimeError("Connected-component split produced overlapping images")

    ds_hashes = {
        "val_300_jsonl": sha256_file(val_p),
        "dev_60_jsonl": sha256_file(dev_p),
        "eligible_full_jsonl": sha256_file(elig_p),
        "frozen_qa_json": sha256_file(f50_p),
        "frozen_ocr_cache": sha256_file(f50_ocr_p),
    }
    data = {
        "val_items": val_items,
        "sel_items": sel_items,
        "cal_items": cal_items,
        "hold_items": hold_items,
        "f50_items": f50_items,
        "val_gallery_ids": sorted(val_imgs),
        "leakage": leakage,
    }
    return data, ds_hashes, f50_p, f50_ocr_p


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
    bm25 = build_ocr_bm25_index(ocr_map)
    gal_mat = validate_and_normalize_embeddings(
        ret_enc.encode_images([img_map[g] for g in gallery_ids]),
        expected_dim=rt.embedding_dim,
    )
    emb_by_id = {g: gal_mat[i] for i, g in enumerate(gallery_ids)}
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
            if dm.get(flag):
                decomp_stats[flag] += 1
        decomp_stats["dropped_drift"] += int(dm.get("dropped_drift", 0))
        decomp_stats["dropped_invented_number"] += int(dm.get("dropped_invented_number", 0))

    all_qs = sorted({sq for sqs, _, _ in subqs.values() for sq in sqs})
    sim = validate_and_normalize_embeddings(ret_enc.encode_texts(all_qs), expected_dim=rt.embedding_dim) @ gal_mat.T
    vis_ranked = {q: [gallery_ids[int(j)] for j in np.argsort(-sim[i])[:25]] for i, q in enumerate(all_qs)}
    vis_scores = {q: [round(float(sim[i, int(j)]), 6) for j in np.argsort(-sim[i])[:25]] for i, q in enumerate(all_qs)}
    return {
        "ocr": ocr_map,
        "ocr_meta": ocr_meta,
        "bm25": bm25,
        "emb_by_id": emb_by_id,
        "subqs": subqs,
        "decomp_stats": dict(decomp_stats),
        "vis_ranked": vis_ranked,
        "vis_scores": vis_scores,
    }


def _evaluate_configs(
    rt: AIRuntime,
    items: list[dict[str, Any]],
    bundle: dict[str, Any],
    img_map: dict[str, Path],
    config_names: list[str],
    *,
    split_tag: str,
    qa_cache: dict[tuple[Any, ...], tuple[dict[str, Any], dict[str, Any]]],
    r3_cache: dict[tuple[Any, ...], tuple[dict[str, Any], dict[str, Any]]],
    preds_out: list[dict[str, Any]],
    torch_mod: Any,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], int]:
    results: dict[str, Any] = {}
    rows_map: dict[str, list[dict[str, Any]]] = {}
    peak_bytes = 0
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
            qa_cache=qa_cache,
            r3_cache=r3_cache,
            preds_out=preds_out,
            split_tag=split_tag,
            torch_mod=torch_mod,
        )
        peak_bytes = max(peak_bytes, int(meta["peak_vram_reserved_bytes"]))
        results[name] = {**summ, "meta": meta}
        rows_map[name] = rows
    return results, rows_map, peak_bytes
