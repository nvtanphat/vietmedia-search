"""Runner orchestration for SigLIP-2 infographic retrieval baseline and fine-tuning."""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation import (
    compute_similarity_matrix,
    evaluate_rankings,
    load_msvd_queries,
    load_openviic_split,
    sha256_file,
    write_json,
)
from offline.evaluation.infographic_eval import encode_images, encode_texts, encode_videos, eval_all_dev
from offline.evaluation.validation.common import find_input_file
from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context
from src.vietmedia.qa import build_ocr_bm25_index

from .checkpoint import load_text_lora_siglip
from .data import (
    DEFAULT_SEED,
    build_image_sha_canonical_map,
    build_infographic_anchors,
    build_msvd_replay_pairs,
    load_infographic_splits_and_roots,
    load_ocr_cache_map,
)
from .mining import (
    assert_zero_fn_leaks,
    mine_lexical_hard_negatives,
    mine_semantic_hard_negatives,
    save_mining_cache,
)
from .runner_io import load_dev_eval_kwargs, load_or_encode_vision_cache, run_mine_ocr, write_info_manifest
from .trainer import InfoTrainConfig, run_infographic_training

__all__ = ["load_dev_eval_kwargs", "run_mine_ocr", "run_train_or_baseline", "write_info_manifest"]


def run_train_or_baseline(mode: str, out: Path, run_id: str, stage: str, source_sha: str) -> None:
    """Execute smoke, baseline_e0 caching, train_e1, or train_e2 infographic retrieval run."""
    import torch

    t0, device = time.perf_counter(), "cuda"
    lock_path = find_input_file("release_lock.json", "vms-g4-locked-adapters-private")
    splits_dir = find_input_file("canonical_manifest.json", "vms-info-splits-private").parent
    data = load_infographic_splits_and_roots(splits_dir, seed=DEFAULT_SEED)
    vi_root = data["vi_root"]
    elig_rels = sorted({p for r in data["eligible_full"] for p in r["image_paths"]})
    rel_to_canon, _, dup_groups = build_image_sha_canonical_map(elig_rels, vi_root)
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
    (
        anchors,
        elig_ids,
        elig_embs,
        ms_tr_ids,
        ms_tr_embs,
        ov_dev_ids,
        ov_dev_embs,
        ms_dev_ids,
        ms_dev_embs,
        v300_ids,
        v300_embs,
    ) = load_or_encode_vision_cache(mode, model, processor, data, anchors, canon_ids, device)
    dev_kw = (
        {}
        if mode == "smoke"
        else load_dev_eval_kwargs(data, ov_dev_ids, ov_dev_embs, ms_dev_ids, ms_dev_embs, v300_ids, v300_embs)
    )
    ds_hash = sha256_file(splits_dir / "eligible_full.jsonl")

    if mode == "baseline_e0":
        e0_dev = eval_all_dev(model, processor, device, **dev_kw)
        q_embs = encode_texts(model, processor, [a.question for a in anchors], device)
        sem_negs = mine_semantic_hard_negatives(q_embs, elig_embs, elig_ids, anchors)
        mine_path = out / "semantic_neg_cache.json"
        mine_sha = save_mining_cache(
            mine_path,
            kind="e0_semantic_hard_negatives",
            model_adapter_sha256=lock.retrieval.adapter.sha256,
            data_hash=ds_hash,
            semantic_neg_map=sem_negs,
            lexical_neg_map={},
            meta={"num_anchors": len(anchors), "num_canon_images": len(elig_ids)},
        )
        ov_t_root = find_input_file("test.json", "vms-openviic-test").parent
        ov_t_ids, ov_t_paths, ov_t_qids, ov_t_qtexts, ov_t_t2i, ov_t_i2t = load_openviic_split(
            ov_t_root / "test.json", ov_t_root / "images"
        )
        ov_t_img = encode_images(model, processor, ov_t_paths, device)
        ov_t_sim = compute_similarity_matrix(encode_texts(model, processor, ov_t_qtexts, device), ov_t_img)
        ov_t_t2i_m, _ = evaluate_rankings(ov_t_sim, ov_t_qids, ov_t_ids, ov_t_t2i)
        ov_t_i2t_m, _ = evaluate_rankings(ov_t_sim.T, ov_t_ids, ov_t_qids, ov_t_i2t)
        ms_t_root = find_input_file("test_rows.json", "vms-msvd-vi-test").parent
        ms_t_ids, ms_t_qids, ms_t_qtexts, ms_t_qrels = load_msvd_queries(
            json.loads((ms_t_root / "test_rows.json").read_text(encoding="utf-8")), max_captions_per_clip=5
        )
        ms_t_paths = [
            ms_t_root / cid if (ms_t_root / cid).is_file() else ms_t_root / "videos" / cid for cid in ms_t_ids
        ]
        ms_t_clip = encode_videos(model, processor, ms_t_paths, device)
        ms_t_m, _ = evaluate_rankings(
            compute_similarity_matrix(encode_texts(model, processor, ms_t_qtexts, device), ms_t_clip),
            ms_t_qids,
            ms_t_ids,
            ms_t_qrels,
        )
        cache_p = out / "e0_vision_cache.npz"
        np.savez_compressed(
            cache_p,
            elig_ids=np.array(elig_ids),
            elig_embs=elig_embs.astype(np.float16),
            ms_tr_ids=np.array(ms_tr_ids),
            ms_tr_embs=ms_tr_embs.astype(np.float16),
            ov_dev_ids=np.array(ov_dev_ids),
            ov_dev_embs=ov_dev_embs.astype(np.float16),
            ms_dev_ids=np.array(ms_dev_ids),
            ms_dev_embs=ms_dev_embs.astype(np.float16),
            v300_ids=np.array(v300_ids),
            v300_embs=v300_embs.astype(np.float16),
            ov_test_ids=np.array(ov_t_ids),
            ov_test_embs=ov_t_img.astype(np.float16),
            ms_test_ids=np.array(ms_t_ids),
            ms_test_embs=ms_t_clip.astype(np.float16),
        )
        rp = out / "baseline_e0_report.json"
        write_json(
            rp,
            {
                "schema_version": 1,
                "mode": mode,
                "run_id": run_id,
                "r2_adapter_sha256": lock.retrieval.adapter.sha256,
                "audit": audit,
                "dup_groups": dup_groups,
                "semantic_neg_cache_sha256": mine_sha,
                "dev": e0_dev,
                "test_reproduced": {
                    "openviic_test_t2i": ov_t_t2i_m,
                    "openviic_test_i2t": ov_t_i2t_m,
                    "msvd_test_t2v": ms_t_m,
                },
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
        )
        write_info_manifest(
            out, "infographic_retrieval_baseline_e0", stage, run_id, source_sha, [rp, mine_path, cache_p]
        )
        return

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
    fn_leaks = assert_zero_fn_leaks(anchors, sem_neg_map, lex_neg_map)
    cfg = InfoTrainConfig(
        mode=mode,
        lr=float(os.environ.get("VMS_INFO_LR", "2e-5")),
        epochs=int(os.environ.get("VMS_INFO_EPOCHS", "1")),
        b_info=int(os.environ.get("VMS_INFO_BATCH", "24")),
        b_msvd=int(os.environ.get("VMS_INFO_REPLAY_BATCH", "16")),
        grad_accum=int(os.environ.get("VMS_INFO_GRAD_ACCUM", "2")),
        replay_w=float(os.environ.get("VMS_INFO_REPLAY_WEIGHT", "0.5")),
        use_hard_negs=(mode in ("train_e2", "smoke")),
        balance_pn=(mode in ("train_e2", "smoke")),
        seed=DEFAULT_SEED,
    )
    ocr_bench_info: dict[str, Any] = {}
    if mode == "smoke":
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
        ocr_bench_info = {
            "images": 10,
            "max_side": 960,
            "elapsed_s": round(dt, 2),
            "avg_ms": round(dt * 100.0, 1),
            "non_empty": non_empty,
        }
        del ocr_ad

    res = run_infographic_training(
        model=model,
        processor=processor,
        cfg=cfg,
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
        on_eval=(lambda m, p: eval_all_dev(m, p, device, **dev_kw)) if mode != "smoke" else None,
    )
    rp = out / f"{mode}_report.json"
    write_json(
        rp,
        {
            "schema_version": 1,
            "mode": mode,
            "run_id": run_id,
            "base_adapter_sha256": lock.retrieval.adapter.sha256,
            "audit": audit,
            "dup_groups": dup_groups,
            "fn_leaks": fn_leaks,
            "ocr_bench": ocr_bench_info,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            **{k: v for k, v in res.items() if k not in ("best_dir", "final_ckpt_dir")},
        },
    )
    extra = (
        [rp]
        + ([res["best_dir"]] if res["best_dir"] else [])
        + ([res["final_ckpt_dir"]] if res["final_ckpt_dir"] else [])
    )
    write_info_manifest(out, f"infographic_retrieval_{mode}", stage, run_id, source_sha, extra)
