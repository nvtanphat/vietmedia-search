"""Thin Kaggle T4 entrypoint for SigLIP-2 infographic retrieval fine-tuning & evaluation.

Delegates all dataset loading, anchor grouping, hard-negative mining, training/resume, and
evaluation logic to cohesive modules under `offline/training/` and `offline/evaluation/`.
Modes via env `VMS_INFO_MODE`: smoke | baseline_e0 | mine_ocr | train_e1 | train_e2 | eval_final.
"""

from __future__ import annotations

import gc
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation import (
    compute_similarity_matrix,
    evaluate_rankings,
    load_msvd_queries,
    load_openviic_split,
    normalize_qa_items,
    sha256_file,
    write_json,
)
from offline.evaluation.infographic_eval import (
    encode_images,
    encode_texts,
    encode_videos,
    eval_all_dev,
    eval_rag_top3_strategies,
    eval_viinfo_split,
    select_winner_on_dev,
)
from offline.evaluation.validation.common import compute_paired_bootstrap_ci, find_input_file
from offline.training.infographic_checkpoint import load_text_lora_siglip
from offline.training.infographic_data import (
    DEFAULT_SEED,
    build_image_sha_canonical_map,
    build_infographic_anchors,
    build_msvd_replay_pairs,
    load_infographic_splits_and_roots,
    load_ocr_cache_map,
)
from offline.training.infographic_mining import (
    assert_zero_fn_leaks,
    mine_lexical_hard_negatives,
    mine_semantic_hard_negatives,
    save_mining_cache,
)
from offline.training.infographic_trainer import InfoTrainConfig, run_infographic_training
from src.vietmedia.config import file_sha256
from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context
from src.vietmedia.qa import build_ocr_bm25_index, hybrid_retrieve_rrf
from src.vietmedia.serving.runtime import AIRuntime, ServingSettings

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


def _write_manifest(out: Path, kind: str, stage: str, run_id: str, source_sha: str, paths: list[Path]) -> None:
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


def _load_dev_eval_kwargs(
    data: dict[str, Any],
    ov_dev_ids: list[str],
    ov_dev_embs: np.ndarray,
    ms_dev_ids: list[str],
    ms_dev_embs: np.ndarray,
    v300_ids: list[str],
    v300_embs: np.ndarray,
) -> dict[str, Any]:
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


def _run_mine_ocr(out: Path, run_id: str, stage: str, source_sha: str) -> None:
    t0 = time.perf_counter()
    splits_dir = find_input_file("canonical_manifest.json", "vms-info-splits-private").parent
    data = load_infographic_splits_and_roots(splits_dir, seed=DEFAULT_SEED)
    vi_root = data["vi_root"]
    elig_rels = sorted({p for r in data["eligible_full"] for p in r["image_paths"]})
    rel_to_canon, _, _ = build_image_sha_canonical_map(elig_rels, vi_root)
    canon_ids = sorted(set(rel_to_canon.values()))
    shard_idx = int(os.environ.get("VMS_OCR_SHARD_IDX", "0"))
    num_shards = int(os.environ.get("VMS_OCR_NUM_SHARDS", "1"))
    max_side = int(os.environ.get("VMS_OCR_MAX_SIDE", "960"))
    todo = [gid for i, gid in enumerate(canon_ids) if i % num_shards == shard_idx]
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
            print(
                f"[mine_ocr] {idx}/{len(todo)} avg_ms={sum(lats_ms) / len(lats_ms):.1f} elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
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
            "non_empty": sum(1 for v in texts.values() if v.strip()),
            "texts": texts,
            "avg_ms": round(sum(lats_ms) / max(len(lats_ms), 1), 1),
        },
    )
    _write_manifest(out, "infographic_ocr_cache", stage, run_id, source_sha, [cp])


def _run_train_or_baseline(mode: str, out: Path, run_id: str, stage: str, source_sha: str) -> None:
    import torch

    t0 = time.perf_counter()
    device = "cuda"
    lock_path = find_input_file("release_lock.json", "vms-g4-locked-adapters-private")
    splits_dir = find_input_file("canonical_manifest.json", "vms-info-splits-private").parent
    data = load_infographic_splits_and_roots(splits_dir, seed=DEFAULT_SEED)
    vi_root, ms_root = data["vi_root"], data["ms_root"]

    elig_rels = sorted({p for r in data["eligible_full"] for p in r["image_paths"]})
    rel_to_canon, _, dup_groups = build_image_sha_canonical_map(elig_rels, vi_root)
    canon_ids = sorted(set(rel_to_canon.values()))
    anchors, audit = build_infographic_anchors(
        data["eligible_full"],
        rel_to_canonical=rel_to_canon,
        max_positives_per_anchor=4,
        excluded_image_ids=data["excluded_imgs"],
    )

    model, processor, lock, _r2_path = load_text_lora_siglip(
        lock_path, device=device, precision="float16" if mode == "baseline_e0" else "float32"
    )
    emb_cache = _try_load_cached_npz("e0_vision_cache.npz")
    if emb_cache is not None and "elig_ids" in emb_cache:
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
    elif mode == "smoke":
        anchors = anchors[:64]
        elig_ids = sorted({pid for a in anchors for pid in a.positive_image_ids} | set(canon_ids[:64]))
        elig_embs = encode_images(model, processor, [vi_root / r for r in elig_ids], device)
        ms_tr_ids = [r["video"] for r in data["ms_train"][:32]]
        ms_tr_embs = encode_videos(model, processor, [ms_root / v for v in ms_tr_ids], device)
        ov_dev_ids, ov_dev_embs = [], np.zeros((0, 1152), dtype=np.float32)
        ms_dev_ids, ms_dev_embs = [], np.zeros((0, 1152), dtype=np.float32)
        v300_ids, v300_embs = [], np.zeros((0, 1152), dtype=np.float32)
    else:
        elig_ids = canon_ids
        elig_embs = encode_images(model, processor, [vi_root / r for r in elig_ids], device)
        ms_tr_ids = [r["video"] for r in data["ms_train"]]
        ms_tr_embs = encode_videos(model, processor, [ms_root / v for v in ms_tr_ids], device)
        ov_dev_root = find_input_file("dev.json", "vms-openviic-dev").parent
        ov_dev_ids, ov_dev_paths, _, _, _, _ = load_openviic_split(
            ov_dev_root / "dev.json", ov_dev_root / "images", require_existing_images=True
        )
        ov_dev_embs = encode_images(model, processor, ov_dev_paths, device)
        ms_dev_ids = [r["video"] for r in data["ms_dev"]]
        ms_dev_embs = encode_videos(model, processor, [ms_root / v for v in ms_dev_ids], device)
        v300_ids = sorted({p for r in data["val_300"] for p in r["image_paths"]})
        v300_embs = encode_images(model, processor, [vi_root / r for r in v300_ids], device)

    dev_kw = (
        {}
        if mode == "smoke"
        else _load_dev_eval_kwargs(data, ov_dev_ids, ov_dev_embs, ms_dev_ids, ms_dev_embs, v300_ids, v300_embs)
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
        ms_t_rows = json.loads((ms_t_root / "test_rows.json").read_text(encoding="utf-8"))
        ms_t_ids, ms_t_qids, ms_t_qtexts, ms_t_qrels = load_msvd_queries(ms_t_rows, max_captions_per_clip=5)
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
        _write_manifest(out, "infographic_retrieval_baseline_e0", stage, run_id, source_sha, [rp, mine_path, cache_p])
        return

    sem_neg_map: dict[str, list[str]] = {}
    lex_neg_map: dict[str, list[str]] = {}
    if mode in ("train_e2", "smoke"):
        sem_cands = sorted(Path("/kaggle/input").rglob("semantic_neg_cache.json"))
        if sem_cands:
            sem_neg_map = dict(json.loads(sem_cands[0].read_text(encoding="utf-8")).get("semantic_neg_map") or {})
        else:
            q_embs = encode_texts(model, processor, [a.question for a in anchors], device)
            sem_neg_map = mine_semantic_hard_negatives(q_embs, elig_embs, elig_ids, anchors)
        ocr_texts = load_ocr_cache_map()
        if ocr_texts:
            bm25 = build_ocr_bm25_index({gid: ocr_texts.get(gid, "") for gid in elig_ids})
            lex_neg_map = mine_lexical_hard_negatives(bm25, anchors)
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
    _write_manifest(out, f"infographic_retrieval_{mode}", stage, run_id, source_sha, extra)


def _run_eval_final(out: Path, run_id: str, stage: str, source_sha: str) -> None:
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file, save_file

    t0 = time.perf_counter()
    device = "cuda"
    lock_path = find_input_file("release_lock.json", "vms-g4-locked-adapters-private")
    splits_dir = find_input_file("canonical_manifest.json", "vms-info-splits-private").parent
    data = load_infographic_splits_and_roots(splits_dir, seed=DEFAULT_SEED)
    vi_root, ms_root = data["vi_root"], data["ms_root"]

    model, processor, _lock, r2_path = load_text_lora_siglip(lock_path, device=device, precision="float16")
    r2_state = load_file(str(r2_path))
    cand_states: dict[str, dict[str, Any]] = {"E0_locked": r2_state}
    for key, env_k in (("E1", "VMS_E1_ADAPTER_DIR"), ("E2", "VMS_E2_ADAPTER_DIR")):
        explicit = os.environ.get(env_k, "").strip()
        if explicit and Path(explicit).is_dir():
            cand_states[key] = load_file(str(Path(explicit) / "adapter_model.safetensors"))
    if len(cand_states) == 1:
        for p in sorted(Path("/kaggle/input").rglob("best_lora_adapter/adapter_model.safetensors")):
            tag = "E2" if "e2" in str(p).lower() else ("E1" if "e1" in str(p).lower() else p.parents[2].name)
            cand_states[tag] = load_file(str(p))

    ov_dev_root = find_input_file("dev.json", "vms-openviic-dev").parent
    ov_dev_ids, ov_dev_paths, ov_dev_qids, ov_dev_qtexts, ov_dev_t2i, ov_dev_i2t = load_openviic_split(
        ov_dev_root / "dev.json", ov_dev_root / "images", require_existing_images=True
    )
    ov_dev_embs = encode_images(model, processor, ov_dev_paths, device)
    ms_dev_ids, ms_dev_qids, ms_dev_qtexts, ms_dev_qrels = load_msvd_queries(data["ms_dev"], max_captions_per_clip=5)
    ms_dev_embs = encode_videos(model, processor, [ms_root / v for v in ms_dev_ids], device)
    v300_ids = sorted({p for r in data["val_300"] for p in r["image_paths"]})
    v300_embs = encode_images(model, processor, [vi_root / r for r in v300_ids], device)
    dev_kw = dict(
        ov_dev_ids=ov_dev_ids,
        ov_dev_img_embs=ov_dev_embs,
        ov_dev_qids=ov_dev_qids,
        ov_dev_qtexts=ov_dev_qtexts,
        ov_dev_t2i_q=ov_dev_t2i,
        ov_dev_i2t_q=ov_dev_i2t,
        ms_dev_ids=ms_dev_ids,
        ms_dev_clip_embs=ms_dev_embs,
        ms_dev_qids=ms_dev_qids,
        ms_dev_qtexts=ms_dev_qtexts,
        ms_dev_qrels=ms_dev_qrels,
        val300_items=data["val_300"],
        val300_img_ids=v300_ids,
        val300_img_embs=v300_embs,
    )

    dev_results: dict[str, Any] = {}
    dev_per_q: dict[str, Any] = {}
    for name, st in cand_states.items():
        set_peft_model_state_dict(model, st)
        dev_results[name], dev_per_q[name] = eval_all_dev(model, processor, device, return_per_query=True, **dev_kw)

    def _eval_wise_state(st: dict[str, Any], _m: Any = model, _p: Any = processor) -> dict[str, Any]:
        set_peft_model_state_dict(_m, st)
        return eval_all_dev(_m, _p, device, **dev_kw)

    best_name, best_state, wise_res = select_winner_on_dev(
        dev_results, cand_states, r2_state, eval_state_fn=_eval_wise_state
    )
    win_dir = out / "winner_lora_adapter"
    win_dir.mkdir(parents=True, exist_ok=True)
    save_file(best_state, str(win_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    (win_dir / "adapter_config.json").write_text(
        (r2_path.parent / "adapter_config.json").read_text(encoding="utf-8"), encoding="utf-8"
    )

    paired_cis: dict[str, Any] = {}
    if best_name != "E0_locked" and best_name in dev_per_q:
        for k, metric in (
            ("ov_t2i", "recall_1"),
            ("ov_i2t", "recall_1"),
            ("ms_t2v", "recall_1"),
            ("vi_val300", "recall_5"),
        ):
            paired_cis[f"{best_name}_vs_E0_{k}_{metric}"] = compute_paired_bootstrap_ci(
                [r[metric] for r in dev_per_q[best_name][k]],
                [r[metric] for r in dev_per_q["E0_locked"][k]],
                seed=DEFAULT_SEED,
            )

    # Regression-only frozen test evaluation (zero selection on test).
    ov_t_root = find_input_file("test.json", "vms-openviic-test").parent
    ov_t_ids, ov_t_paths, ov_t_qids, ov_t_qtexts, ov_t_t2i, ov_t_i2t = load_openviic_split(
        ov_t_root / "test.json", ov_t_root / "images"
    )
    ov_t_img = encode_images(model, processor, ov_t_paths, device)
    ms_t_root = find_input_file("test_rows.json", "vms-msvd-vi-test").parent
    ms_t_rows = json.loads((ms_t_root / "test_rows.json").read_text(encoding="utf-8"))
    ms_t_ids, ms_t_qids, ms_t_qtexts, ms_t_qrels = load_msvd_queries(ms_t_rows, max_captions_per_clip=5)
    ms_t_paths = [ms_t_root / cid if (ms_t_root / cid).is_file() else ms_t_root / "videos" / cid for cid in ms_t_ids]
    ms_t_clip = encode_videos(model, processor, ms_t_paths, device)

    test_res: dict[str, Any] = {}
    for label, st in (("E0_locked", r2_state), (best_name, best_state)):
        if label in test_res:
            continue
        set_peft_model_state_dict(model, st)
        osim = compute_similarity_matrix(encode_texts(model, processor, ov_t_qtexts, device), ov_t_img)
        o_t2i, _ = evaluate_rankings(osim, ov_t_qids, ov_t_ids, ov_t_t2i)
        o_i2t, _ = evaluate_rankings(osim.T, ov_t_ids, ov_t_qids, ov_t_i2t)
        m_m, _ = evaluate_rankings(
            compute_similarity_matrix(encode_texts(model, processor, ms_t_qtexts, device), ms_t_clip),
            ms_t_qids,
            ms_t_ids,
            ms_t_qrels,
        )
        test_res[label] = {"openviic_test_t2i": o_t2i, "openviic_test_i2t": o_i2t, "msvd_test_t2v": m_m}

    frozen_qa_p = find_input_file("frozen_qa.json", "vms-viinfographic-test")
    f_items = normalize_qa_items(json.loads(frozen_qa_p.read_text(encoding="utf-8")))
    f_root = frozen_qa_p.parent
    all_f_imgs = sorted(
        p
        for p in (f_root / "images").rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    f_gal_ids = [p.relative_to(f_root).as_posix() for p in all_f_imgs]
    f_gal_embs = encode_images(model, processor, all_f_imgs, device)
    set_peft_model_state_dict(model, best_state)
    win_vis_m, win_vis_pq = eval_viinfo_split(
        encode_texts(model, processor, [it["question"] for it in f_items], device), f_gal_embs, f_gal_ids, f_items
    )
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()

    ocr_cache = load_ocr_cache_map()
    if not all(gid in ocr_cache for gid in f_gal_ids):
        oad = VietnameseOCRAdapter(lang="vi", backend="easyocr", max_side=1280)
        oad.load()
        for gid in f_gal_ids:
            if gid not in ocr_cache:
                ocr_cache[gid] = format_ocr_context(
                    oad.extract_text(f_root / gid), source_image_id=None, min_confidence=0.25, max_chars=2400
                )
        del oad
        gc.collect()
        torch.cuda.empty_cache()
    bm25_f = build_ocr_bm25_index({gid: ocr_cache.get(gid, "") for gid in f_gal_ids})
    strat_top3 = {
        "R1_ocr_bm25_k3": [[d for d, _ in bm25_f.search(it["question"], top_k=10)][:3] for it in f_items],
        "R_visual_winner_k3": [r["top_k_docs"][:3] for r in win_vis_pq],
        "R2_rrf_winner_k3": [
            [d for d, _ in hybrid_retrieve_rrf(it["question"], r["top_k_docs"][:20], bm25_f, rrf_k=60, top_n=10)][:3]
            for it, r in zip(f_items, win_vis_pq)
        ],
    }

    core_dir_env = os.environ.get("VMS_CORE_DIR", "").strip()
    rp_cand = (
        (Path(core_dir_env) / "configs" / "releases" / "runtime_policy.json")
        if core_dir_env
        else Path("configs/releases/runtime_policy.json")
    )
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
    rag_cmp = eval_rag_top3_strategies(rt, f_items, f_root, ocr_cache, strat_top3)
    rt.shutdown()

    rp = out / "eval_final_report.json"
    write_json(
        rp,
        {
            "schema_version": 1,
            "mode": "eval_final",
            "run_id": run_id,
            "selected_winner": best_name,
            "winner_adapter_sha256": file_sha256(win_dir / "adapter_model.safetensors"),
            "dev_results": dev_results,
            "wise_ft_results": wise_res,
            "paired_bootstrap_dev_vs_e0": paired_cis,
            "frozen_test_results": test_res,
            "viinfo_frozen50_visual_retrieval": win_vis_m,
            "viinfo_frozen50_rag_comparison": rag_cmp,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
    )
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
        _run_train_or_baseline(mode, out, run_id, stage, source_sha)


if __name__ == "__main__":
    main()
