"""Final dev selection, WiSE-FT check, and frozen-test regression for infographic SigLIP-2."""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any

from offline.evaluation import (
    compute_similarity_matrix,
    evaluate_rankings,
    load_msvd_queries,
    load_openviic_split,
    normalize_qa_items,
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
from offline.training.infographic.checkpoint import load_text_lora_siglip
from offline.training.infographic.data import DEFAULT_SEED, load_infographic_splits_and_roots, load_ocr_cache_map
from offline.training.infographic.runner import write_info_manifest
from src.vietmedia.config import file_sha256
from src.vietmedia.perception import VietnameseOCRAdapter, format_ocr_context
from src.vietmedia.qa import build_ocr_bm25_index, hybrid_retrieve_rrf
from src.vietmedia.serving.runtime import AIRuntime, ServingSettings


def _load_candidate_states(r2_path: Path) -> dict[str, dict[str, Any]]:
    from safetensors.torch import load_file

    cand_states: dict[str, dict[str, Any]] = {"E0_locked": load_file(str(r2_path))}
    for key, env_k in (("E1", "VMS_E1_ADAPTER_DIR"), ("E2", "VMS_E2_ADAPTER_DIR")):
        explicit = os.environ.get(env_k, "").strip()
        if explicit and Path(explicit).is_dir():
            cand_states[key] = load_file(str(Path(explicit) / "adapter_model.safetensors"))
    if len(cand_states) == 1:
        for p in sorted(Path("/kaggle/input").rglob("best_lora_adapter/adapter_model.safetensors")):
            tag = "E2" if "e2" in str(p).lower() else ("E1" if "e1" in str(p).lower() else p.parents[2].name)
            cand_states[tag] = load_file(str(p))
    return cand_states


def _save_winner_and_cis(
    best_name: str, best_state: dict[str, Any], r2_path: Path, out: Path, dev_per_q: dict[str, Any]
) -> tuple[Path, dict[str, Any]]:
    from safetensors.torch import save_file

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
    return win_dir, paired_cis


def _build_dev_eval_kwargs(model: Any, processor: Any, device: str, data: dict[str, Any]) -> dict[str, Any]:
    vi_root, ms_root = data["vi_root"], data["ms_root"]
    ov_dev_root = find_input_file("dev.json", "vms-openviic-dev").parent
    ov_dev_ids, ov_dev_paths, ov_dev_qids, ov_dev_qtexts, ov_dev_t2i, ov_dev_i2t = load_openviic_split(
        ov_dev_root / "dev.json", ov_dev_root / "images", require_existing_images=True
    )
    ms_dev_ids, ms_dev_qids, ms_dev_qtexts, ms_dev_qrels = load_msvd_queries(data["ms_dev"], max_captions_per_clip=5)
    v300_ids = sorted({p for r in data["val_300"] for p in r["image_paths"]})
    return dict(
        ov_dev_ids=ov_dev_ids,
        ov_dev_img_embs=encode_images(model, processor, ov_dev_paths, device),
        ov_dev_qids=ov_dev_qids,
        ov_dev_qtexts=ov_dev_qtexts,
        ov_dev_t2i_q=ov_dev_t2i,
        ov_dev_i2t_q=ov_dev_i2t,
        ms_dev_ids=ms_dev_ids,
        ms_dev_clip_embs=encode_videos(model, processor, [ms_root / v for v in ms_dev_ids], device),
        ms_dev_qids=ms_dev_qids,
        ms_dev_qtexts=ms_dev_qtexts,
        ms_dev_qrels=ms_dev_qrels,
        val300_items=data["val_300"],
        val300_img_ids=v300_ids,
        val300_img_embs=encode_images(model, processor, [vi_root / r for r in v300_ids], device),
    )


def _evaluate_dev_and_pick_winner(
    model: Any,
    processor: Any,
    device: str,
    data: dict[str, Any],
    cand_states: dict[str, dict[str, Any]],
    r2_state: dict[str, Any],
    r2_path: Path,
    out: Path,
) -> tuple[str, dict[str, Any], Path, dict[str, Any], dict[str, Any], dict[str, Any]]:
    from peft import set_peft_model_state_dict

    dev_kw = _build_dev_eval_kwargs(model, processor, device, data)
    dev_results, dev_per_q = {}, {}
    for name, st in cand_states.items():
        set_peft_model_state_dict(model, st)
        dev_results[name], dev_per_q[name] = eval_all_dev(model, processor, device, return_per_query=True, **dev_kw)

    def _eval_wise(st: dict[str, Any]) -> dict[str, Any]:
        set_peft_model_state_dict(model, st)
        return eval_all_dev(model, processor, device, **dev_kw)

    best_name, best_state, wise_res = select_winner_on_dev(dev_results, cand_states, r2_state, eval_state_fn=_eval_wise)
    win_dir, paired_cis = _save_winner_and_cis(best_name, best_state, r2_path, out, dev_per_q)
    return best_name, best_state, win_dir, dev_results, wise_res, paired_cis


def _eval_viinfo_frozen50(
    model: Any, processor: Any, device: str, best_state: dict[str, Any]
) -> tuple[list[dict[str, Any]], Path, list[str], dict[str, Any], list[dict[str, Any]]]:
    from peft import set_peft_model_state_dict

    frozen_qa_p = find_input_file("frozen_qa.json", "vms-viinfographic-test")
    f_items, f_root = normalize_qa_items(json.loads(frozen_qa_p.read_text(encoding="utf-8"))), frozen_qa_p.parent
    all_f_imgs = sorted(
        p
        for p in (f_root / "images").rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    f_gal_ids = [p.relative_to(f_root).as_posix() for p in all_f_imgs]
    set_peft_model_state_dict(model, best_state)
    win_vis_m, win_vis_pq = eval_viinfo_split(
        encode_texts(model, processor, [it["question"] for it in f_items], device),
        encode_images(model, processor, all_f_imgs, device),
        f_gal_ids,
        f_items,
    )
    return f_items, f_root, f_gal_ids, win_vis_m, win_vis_pq


def _eval_frozen_retrieval_suite(
    model: Any, processor: Any, device: str, r2_state: dict[str, Any], best_name: str, best_state: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]], Path, list[str], dict[str, Any], list[dict[str, Any]]]:
    from peft import set_peft_model_state_dict

    ov_t_root = find_input_file("test.json", "vms-openviic-test").parent
    ov_t_ids, ov_t_paths, ov_t_qids, ov_t_qtexts, ov_t_t2i, ov_t_i2t = load_openviic_split(
        ov_t_root / "test.json", ov_t_root / "images"
    )
    ov_t_img = encode_images(model, processor, ov_t_paths, device)
    ms_t_root = find_input_file("test_rows.json", "vms-msvd-vi-test").parent
    ms_t_ids, ms_t_qids, ms_t_qtexts, ms_t_qrels = load_msvd_queries(
        json.loads((ms_t_root / "test_rows.json").read_text(encoding="utf-8")), max_captions_per_clip=5
    )
    ms_t_paths = [ms_t_root / cid if (ms_t_root / cid).is_file() else ms_t_root / "videos" / cid for cid in ms_t_ids]
    ms_t_clip = encode_videos(model, processor, ms_t_paths, device)
    test_res: dict[str, Any] = {}
    for label, st in (("E0_locked", r2_state), (best_name, best_state)):
        if label not in test_res:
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
    f_items, f_root, f_gal_ids, win_vis_m, win_vis_pq = _eval_viinfo_frozen50(model, processor, device, best_state)
    return test_res, f_items, f_root, f_gal_ids, win_vis_m, win_vis_pq


def _ensure_frozen_ocr_cache(f_root: Path, f_gal_ids: list[str], torch_mod: Any) -> dict[str, str]:
    ocr_cache = load_ocr_cache_map()
    missing = [gid for gid in f_gal_ids if gid not in ocr_cache]
    if not missing:
        return ocr_cache
    oad = VietnameseOCRAdapter(lang="vi", backend="easyocr", max_side=1280)
    oad.load()
    for gid in missing:
        ocr_cache[gid] = format_ocr_context(
            oad.extract_text(f_root / gid), source_image_id=None, min_confidence=0.25, max_chars=2400
        )
    del oad
    gc.collect()
    torch_mod.cuda.empty_cache()
    return ocr_cache


def _run_frozen_rag_benchmark(
    lock_path: Path, f_items: list[dict[str, Any]], f_root: Path, f_gal_ids: list[str], win_vis_pq: list[dict[str, Any]]
) -> dict[str, Any]:
    import torch

    ocr_cache = _ensure_frozen_ocr_cache(f_root, f_gal_ids, torch)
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
    return rag_cmp


def run_eval_final(out: Path, run_id: str, stage: str, source_sha: str) -> None:
    """Compare E0/E1/E2 on dev, run frozen-test regression, and benchmark top-3 RAG strategies."""
    import torch

    t0, device = time.perf_counter(), "cuda"
    lock_path = find_input_file("release_lock.json", "vms-g4-locked-adapters-private")
    splits_dir = find_input_file("canonical_manifest.json", "vms-info-splits-private").parent
    data = load_infographic_splits_and_roots(splits_dir, seed=DEFAULT_SEED)
    model, processor, _lock, r2_path = load_text_lora_siglip(lock_path, device=device, precision="float16")
    cand_states = _load_candidate_states(r2_path)
    best_name, best_state, win_dir, dev_results, wise_res, paired_cis = _evaluate_dev_and_pick_winner(
        model, processor, device, data, cand_states, cand_states["E0_locked"], r2_path, out
    )
    test_res, f_items, f_root, f_gal_ids, win_vis_m, win_vis_pq = _eval_frozen_retrieval_suite(
        model, processor, device, cand_states["E0_locked"], best_name, best_state
    )
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    rag_cmp = _run_frozen_rag_benchmark(lock_path, f_items, f_root, f_gal_ids, win_vis_pq)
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
    write_info_manifest(out, "infographic_retrieval_eval_final", stage, run_id, source_sha, [rp, win_dir])
