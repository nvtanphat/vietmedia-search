"""Shared evaluation utilities for infographic retrieval fine-tuning and dev-only winner selection."""

from __future__ import annotations

import concurrent.futures
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation import (
    compute_similarity_matrix,
    evaluate_rankings,
    score_qa_prediction,
    summarize_qa_predictions,
)
from offline.training.infographic.checkpoint import interpolate_lora_state_dict
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.qa import wrap_direct_answer_as_grounded_response
from src.vietmedia.retrieval import (
    aggregate_frame_embeddings,
    normalize_query_vi,
    sample_uniform_frames,
    unwrap_feature_tensor,
    validate_and_normalize_embeddings,
)


def encode_texts(model: Any, processor: Any, texts: list[str], device: str, batch_size: int = 128) -> np.ndarray:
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
        with (
            torch.inference_mode(),
            torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")),
        ):
            feat = unwrap_feature_tensor(model.get_text_features(**inp)).float()
        chunks.append(torch.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
    return validate_and_normalize_embeddings(np.concatenate(chunks, axis=0), expected_dim=1152)


def encode_images(model: Any, processor: Any, paths: list[Path], device: str, batch_size: int = 64) -> np.ndarray:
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
            imgs = list(ex.map(_open_rgb, paths[i : i + batch_size]))
            inp = processor(images=imgs, return_tensors="pt").to(device)
            with (
                torch.inference_mode(),
                torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")),
            ):
                feat = unwrap_feature_tensor(model.get_image_features(**inp)).float()
            chunks.append(torch.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
            if (i + batch_size) % 512 == 0 or (i + batch_size) >= len(paths):
                print(f"[encode_img] {min(i + batch_size, len(paths))}/{len(paths)}", flush=True)
    return validate_and_normalize_embeddings(np.concatenate(chunks, axis=0), expected_dim=1152)


def encode_videos(
    model: Any, processor: Any, paths: list[Path], device: str, num_frames: int = 4, batch_size: int = 64
) -> np.ndarray:
    import torch

    if not paths:
        return np.zeros((0, 1152), dtype=np.float32)
    model.eval()
    flat_frames = [im for p in paths for im in sample_uniform_frames(p, num_frames=num_frames)]
    chunks: list[np.ndarray] = []
    for i in range(0, len(flat_frames), batch_size):
        inp = processor(images=flat_frames[i : i + batch_size], return_tensors="pt").to(device)
        with (
            torch.inference_mode(),
            torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")),
        ):
            feat = unwrap_feature_tensor(model.get_image_features(**inp)).float()
        chunks.append(torch.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
    frame_embs = np.concatenate(chunks, axis=0).reshape(len(paths), num_frames, -1)
    clip_embs = np.stack([aggregate_frame_embeddings(frame_embs[i], method="mean") for i in range(len(paths))])
    return validate_and_normalize_embeddings(clip_embs, expected_dim=1152)


def eval_viinfo_split(
    txt_embs: np.ndarray,
    img_embs: np.ndarray,
    img_ids: list[str],
    items: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute Recall@1/5/10, AllRequiredRecall@5, Precision@3, MRR, nDCG@10 on ViInfographicVQA."""
    sim = compute_similarity_matrix(txt_embs, img_embs)
    qids = [str(it["question_id"]) for it in items]
    qrels = {str(it["question_id"]): set(it["image_paths"]) for it in items}
    metrics, per_q = evaluate_rankings(sim, qids, img_ids, qrels, ks=(1, 5, 10))
    all_req_5 = 0
    prec_3 = 0.0
    for it, row in zip(items, per_q):
        gt = set(it["image_paths"])
        if gt.issubset(set(row["top_k_docs"][:5])):
            all_req_5 += 1
        prec_3 += sum(1 for d in row["top_k_docs"][:3] if d in gt) / 3.0
    n = max(len(items), 1)
    return (
        {
            "Recall@1": metrics["Recall@1"],
            "Recall@5": metrics["Recall@5"],
            "Recall@10": metrics["Recall@10"],
            "AllRequiredRecall@5": round(all_req_5 / n, 6),
            "Precision@3": round(prec_3 / n, 6),
            "MRR": metrics["MRR"],
            "nDCG@10": metrics["nDCG@10"],
            "num_queries": len(items),
            "num_docs": len(img_ids),
        },
        per_q,
    )


def eval_all_dev(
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
    return_per_query: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Fast validation across all 3 datasets reusing frozen cached vision embeddings."""
    ov_t = encode_texts(model, processor, ov_dev_qtexts, device)
    ov_sim = compute_similarity_matrix(ov_t, ov_dev_img_embs)
    ov_t2i, ov_t2i_q = evaluate_rankings(ov_sim, ov_dev_qids, ov_dev_ids, ov_dev_t2i_q)
    ov_i2t, ov_i2t_q = evaluate_rankings(ov_sim.T, ov_dev_ids, ov_dev_qids, ov_dev_i2t_q)

    ms_t = encode_texts(model, processor, ms_dev_qtexts, device)
    ms_m, ms_q = evaluate_rankings(
        compute_similarity_matrix(ms_t, ms_dev_clip_embs), ms_dev_qids, ms_dev_ids, ms_dev_qrels
    )

    v_t = encode_texts(model, processor, [it["question"] for it in val300_items], device)
    v_m, v_q = eval_viinfo_split(v_t, val300_img_embs, val300_img_ids, val300_items)

    metrics = {"openviic_dev_t2i": ov_t2i, "openviic_dev_i2t": ov_i2t, "msvd_dev_t2v": ms_m, "viinfo_val300": v_m}
    if return_per_query:
        return metrics, {"ov_t2i": ov_t2i_q, "ov_i2t": ov_i2t_q, "ms_t2v": ms_q, "vi_val300": v_q}
    return metrics


def _old_tasks_ok(cand: dict[str, Any], e0: dict[str, Any], tol: float) -> bool:
    return all(
        cand[k]["Recall@1"] >= e0[k]["Recall@1"] - tol for k in ("openviic_dev_t2i", "openviic_dev_i2t", "msvd_dev_t2v")
    )


def _try_wise_interpolation(
    name: str,
    st: dict[str, Any],
    base_state: dict[str, Any],
    e0: dict[str, Any],
    dev_results: dict[str, dict[str, Any]],
    wise_results: dict[str, Any],
    wise_alphas: tuple[float, ...],
    tol: float,
    eval_state_fn: Any,
    best: tuple[str, dict[str, Any], float],
) -> tuple[str, dict[str, Any], float]:
    best_name, best_state, best_r5 = best
    for alpha in wise_alphas:
        merged = interpolate_lora_state_dict(base_state, st, alpha)
        w_key = f"{name}_wise_a{alpha}"
        wr = eval_state_fn(merged)
        wise_results[w_key] = wr
        dev_results[w_key] = wr
        if _old_tasks_ok(wr, e0, tol) and wr["viinfo_val300"]["Recall@5"] > best_r5:
            best_name, best_state, best_r5 = w_key, merged, float(wr["viinfo_val300"]["Recall@5"])
    return best_name, best_state, best_r5


def select_winner_on_dev(
    dev_results: dict[str, dict[str, Any]],
    candidate_states: dict[str, dict[str, Any]],
    base_state: dict[str, Any],
    *,
    non_regression_tol: float = 0.002,
    wise_alphas: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8),
    eval_state_fn: Any = None,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Select candidate STRICTLY on dev metrics with non-regression checks on OpenViIC/MSVD-Vi."""
    e0 = dev_results["E0_locked"]
    best = ("E0_locked", base_state, float(e0["viinfo_val300"]["Recall@5"]))
    wise_results: dict[str, Any] = {}
    for name, st in candidate_states.items():
        if name == "E0_locked":
            continue
        if _old_tasks_ok(dev_results[name], e0, non_regression_tol):
            if dev_results[name]["viinfo_val300"]["Recall@5"] > best[2]:
                best = (name, st, float(dev_results[name]["viinfo_val300"]["Recall@5"]))
        elif eval_state_fn is not None:
            best = _try_wise_interpolation(
                name,
                st,
                base_state,
                e0,
                dev_results,
                wise_results,
                wise_alphas,
                non_regression_tol,
                eval_state_fn,
                best,
            )
    return best[0], best[1], wise_results


def eval_rag_top3_strategies(
    rt: Any,
    items: list[dict[str, Any]],
    root: Path,
    ocr_cache: dict[str, str],
    strategy_top3: dict[str, list[list[str]]],
) -> dict[str, Any]:
    """Evaluate retrieval top-3 strategies through the exact same AIRuntime Qwen3-VL pipeline."""
    from PIL import Image

    out: dict[str, Any] = {}
    for rtag, top3_lists in strategy_top3.items():
        preds = []
        for it, chosen in zip(items, top3_lists):
            imgs = [Image.open(root / rel).convert("RGB") for rel in chosen]
            ev = [
                EvidenceItem(f"ev_{k}", rel, "image", ocr_text=ocr_cache.get(rel) or None)
                for k, rel in enumerate(chosen)
            ]
            prompt = f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {it['question']}"
            raw_ans, lt, _ = rt.generate_auxiliary_text(
                prompt=prompt, images=imgs, max_new_tokens=rt.effective_qa_config.max_new_tokens, use_adapter=True
            )
            resp = wrap_direct_answer_as_grounded_response(raw_ans, ev, qa_mode="QA-C0", latency_ms=lt)
            audit_r = resp.grounding_audit
            preds.append(
                score_qa_prediction(
                    it,
                    pred_answer=resp.answer_vi,
                    status=resp.status,
                    latency_ms=lt,
                    citation_reference_valid=bool(audit_r.citation_reference_valid) if audit_r else False,
                    citation_complete=bool(audit_r.citation_complete) if audit_r else False,
                    semantic_claim_support_status="unannotated_not_evaluated",
                )
            )
        out[rtag] = summarize_qa_predictions(preds)["overall"]
        print(f"[eval_final] RAG[{rtag}]={out[rtag]}", flush=True)
    return out
