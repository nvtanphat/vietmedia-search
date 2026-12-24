"""Dev evaluation helpers for MSVD-Vi SigLIP-2 LoRA training."""

from __future__ import annotations

from typing import Any

import numpy as np

from offline.evaluation import compute_similarity_matrix, evaluate_rankings
from src.vietmedia.retrieval import aggregate_frame_embeddings, normalize_query_vi, unwrap_feature_tensor


def _encode_dev_texts(model: Any, processor: Any, device: str, dev_texts: list[str], torch_mod: Any) -> np.ndarray:
    normed = [normalize_query_vi(t, lowercase=True) for t in dev_texts]
    t_chunks = []
    for i in range(0, len(normed), 64):
        inp = processor(
            text=normed[i : i + 64], padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        ).to(device)
        with torch_mod.inference_mode():
            feat = unwrap_feature_tensor(model.get_text_features(**inp)).float()
            t_chunks.append(torch_mod.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
    return np.concatenate(t_chunks, axis=0)


def _encode_dev_frames(
    model: Any, processor: Any, device: str, dev_frames: list[Any], n_clips: int, attn_pool: Any | None, torch_mod: Any
) -> np.ndarray:
    v_chunks = []
    for i in range(0, len(dev_frames), 32):
        inp = processor(images=dev_frames[i : i + 32], return_tensors="pt").to(device)
        with torch_mod.inference_mode():
            feat = unwrap_feature_tensor(model.get_image_features(**inp)).float()
            v_chunks.append(torch_mod.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
    frame_emb = np.concatenate(v_chunks, axis=0).reshape(n_clips, 4, -1)
    if attn_pool is not None:
        with torch_mod.inference_mode():
            return attn_pool(torch_mod.from_numpy(frame_emb).to(device)).float().cpu().numpy()
    return np.stack([aggregate_frame_embeddings(frame_emb[i], method="mean") for i in range(n_clips)])


def eval_msvd(
    model: Any,
    processor: Any,
    device: str,
    dev_ids: list[str],
    dev_qids: list[str],
    dev_texts: list[str],
    dev_qrels: dict[str, set[str]],
    dev_frames: list[Any],
    attn_pool: Any | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate current SigLIP-2 model (+ optional attention pool) on MSVD-Vi dev split."""
    import torch

    model.eval()
    if attn_pool is not None:
        attn_pool.eval()
    txt_emb = _encode_dev_texts(model, processor, device, dev_texts, torch)
    clip_emb = _encode_dev_frames(model, processor, device, dev_frames, len(dev_ids), attn_pool, torch)
    sim = compute_similarity_matrix(txt_emb, clip_emb)
    metrics, _ = evaluate_rankings(sim, dev_qids, dev_ids, dev_qrels)
    return metrics, sim
