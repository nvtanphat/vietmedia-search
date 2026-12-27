"""Joint OpenViIC + MSVD-Vi SigLIP-2 Dual-LoRA evaluation and data helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from offline.evaluation import compute_similarity_matrix, evaluate_rankings
from offline.evaluation.retrieval_eval import extract_unique_captions
from src.vietmedia.retrieval import normalize_query_vi, unwrap_feature_tensor


def eval_openviic_split(
    model: Any,
    proc: Any,
    device: str,
    doc_ids: list[str],
    img_paths: list[Path],
    qids: list[str],
    qtexts: list[str],
    t2i_qrels: dict[str, set[str]],
    torch_mod: Any,
    i2t_qrels: dict[str, set[str]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Encode OpenViIC images/captions and return exact cosine T2I (and optional I2T) metrics."""
    from PIL import Image

    model.eval()
    v_chunks, t_chunks = [], []
    for i in range(0, len(img_paths), 64):
        batch = [Image.open(p).convert("RGB") for p in img_paths[i : i + 64]]
        inp = proc(images=batch, return_tensors="pt").to(device)
        with torch_mod.inference_mode(), torch_mod.amp.autocast("cuda", dtype=torch_mod.float16):
            feat = unwrap_feature_tensor(model.get_image_features(**inp)).float()
            v_chunks.append(torch_mod.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
    normed = [normalize_query_vi(t, lowercase=True) for t in qtexts]
    for i in range(0, len(normed), 128):
        inp = proc(
            text=normed[i : i + 128], padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        ).to(device)
        with torch_mod.inference_mode(), torch_mod.amp.autocast("cuda", dtype=torch_mod.float16):
            feat = unwrap_feature_tensor(model.get_text_features(**inp)).float()
            t_chunks.append(torch_mod.nn.functional.normalize(feat, p=2, dim=-1).cpu().numpy())
    sim = compute_similarity_matrix(np.concatenate(t_chunks, axis=0), np.concatenate(v_chunks, axis=0))
    t2i, _ = evaluate_rankings(sim, qids, doc_ids, t2i_qrels)
    i2t = evaluate_rankings(sim.T, doc_ids, qids, i2t_qrels)[0] if i2t_qrels is not None else None
    return t2i, i2t


def load_openviic_train_items(
    split_json: Path, image_root: Path, *, verify_readable: bool = False
) -> list[tuple[str, Path, list[str]]]:
    """Load OpenViIC train records with verified existing image paths and unique Vietnamese captions."""
    import logging

    from PIL import Image

    log = logging.getLogger(__name__)
    raw = json.loads(split_json.read_text(encoding="utf-8"))
    out: list[tuple[str, Path, list[str]]] = []
    for iid in sorted(raw.keys()):
        if not (p := image_root / iid).is_file():
            continue
        if verify_readable:
            try:
                with Image.open(p) as im:
                    im.convert("RGB").load()
            except Exception as exc:
                log.warning("skipping unreadable OpenViIC train image %s: %s", iid, exc)
                continue
        caps = extract_unique_captions(raw[iid]["captions"] if isinstance(raw[iid], dict) else raw[iid], limit=10)
        if caps:
            out.append((iid, p, caps))
    return out
