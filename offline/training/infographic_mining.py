"""Semi-hard semantic/lexical negative mining, zero-leak checks, and batch candidate assembly."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from src.vietmedia.retrieval.engine import l2_normalize

from .infographic_data import InfographicAnchor


def mine_semantic_hard_negatives(
    query_embs: np.ndarray,
    gallery_embs: np.ndarray,
    gallery_ids: list[str],
    anchors: list[InfographicAnchor],
    *,
    band_start: int = 5,
    band_end: int = 35,
    max_per_anchor: int = 16,
) -> dict[str, list[str]]:
    """Mine semi-hard visual negatives strictly excluding ALL union positives."""
    if len(anchors) != query_embs.shape[0]:
        raise ValueError("anchors length must match query_embs rows")
    if len(gallery_ids) != gallery_embs.shape[0]:
        raise ValueError("gallery_ids length must match gallery_embs rows")

    q = l2_normalize(query_embs.astype(np.float32))
    g = l2_normalize(gallery_embs.astype(np.float32))
    sim = q @ g.T
    mined: dict[str, list[str]] = {}
    for i, anc in enumerate(anchors):
        pos_set = set(anc.positive_image_ids)
        order = np.argsort(-sim[i], kind="mergesort")
        neg_rank = 0
        chosen: list[str] = []
        for gi in order:
            gid = gallery_ids[int(gi)]
            if gid in pos_set:
                continue
            neg_rank += 1
            if neg_rank < band_start:
                continue
            chosen.append(gid)
            if neg_rank >= band_end or len(chosen) >= max_per_anchor:
                break
        mined[anc.anchor_id] = chosen
    return mined


def mine_lexical_hard_negatives(
    bm25_index: Any,
    anchors: list[InfographicAnchor],
    *,
    band_start: int = 2,
    band_end: int = 25,
    max_per_anchor: int = 12,
    search_top_k: int = 60,
) -> dict[str, list[str]]:
    """Mine semi-hard OCR-BM25 lexical negatives strictly excluding ALL union positives."""
    mined: dict[str, list[str]] = {}
    for anc in anchors:
        pos_set = set(anc.positive_image_ids)
        hits = bm25_index.search(anc.question, top_k=search_top_k)
        neg_rank = 0
        chosen: list[str] = []
        for doc_id, _score in hits:
            if doc_id in pos_set:
                continue
            neg_rank += 1
            if neg_rank < band_start:
                continue
            chosen.append(doc_id)
            if neg_rank >= band_end or len(chosen) >= max_per_anchor:
                break
        mined[anc.anchor_id] = chosen
    return mined


def assert_zero_fn_leaks(
    anchors: list[InfographicAnchor],
    semantic_neg_map: dict[str, list[str]],
    lexical_neg_map: dict[str, list[str]],
) -> int:
    """Fail closed if any mined negative overlaps an anchor's union positives."""
    fn_leaks = 0
    for anc in anchors:
        ps = set(anc.positive_image_ids)
        for nid in semantic_neg_map.get(anc.anchor_id) or ():
            if nid in ps:
                fn_leaks += 1
        for nid in lexical_neg_map.get(anc.anchor_id) or ():
            if nid in ps:
                fn_leaks += 1
    if fn_leaks > 0:
        raise ValueError(f"Hard negative mining leaked {fn_leaks} positives!")
    return fn_leaks


def assemble_batch_candidates(
    batch_anchors: list[InfographicAnchor],
    all_gallery_ids: list[str],
    rng: random.Random,
    *,
    semantic_neg_map: dict[str, list[str]] | None = None,
    lexical_neg_map: dict[str, list[str]] | None = None,
    num_sem_per_anchor: int = 1,
    num_lex_per_anchor: int = 1,
    num_random_negs: int = 24,
    max_candidates: int = 128,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Build candidate image list + explicit multi-positive & ignore masks for a batch."""
    cand_set: dict[str, None] = {}
    for anc in batch_anchors:
        for pid in anc.positive_image_ids:
            cand_set[pid] = None

    if semantic_neg_map:
        for anc in batch_anchors:
            pool = semantic_neg_map.get(anc.anchor_id) or []
            if pool and num_sem_per_anchor > 0:
                for nid in rng.sample(pool, min(num_sem_per_anchor, len(pool))):
                    cand_set[nid] = None

    if lexical_neg_map:
        for anc in batch_anchors:
            pool = lexical_neg_map.get(anc.anchor_id) or []
            if pool and num_lex_per_anchor > 0:
                for nid in rng.sample(pool, min(num_lex_per_anchor, len(pool))):
                    cand_set[nid] = None

    if num_random_negs > 0 and all_gallery_ids:
        for rid in rng.sample(all_gallery_ids, min(num_random_negs, len(all_gallery_ids))):
            if len(cand_set) >= max_candidates:
                break
            cand_set[rid] = None

    cand_ids = list(cand_set.keys())
    if len(cand_ids) > max_candidates:
        must_keep = {pid for anc in batch_anchors for pid in anc.positive_image_ids}
        kept = [cid for cid in cand_ids if cid in must_keep]
        extras = [cid for cid in cand_ids if cid not in must_keep]
        cand_ids = kept + extras[: max(0, max_candidates - len(kept))]

    b_v = len(cand_ids)
    b_t = len(batch_anchors)
    pos_mask = np.zeros((b_v, b_t), dtype=np.float32)
    ignore_mask = np.zeros((b_v, b_t), dtype=np.float32)
    id_to_row = {cid: r for r, cid in enumerate(cand_ids)}

    for col, anc in enumerate(batch_anchors):
        for pid in anc.positive_image_ids:
            row = id_to_row.get(pid)
            if row is not None:
                pos_mask[row, col] = 1.0
    return cand_ids, pos_mask, ignore_mask


def save_mining_cache(
    path: Path,
    *,
    kind: str,
    model_adapter_sha256: str,
    data_hash: str,
    semantic_neg_map: dict[str, list[str]],
    lexical_neg_map: dict[str, list[str]],
    meta: dict[str, Any] | None = None,
) -> str:
    """Persist hard-negative mining artifacts with deterministic SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "kind": kind,
        "model_adapter_sha256": model_adapter_sha256,
        "data_hash": data_hash,
        "meta": meta or {},
        "semantic_neg_map": semantic_neg_map,
        "lexical_neg_map": lexical_neg_map,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
