"""Pure helpers for infographic retrieval fine-tuning (text-tower LoRA + hard negative mining).

Shared between local unit tests and Kaggle T4 training/evaluation entrypoints:
- Canonical image SHA-256 deduplication and multi-positive question-to-image grouping.
- Explicit filtering of underspecified generic questions (union positives > max_positives).
- Semantic (frozen SigLIP-2) and lexical (cached OCR-BM25) semi-hard negative mining with
  strict false-negative masking across union positives and SHA-256 duplicate groups.
- Balanced batch assembly for E1 (random/in-batch) and E2 (semantic + lexical semi-hard).
- LoRA parameter-space WiSE-FT linear interpolation (bounded recovery only when needed).
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.vietmedia.retrieval.engine import l2_normalize, normalize_query_vi


@dataclass(frozen=True)
class InfographicAnchor:
    """Unique normalized training question mapped to its union of canonical positive image IDs."""

    anchor_id: str
    question: str
    normalized_question: str
    positive_image_ids: tuple[str, ...]
    kind: str  # "single" | "multi"


def build_image_sha_canonical_map(
    image_rels: list[str],
    image_root: Path,
) -> tuple[dict[str, str], dict[str, str], list[list[str]]]:
    """Hash images and map every path to a canonical representative (handles exact duplicates).

    Returns (rel_to_canonical, rel_to_sha256, duplicate_groups).
    """
    by_sha: dict[str, list[str]] = defaultdict(list)
    rel_to_sha: dict[str, str] = {}
    for rel in sorted(set(image_rels)):
        p = image_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing image for SHA-256 audit: {p}")
        with p.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        rel_to_sha[rel] = digest
        by_sha[digest].append(rel)

    rel_to_canonical: dict[str, str] = {}
    dup_groups: list[list[str]] = []
    for digest, group in sorted(by_sha.items()):
        canon = sorted(group)[0]
        for rel in group:
            rel_to_canonical[rel] = canon
        if len(group) > 1:
            dup_groups.append(sorted(group))
    return rel_to_canonical, rel_to_sha, dup_groups


def build_infographic_anchors(
    records: list[dict[str, Any]],
    *,
    rel_to_canonical: dict[str, str] | None = None,
    max_positives_per_anchor: int = 4,
    excluded_image_ids: set[str] | None = None,
) -> tuple[list[InfographicAnchor], dict[str, Any]]:
    """Group QA rows by normalized question into unique multi-positive retrieval anchors.

    Excludes:
    - Any record touching `excluded_image_ids` (fails closed on split leakage!).
    - Underspecified generic questions mapping to > `max_positives_per_anchor` distinct
      canonical images (e.g. "tiêu đề chính của infographic này là gì?").
    """
    excl = excluded_image_ids or set()
    q_to_raw: dict[str, str] = {}
    q_to_pos: dict[str, set[str]] = defaultdict(set)
    q_to_kinds: dict[str, set[str]] = defaultdict(set)
    leaked = 0

    for rec in records:
        q_raw = str(rec.get("question", "")).strip()
        imgs = list(rec.get("image_paths") or [])
        if not q_raw or not imgs:
            continue
        if any(im in excl for im in imgs):
            leaked += 1
            continue
        q_norm = normalize_query_vi(q_raw, lowercase=True)
        q_to_raw.setdefault(q_norm, q_raw)
        q_to_kinds[q_norm].add(str(rec.get("kind", "single")))
        for im in imgs:
            canon = rel_to_canonical.get(im, im) if rel_to_canonical else im
            q_to_pos[q_norm].add(canon)

    if leaked > 0:
        raise ValueError(f"Split leakage detected: {leaked} training records touch excluded val/dev/test images")

    anchors: list[InfographicAnchor] = []
    skipped_generic: list[dict[str, Any]] = []
    for q_norm in sorted(q_to_pos.keys()):
        pos = tuple(sorted(q_to_pos[q_norm]))
        if len(pos) > max_positives_per_anchor:
            skipped_generic.append({"normalized_question": q_norm, "num_positives": len(pos)})
            continue
        aid = hashlib.sha256(q_norm.encode("utf-8")).hexdigest()[:16]
        kind = "multi" if len(pos) > 1 or "multi" in q_to_kinds[q_norm] else "single"
        anchors.append(
            InfographicAnchor(
                anchor_id=aid,
                question=q_to_raw[q_norm],
                normalized_question=q_norm,
                positive_image_ids=pos,
                kind=kind,
            )
        )

    audit = {
        "input_records": len(records),
        "unique_questions": len(q_to_pos),
        "kept_anchors": len(anchors),
        "kept_single": sum(1 for a in anchors if a.kind == "single"),
        "kept_multi": sum(1 for a in anchors if a.kind == "multi"),
        "skipped_generic_count": len(skipped_generic),
        "skipped_generic_samples": skipped_generic[:15],
        "max_positives_per_anchor": max_positives_per_anchor,
    }
    return anchors, audit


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
    """Mine semi-hard visual negatives strictly excluding ALL union positives.

    Uses a semi-hard rank band `[band_start, band_end)` instead of top-1 to avoid pushing
    apart unannotated valid infographics (false negatives).
    """
    if len(anchors) != query_embs.shape[0]:
        raise ValueError("anchors length must match query_embs rows")
    if len(gallery_ids) != gallery_embs.shape[0]:
        raise ValueError("gallery_ids length must match gallery_embs rows")

    q = l2_normalize(query_embs.astype(np.float32))
    g = l2_normalize(gallery_embs.astype(np.float32))
    sim = q @ g.T  # (Q, G)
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


def assemble_infographic_batch_candidates(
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
    """Build candidate image list + explicit multi-positive & ignore masks for a batch.

    Returns (candidate_ids, pos_mask[B_v, B_t], ignore_mask[B_v, B_t]).
    Every positive of every anchor in the batch is included (zero dropped positives).
    """
    cand_set: dict[str, None] = {}
    for anc in batch_anchors:
        for pid in anc.positive_image_ids:
            cand_set[pid] = None

    if semantic_neg_map:
        for anc in batch_anchors:
            pool = semantic_neg_map.get(anc.anchor_id) or []
            if pool and num_sem_per_anchor > 0:
                k = min(num_sem_per_anchor, len(pool))
                for nid in rng.sample(pool, k):
                    cand_set[nid] = None

    if lexical_neg_map:
        for anc in batch_anchors:
            pool = lexical_neg_map.get(anc.anchor_id) or []
            if pool and num_lex_per_anchor > 0:
                k = min(num_lex_per_anchor, len(pool))
                for nid in rng.sample(pool, k):
                    cand_set[nid] = None

    if num_random_negs > 0 and all_gallery_ids:
        sample_n = min(num_random_negs, len(all_gallery_ids))
        for rid in rng.sample(all_gallery_ids, sample_n):
            if len(cand_set) >= max_candidates:
                break
            cand_set[rid] = None

    cand_ids = list(cand_set.keys())
    if len(cand_ids) > max_candidates:
        # Never drop any batch positive when enforcing max_candidates.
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


def interpolate_lora_state_dict(
    base_state: dict[str, Any],
    tuned_state: dict[str, Any],
    alpha: float,
) -> dict[str, Any]:
    """WiSE-FT-inspired linear interpolation strictly over matching trainable LoRA tensors.

    `result = (1 - alpha) * base_state + alpha * tuned_state`.
    Uses alpha=0.0 -> exact locked R2_dual_lora, alpha=1.0 -> exact tuned candidate.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if set(base_state.keys()) != set(tuned_state.keys()):
        missing = set(base_state.keys()) ^ set(tuned_state.keys())
        raise ValueError(f"LoRA state_dict keys mismatch: {sorted(missing)[:5]}")
    out: dict[str, Any] = {}
    for k in base_state:
        b_t = base_state[k]
        t_t = tuned_state[k]
        if hasattr(b_t, "float"):
            out[k] = ((1.0 - alpha) * b_t.float() + alpha * t_t.float()).to(b_t.dtype)
        else:
            out[k] = (1.0 - alpha) * b_t + alpha * t_t
    return out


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
