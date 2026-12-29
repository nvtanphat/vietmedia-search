"""Dense and lexical branch execution helper for hybrid multimodal search."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from apps.api.services.search_lexical import run_lexical_branch
from apps.api.services.search_pipeline.provenance import EvidenceKey, evidence_key
from apps.api.storage import QdrantStore
from src.vietmedia.perception import crop_normalized_bbox
from src.vietmedia.retrieval import compose_multimodal_query_vector
from src.vietmedia.serving.runtime import RuntimeProtocol


def decode_and_crop_query_image(query_image_b64: str | None, bbox: list[float] | None) -> Any:
    from PIL import Image

    try:
        raw = base64.b64decode((query_image_b64 or "").encode("ascii"), validate=True)
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise ValueError("invalid_query_image") from exc
    if bbox is not None and len(bbox) == 4:
        if any(v < 0.0 or v > 1.0 for v in bbox) or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            raise ValueError("invalid_query_bbox")
        pil_img = crop_normalized_bbox(pil_img, bbox)
    return pil_img


def encode_query_vector(rt: RuntimeProtocol, sq: Any) -> tuple[np.ndarray, bool]:
    """Encode Vietnamese text and optional cropped query image into the locked visual vector space."""
    if not sq.query_image_b64:
        return rt.encode_query_text(sq.query_vi)
    pil_img = decode_and_crop_query_image(sq.query_image_b64, sq.query_bbox)
    img_vec = np.asarray(rt.encode_pil_images([pil_img])[0], dtype=np.float32)  # type: ignore[attr-defined]
    if not sq.query_vi.strip():
        return compose_multimodal_query_vector(img_vec, None), False
    txt_vec, cache_hit = rt.encode_query_text(sq.query_vi)
    return compose_multimodal_query_vector(
        img_vec, txt_vec, image_weight=sq.image_weight, text_weight=1.0 - sq.image_weight
    ), cache_hit


@dataclass(frozen=True)
class BranchOutput:
    """Combined outputs from dense Qdrant and Vietnamese lexical BM25 branches."""

    dense_hits: list[dict[str, Any]]
    cache_hit: bool
    degraded: bool
    degraded_reason: str | None
    bm25_ranked: list[tuple[str, float]]
    seg_to_asset: dict[str, str]
    lex_meta: dict[str, dict[str, str]]
    lexical_sources: set[str]
    query_vector: np.ndarray | None = None


def _append_bm25_pool(b: BranchOutput, bm25_k: int, seen: set[str], pool: list[dict[str, Any]]) -> None:
    added = 0
    for seg_id, sc in b.bm25_ranked:
        if added >= bm25_k:
            break
        aid = b.seg_to_asset.get(seg_id, "")
        if not aid or aid in seen:
            continue
        seen.add(aid)
        meta = b.lex_meta.get(seg_id, {})
        mod = meta.get("matched_modality") or "ocr"
        pool.append(
            {
                "asset_id": aid,
                "segment_id": seg_id,
                "score": float(sc),
                "score_type": "bm25",
                "branch_rank": added + 1,
                "matched_modality": mod,
                "snippet": meta.get("snippet") or None,
                "snippet_source": mod if meta.get("snippet") else None,
            }
        )
        added += 1


def _append_dense_pool(b: BranchOutput, siglip_k: int, seen: set[str], pool: list[dict[str, Any]]) -> None:
    added = 0
    for h in b.dense_hits:
        if added >= siglip_k:
            break
        pl = h.get("payload") or {}
        aid, sid = str(pl.get("asset_id") or ""), str(pl.get("segment_id") or "")
        if not aid or aid in seen:
            continue
        seen.add(aid)
        pool.append(
            {
                "asset_id": aid,
                "segment_id": sid,
                "score": float(h["score"]),
                "score_type": "siglip_cosine",
                "branch_rank": added + 1,
                "matched_modality": "visual_vi",
                "snippet": None,
                "snippet_source": None,
            }
        )
        added += 1


def _merge_union_pool(b: BranchOutput, bm25_k: int, siglip_k: int) -> list[dict[str, Any]]:
    seen_assets: set[str] = set()
    pool: list[dict[str, Any]] = []
    _append_bm25_pool(b, bm25_k, seen_assets, pool)
    _append_dense_pool(b, siglip_k, seen_assets, pool)
    return pool


def _append_seg_entry(
    pool: list[dict[str, Any]],
    seen: set[EvidenceKey],
    per_asset: dict[str, int],
    entry: dict[str, Any],
    cap_per_asset: int = 2,
) -> None:
    key = evidence_key(entry)
    aid = key[0]
    if not aid or key in seen or per_asset.get(aid, 0) >= cap_per_asset:
        return
    seen.add(key)
    per_asset[aid] = per_asset.get(aid, 0) + 1
    pool.append(entry)


def _clap_cand_entry(h: dict[str, Any], rank: int) -> dict[str, Any]:
    pl = h.get("payload") or {}
    return {
        "asset_id": str(pl.get("asset_id") or ""),
        "segment_id": str(pl.get("segment_id") or ""),
        "start_ms": pl.get("start_ms"),
        "end_ms": pl.get("end_ms"),
        "score": float(h["score"]),
        "score_type": "clap_cosine",
        "branch_rank": rank,
        "matched_modality": "audio_clap",
        "snippet": None,
        "snippet_source": None,
    }


def _interleave_modalities(branches: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Round-robin interleave non-empty modalities so no branch starves another."""
    out: list[dict[str, Any]] = []
    max_len = max((len(b) for b in branches), default=0)
    for idx in range(max_len):
        for branch in branches:
            if idx < len(branch):
                out.append(branch[idx])
    return out


def _format_extra_candidates(
    clap_hits: list[dict[str, Any]],
    asr_ranked: list[tuple[str, float]],
    asr_s2a: dict[str, str],
    asr_meta: dict[str, dict[str, str]],
    moments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    clap = [_clap_cand_entry(h, r) for r, h in enumerate(clap_hits, start=1)]
    asr = [
        {
            "asset_id": asr_s2a.get(sid, ""),
            "segment_id": sid,
            "score": float(sc),
            "score_type": "bm25",
            "branch_rank": r,
            "matched_modality": "asr",
            "snippet": asr_meta.get(sid, {}).get("snippet"),
            "snippet_source": "asr" if asr_meta.get(sid, {}).get("snippet") else None,
        }
        for r, (sid, sc) in enumerate(asr_ranked, start=1)
    ]
    moms = [
        {
            "asset_id": m["asset_id"],
            "segment_id": m["segment_id"],
            "start_ms": m["start_ms"],
            "end_ms": m["end_ms"],
            "score": float(m["score"]),
            "score_type": "temporal_moment",
            "branch_rank": r,
            "matched_modality": m["modality"],
            "snippet": None,
            "snippet_source": None,
        }
        for r, m in enumerate(moments, start=1)
    ]
    return _interleave_modalities([clap, asr, moms])


def merge_multimodal_union_pool(
    base_pool: list[dict[str, Any]],
    clap_hits: list[dict[str, Any]],
    asr_ranked: list[tuple[str, float]],
    asr_s2a: dict[str, str],
    asr_meta: dict[str, dict[str, str]],
    moments: list[dict[str, Any]],
    *,
    extra_cap: int = 8,
) -> list[dict[str, Any]]:
    """Append CLAP, ASR, and video-moment candidates preserving distinct (asset_id, segment_id) units."""
    seen = {evidence_key(p) for p in base_pool}
    per_asset: dict[str, int] = {}
    for p in base_pool:
        per_asset[str(p["asset_id"])] = per_asset.get(str(p["asset_id"]), 0) + 1
    extras: list[dict[str, Any]] = []
    for cand in _format_extra_candidates(clap_hits, asr_ranked, asr_s2a, asr_meta, moments):
        _append_seg_entry(extras, seen, per_asset, cand)
    return base_pool + extras[:extra_cap]


def run_union_candidate_branches(
    db: Session,
    qdrant: QdrantStore,
    rt: RuntimeProtocol,
    sq: Any,
    gen: str,
    bm25_k: int,
    siglip_k: int,
    dense_fn: Any,
    *,
    include_asr: bool = True,
) -> tuple[list[dict[str, Any]], BranchOutput]:
    """Build exact BM25(bm25_k) union SigLIP-2(siglip_k) pool deduplicated by asset preserving winning segment."""
    lex = run_lexical_branch(
        db,
        workspace_id=sq.workspace_id,
        generation=gen,
        query_vi=sq.query_vi,
        target_kind=sq.target_kind,
        top_k=bm25_k,
        bm25_top_k_cfg=bm25_k,
        lexical_only_ocr=sq.lexical_only_ocr,
        include_asr=include_asr,
    )
    dense = dense_fn(db, qdrant, rt, sq, limit=min(100, max(1, siglip_k * 5)))
    b = BranchOutput(dense[0], dense[1], dense[2], dense[3], lex[0], lex[1], lex[2], lex[3], dense[4])
    return _merge_union_pool(b, bm25_k, siglip_k), b


def run_search_branches(
    db: Session,
    qdrant: QdrantStore,
    rt: RuntimeProtocol,
    sq: Any,
    gen: str,
    bm25_cap: int,
    dense_fn: Any,
    *,
    include_asr: bool = True,
) -> BranchOutput:
    """Run dense (Qdrant) and/or lexical (BM25) retrieval branches according to search mode."""
    dense: tuple[list[dict[str, Any]], bool, bool, str | None, np.ndarray | None] = ([], False, False, None, None)
    if (sq.mode in ("dense", "hybrid") and sq.target_kind != "audio") or sq.query_image_b64:
        dense = dense_fn(db, qdrant, rt, sq, limit=min(100, sq.top_k * 5))
    lex: tuple[list[tuple[str, float]], dict[str, str], dict[str, dict[str, str]], set[str]] = ([], {}, {}, set())
    if sq.query_vi.strip() and sq.mode in ("bm25", "hybrid"):
        lex = run_lexical_branch(
            db,
            workspace_id=sq.workspace_id,
            generation=gen,
            query_vi=sq.query_vi,
            target_kind=sq.target_kind,
            top_k=sq.top_k,
            bm25_top_k_cfg=bm25_cap,
            lexical_only_ocr=sq.lexical_only_ocr,
            include_asr=include_asr,
        )
    return BranchOutput(dense[0], dense[1], dense[2], dense[3], lex[0], lex[1], lex[2], lex[3], dense[4])
