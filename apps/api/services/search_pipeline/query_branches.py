"""Dense and lexical branch execution helper for hybrid multimodal search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from apps.api.services.search_lexical import run_lexical_branch
from apps.api.services.search_pipeline.provenance import EvidenceKey, evidence_key
from apps.api.storage import QdrantStore
from src.vietmedia.serving.runtime import RuntimeProtocol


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
    for seg_id, sc in b.bm25_ranked[:bm25_k]:
        aid = b.seg_to_asset.get(seg_id, "")
        if not aid or aid in seen:
            continue
        seen.add(aid)
        meta = b.lex_meta.get(seg_id, {})
        pool.append(
            {
                "asset_id": aid,
                "segment_id": seg_id,
                "score": float(sc),
                "matched_modality": meta.get("matched_modality") or "ocr",
                "snippet": meta.get("snippet") or None,
            }
        )


def _append_dense_pool(b: BranchOutput, siglip_k: int, seen: set[str], pool: list[dict[str, Any]]) -> None:
    for h in b.dense_hits[:siglip_k]:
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
                "matched_modality": "visual_vi",
                "snippet": None,
            }
        )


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


def _clap_cand_entry(h: dict[str, Any]) -> dict[str, Any]:
    pl = h.get("payload") or {}
    return {
        "asset_id": str(pl.get("asset_id") or ""),
        "segment_id": str(pl.get("segment_id") or ""),
        "start_ms": pl.get("start_ms"),
        "end_ms": pl.get("end_ms"),
        "score": float(h["score"]),
        "matched_modality": "audio_clap",
        "snippet": None,
    }


def _format_extra_candidates(
    clap_hits: list[dict[str, Any]],
    asr_ranked: list[tuple[str, float]],
    asr_s2a: dict[str, str],
    asr_meta: dict[str, dict[str, str]],
    moments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    clap = [_clap_cand_entry(h) for h in clap_hits[:4]]
    asr = [
        {
            "asset_id": asr_s2a.get(sid, ""),
            "segment_id": sid,
            "score": float(sc),
            "matched_modality": "asr",
            "snippet": asr_meta.get(sid, {}).get("snippet"),
        }
        for sid, sc in asr_ranked[:4]
    ]
    moms = [
        {
            "asset_id": m["asset_id"],
            "segment_id": m["segment_id"],
            "start_ms": m["start_ms"],
            "end_ms": m["end_ms"],
            "score": float(m["score"]),
            "matched_modality": m["modality"],
            "snippet": None,
        }
        for m in moments[:4]
    ]
    return clap + asr + moms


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
    )
    dense = dense_fn(db, qdrant, rt, sq, limit=max(1, siglip_k))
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
