"""Lexical Vietnamese BM25 branch with bounded corpus cache and asset-accumulated RRF fusion."""

from __future__ import annotations

import hashlib
from collections import OrderedDict, defaultdict
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import Artifact, Asset, Segment
from apps.api.services.search_pipeline.provenance import live_segments
from src.vietmedia.qa import build_ocr_bm25_index
from src.vietmedia.retrieval import VietnameseBM25Index, fuse_multimodal_rankings

LEXICAL_MODALITIES = ("ocr", "asr", "transcript", "caption")
LEXICAL_MODALITIES_NO_ASR = ("ocr", "caption")
VALID_TARGET_KINDS = ("image", "video", "audio")
_BM25_CACHE_MAX = 16
_BM25_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()


def _cached_bm25_index(cache_key: tuple[Any, ...], build_fn: Any) -> Any:
    if cache_key in _BM25_CACHE:
        _BM25_CACHE.move_to_end(cache_key)
        return _BM25_CACHE[cache_key]
    idx = build_fn()
    _BM25_CACHE[cache_key] = idx
    while len(_BM25_CACHE) > _BM25_CACHE_MAX:
        _BM25_CACHE.popitem(last=False)
    return idx


def _corpus_sig(doc_ids: list[str], texts: list[str]) -> str:
    h = hashlib.blake2b(digest_size=16)
    for did, txt in zip(doc_ids, texts, strict=True):
        h.update(f"{did}\x00{len(txt)}\x00".encode())
    return h.hexdigest()


def _load_lexical_rows(
    db: Session, ws_id: str, gen: str, target_kind: str | None, ocr_only: bool, include_asr: bool
) -> tuple[list[tuple[Asset, Segment]], dict[str, list[tuple[str, str]]]]:
    q = live_segments(ws_id, gen)
    if target_kind in VALID_TARGET_KINDS:
        q = q.where(Asset.kind == target_kind)
    rows = list(db.execute(q).all())
    seg_ids = [seg.id for _asset, seg in rows]
    arts: dict[str, list[tuple[str, str]]] = defaultdict(list)
    if seg_ids:
        mods = ("ocr",) if ocr_only else (LEXICAL_MODALITIES if include_asr else LEXICAL_MODALITIES_NO_ASR)
        stmt = select(Artifact.segment_id, Artifact.modality, Artifact.text_content).where(
            Artifact.segment_id.in_(seg_ids), Artifact.modality.in_(mods), Artifact.text_content.is_not(None)
        )
        for sid, mod, txt in db.execute(stmt).all():
            if txt and txt.strip():
                arts[sid].append((mod, txt.strip()))
    return rows, arts


def _doc_meta(arts: list[tuple[str, str]], joined: str, filename: str, ocr_only: bool) -> tuple[str, str]:
    if ocr_only:
        return "ocr", joined[:240]
    if arts:
        return arts[0][0], arts[0][1][:240]
    return "filename", filename


def _join_doc_text(filename: str, arts: list[tuple[str, str]], ocr_only: bool) -> str:
    pieces = [t for _m, t in arts] if ocr_only else [filename, *[t for _m, t in arts]]
    return " ".join(pieces).strip()


def _collect_doc(
    asset: Asset, seg: Segment, raw_arts: list[tuple[str, str]], ocr_only: bool
) -> tuple[str | None, str, str, str, set[str]]:
    arts = [a for a in raw_arts if not ocr_only or a[0] == "ocr"]
    srcs = {mod for mod, _t in arts}
    if not ocr_only and asset.filename:
        srcs.add("filename")
    joined = _join_doc_text(asset.filename, arts, ocr_only)
    if not (ocr_only or joined):
        return None, "", "", "", srcs
    top_m, snip = _doc_meta(arts, joined, asset.filename, ocr_only)
    return seg.id, joined, top_m, snip, srcs


def _collect_lexical_docs(
    rows: list[tuple[Asset, Segment]], arts_map: dict[str, list[tuple[str, str]]], *, ocr_only: bool
) -> tuple[list[str], list[str], dict[str, str], dict[str, dict[str, str]], set[str]]:
    doc_ids, texts, s2a, meta, sources = [], [], {}, {}, set()
    for asset, seg in rows:
        sid, joined, top_m, snip, srcs = _collect_doc(asset, seg, arts_map.get(seg.id, []), ocr_only)
        sources.update(srcs)
        if sid is not None:
            doc_ids.append(sid)
            texts.append(joined)
            s2a[sid] = asset.id
            meta[sid] = {"matched_modality": top_m, "snippet": snip}
    return doc_ids, texts, s2a, meta, sources


def run_lexical_branch(
    db: Session,
    *,
    workspace_id: str,
    generation: str,
    query_vi: str,
    target_kind: str | None,
    top_k: int,
    bm25_top_k_cfg: int,
    lexical_only_ocr: bool,
    include_asr: bool = True,
) -> tuple[list[tuple[str, float]], dict[str, str], dict[str, dict[str, str]], set[str]]:
    """Run cached Vietnamese BM25 over clean OCR or all lexical metadata without ASR double-counting."""
    rows, arts_map = _load_lexical_rows(db, workspace_id, generation, target_kind, lexical_only_ocr, include_asr)
    doc_ids, texts, s2a, meta, sources = _collect_lexical_docs(rows, arts_map, ocr_only=lexical_only_ocr)
    if not doc_ids:
        return [], s2a, meta, sources
    ck = (workspace_id, generation, target_kind, lexical_only_ocr, include_asr, _corpus_sig(doc_ids, texts))
    if lexical_only_ocr:
        idx = _cached_bm25_index(ck, lambda: build_ocr_bm25_index(dict(zip(doc_ids, texts, strict=True))))
        return idx.search(query_vi, top_k=min(100, max(bm25_top_k_cfg, top_k))), s2a, meta, sources
    idx = _cached_bm25_index(ck, lambda: VietnameseBM25Index(doc_ids, texts))
    return idx.search(query_vi, top_k=min(100, max(bm25_top_k_cfg, top_k * 5))), s2a, meta, sources


def _resolve_mod_and_snippet(has_dense: bool, has_clap: bool, lm: dict[str, str] | None) -> tuple[str, str]:
    if lm is not None:
        parts = [p for flag, p in ((has_dense, "visual_vi"), (has_clap, "audio_clap")) if flag]
        return (f"hybrid:{'+'.join(parts)}+" if parts else "") + lm["matched_modality"], lm.get("snippet") or ""
    if has_dense and has_clap:
        return "hybrid:visual_vi+audio_clap", ""
    return ("audio_clap", "") if has_clap else (("visual_vi", "") if has_dense else ("bm25", ""))


def _hit_entry(
    seg_id: str,
    score: float,
    s2a: dict[str, str],
    dense_map: dict[str, dict[str, Any]],
    lex_meta: dict[str, dict[str, str]],
    matched_lex: set[str],
    clap_map: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    active_lm = lex_meta.get(seg_id) if seg_id in matched_lex else None
    mod, snippet = _resolve_mod_and_snippet(seg_id in dense_map, seg_id in (clap_map or {}), active_lm)
    return {
        "asset_id": s2a.get(seg_id, ""),
        "segment_id": seg_id,
        "score": float(score),
        "matched_modality": mod,
        "snippet": snippet or None,
    }


def _collect_dense_index(
    hits: list[dict[str, Any]], s2a: dict[str, str]
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    ids: list[str] = []
    by_seg: dict[str, dict[str, Any]] = {}
    for h in hits:
        sid, aid = h["payload"].get("segment_id"), h["payload"].get("asset_id")
        if sid:
            ids.append(sid)
            by_seg.setdefault(sid, h)
            if aid:
                s2a[sid] = aid
    return ids, by_seg


def _single_branch_hits(
    d_ids: list[str],
    d_map: dict[str, dict[str, Any]],
    c_ids: list[str],
    c_map: dict[str, dict[str, Any]],
    lex: list[tuple[str, float]],
    s2a: dict[str, str],
    lex_meta: dict[str, dict[str, str]],
    matched_lex: set[str],
) -> list[dict[str, Any]]:
    if d_ids:
        return [_hit_entry(s, float(d_map[s]["score"]), s2a, d_map, {}, set()) for s in d_ids]
    if c_ids:
        return [_hit_entry(s, float(c_map[s]["score"]), s2a, {}, lex_meta, set(), c_map) for s in c_ids]
    return [_hit_entry(s, sc, s2a, {}, lex_meta, matched_lex) for s, sc in lex]


def _merge_mod_tags(bucket: list[str], raw_mod: str) -> None:
    for part in raw_mod.replace("hybrid:", "").split("+"):
        if part and part not in bucket:
            bucket.append(part)


def _aggregate_by_asset(hits: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    """Accumulate multimodal scores across distinct segments of the same asset keeping best segment."""
    best: dict[str, dict[str, Any]] = {}
    scores: dict[str, float] = {}
    mods: dict[str, list[str]] = {}
    for h in hits:
        aid = str(h.get("asset_id") or "")
        if not aid:
            continue
        sc = float(h.get("score") or 0.0)
        scores[aid] = scores.get(aid, 0.0) + max(0.0, sc)
        _merge_mod_tags(mods.setdefault(aid, []), str(h.get("matched_modality") or ""))
        if aid not in best or sc > float(best[aid]["score"]):
            best[aid] = dict(h)
    return [
        {
            **best[aid],
            "score": round(scores[aid], 6),
            "matched_modality": (
                f"hybrid:{'+'.join(mods[aid])}" if len(mods[aid]) >= 2 else best[aid]["matched_modality"]
            ),
        }
        for aid in sorted(best, key=lambda a: -scores[a])[:top_k]
    ]


def _active_branches(
    d_ids: list[str], c_ids: list[str], bm25: list[tuple[str, float]], asr: list[tuple[str, float]]
) -> dict[str, list[str]]:
    pairs = (
        ("visual_vi", d_ids),
        ("audio_clap", c_ids),
        ("ocr_bm25", [s for s, _ in bm25]),
        ("asr_bm25", [s for s, _ in asr]),
    )
    return {k: v for k, v in pairs if v}


def fuse_rankings(
    dense_hits: list[dict[str, Any]],
    bm25_ranked: list[tuple[str, float]],
    seg_to_asset: dict[str, str],
    lex_meta: dict[str, dict[str, str]],
    *,
    rrf_k: int,
    top_k: int,
    clap_hits: list[dict[str, Any]] | None = None,
    asr_ranked: list[tuple[str, float]] | None = None,
    branch_weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Fuse visual, CLAP (512-d), OCR, and ASR rankings, accumulating evidence per asset honestly."""
    d_ids, d_map = _collect_dense_index(dense_hits, seg_to_asset)
    c_ids, c_map = _collect_dense_index(clap_hits or [], seg_to_asset)
    asr_list = asr_ranked or []
    matched_lex = {s for s, _ in bm25_ranked} | {s for s, _ in asr_list}
    branches = _active_branches(d_ids, c_ids, bm25_ranked, asr_list)
    if len(branches) >= 2:
        method = "weighted_rrf" if branch_weights else "rrf"
        fused = fuse_multimodal_rankings(
            branches, method=method, branch_weights=branch_weights, rrf_k=rrf_k, top_k=min(200, max(50, top_k * 10))
        )
        hits = [_hit_entry(s, sc, seg_to_asset, d_map, lex_meta, matched_lex, c_map) for s, sc in fused]
    else:
        hits = _single_branch_hits(
            d_ids, d_map, c_ids, c_map, bm25_ranked or asr_list, seg_to_asset, lex_meta, matched_lex
        )
    return _aggregate_by_asset(hits, top_k=top_k)


def summarize_visual_signals(dense_hits: list[dict[str, Any]]) -> dict[str, float]:
    """Compute top-1 visual score and margin for selective-answering signal extraction."""
    top1 = round(float(dense_hits[0]["score"]), 4) if dense_hits else 0.0
    margin = round(float(dense_hits[0]["score"]) - float(dense_hits[1]["score"]), 4) if len(dense_hits) > 1 else 0.0
    return {"top1_visual": top1, "visual_margin": margin}


def build_search_response(
    run_id: str,
    generation: str,
    routed: str,
    degraded: bool,
    degraded_reason: str | None,
    lexical_sources: set[str],
    results: list[dict[str, Any]],
    dense_hits: list[dict[str, Any]],
    bm25_ranked: list[tuple[str, float]],
    total_ms: float,
    retrieval_ms: float,
    rerank_ms: float = 0.0,
) -> dict[str, Any]:
    """Assemble final search API response payload."""
    bm25_top1 = round(float(bm25_ranked[0][1]), 4) if bm25_ranked else 0.0
    return {
        "search_run_id": run_id,
        "index_generation": generation,
        "routed_intent": routed,
        "degraded": degraded,
        "degraded_reason": degraded_reason,
        "lexical_sources": sorted(lexical_sources),
        "results": results,
        "retrieval_signals": {**summarize_visual_signals(dense_hits), "bm25_top1": bm25_top1},
        "latency_ms": {"total": round(total_ms, 2), "retrieval": round(retrieval_ms, 2), "rerank": round(rerank_ms, 2)},
    }
