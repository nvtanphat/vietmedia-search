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
from src.vietmedia.retrieval.fusion import resolve_branch_weights

LEXICAL_MODALITIES = ("ocr", "asr", "transcript", "caption")
LEXICAL_MODALITIES_NO_ASR = ("ocr", "caption")
VALID_TARGET_KINDS = ("image", "video", "audio")
_BM25_CACHE_MAX = 16
_BM25_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()


def cached_bm25_index(cache_key: tuple[Any, ...], build_fn: Any) -> Any:
    if cache_key in _BM25_CACHE:
        _BM25_CACHE.move_to_end(cache_key)
        return _BM25_CACHE[cache_key]
    idx = build_fn()
    _BM25_CACHE[cache_key] = idx
    while len(_BM25_CACHE) > _BM25_CACHE_MAX:
        _BM25_CACHE.popitem(last=False)
    return idx


def corpus_sig(doc_ids: list[str], texts: list[str]) -> str:
    h = hashlib.blake2b(digest_size=16)
    for did, txt in zip(doc_ids, texts, strict=True):
        db_b, tb_b = did.encode("utf-8"), txt.encode("utf-8")
        h.update(f"{len(db_b)}:".encode("ascii") + db_b + f":{len(tb_b)}:".encode("ascii") + tb_b + b"\x00")
    return h.hexdigest()


_cached_bm25_index = cached_bm25_index
_corpus_sig = corpus_sig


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


def _collapse_ranked_to_assets(
    pairs: list[tuple[str, float]], s2a: dict[str, str]
) -> tuple[list[str], dict[str, str], dict[str, float]]:
    """Keep only each asset's single highest-scoring segment within a branch to avoid length bias."""
    best_seg: dict[str, str] = {}
    best_score: dict[str, float] = {}
    for sid, raw_sc in pairs:
        aid = s2a.get(sid, "")
        sc = float(raw_sc)
        if aid and (aid not in best_score or sc > best_score[aid]):
            best_score[aid], best_seg[aid] = sc, sid
    ordered = sorted(best_score, key=lambda a: (-best_score[a], a))
    return ordered, best_seg, best_score


def _collapse_dense_to_assets(
    hits: list[dict[str, Any]], s2a: dict[str, str]
) -> tuple[list[str], dict[str, str], dict[str, float]]:
    pairs: list[tuple[str, float]] = []
    for h in hits:
        pl = h.get("payload") or {}
        sid, aid = str(pl.get("segment_id") or ""), str(pl.get("asset_id") or "")
        if sid:
            if aid:
                s2a[sid] = aid
            pairs.append((sid, float(h["score"])))
    return _collapse_ranked_to_assets(pairs, s2a)


def _branch_tag_and_snippet(
    branch: str, aid: str, branch_best: dict[str, dict[str, str]], lex_meta: dict[str, dict[str, str]]
) -> tuple[str, str]:
    if branch not in ("ocr_bm25", "asr_bm25"):
        return branch, ""
    lm = lex_meta.get(branch_best[branch][aid]) or {}
    default_tag = "ocr" if branch == "ocr_bm25" else "asr"
    return lm.get("matched_modality") or default_tag, lm.get("snippet") or ""


def _collect_provenance(
    matched: list[str],
    aid: str,
    branch_best: dict[str, dict[str, str]],
    rank_maps: dict[str, dict[str, int]],
    lex_meta: dict[str, dict[str, str]],
) -> tuple[str, str, list[dict[str, Any]]]:
    tags: list[str] = []
    snippet = ""
    contrib: list[dict[str, Any]] = []
    for branch in matched:
        tag, snip = _branch_tag_and_snippet(branch, aid, branch_best, lex_meta)
        snippet = snippet or snip
        if tag not in tags:
            tags.append(tag)
        contrib.append({"modality": tag, "segment_id": branch_best[branch][aid], "rank": rank_maps[branch][aid]})
    mod = f"hybrid:{'+'.join(tags)}" if len(tags) >= 2 else (tags[0] if tags else "bm25")
    return mod, snippet, contrib


def _format_asset_hit(
    aid: str,
    score: float,
    b_best: dict[str, dict[str, str]],
    ranks: dict[str, dict[str, int]],
    eff_w: dict[str, float],
    lex_meta: dict[str, dict[str, str]],
    rrf_k: int,
) -> dict[str, Any]:
    """Select winning segment using exact effective weighted-RRF contribution; ignore zero-weight branches."""
    present = [b for b in ("visual_vi", "audio_clap", "ocr_bm25", "asr_bm25") if aid in b_best[b]]
    matched = [b for b in present if eff_w.get(b, 0.0) > 0.0] or present
    top_b = max(matched, key=lambda b: (eff_w.get(b, 1.0) / (rrf_k + ranks[b][aid]), -ranks[b][aid]))
    mod, snippet, contrib = _collect_provenance(matched, aid, b_best, ranks, lex_meta)
    return {
        "asset_id": aid,
        "segment_id": b_best[top_b][aid],
        "score": round(float(score), 6),
        "matched_modality": mod,
        "snippet": snippet or None,
        "contributing_segments": contrib,
    }


def _single_branch_assets(
    active: dict[str, list[str]],
    b_best: dict[str, dict[str, str]],
    b_sc: dict[str, dict[str, float]],
    ranks: dict[str, dict[str, int]],
    eff_w: dict[str, float],
    lex_meta: dict[str, dict[str, str]],
    rrf_k: int,
    top_k: int,
) -> list[dict[str, Any]]:
    if not active:
        return []
    bn = next(iter(active))
    return [_format_asset_hit(a, b_sc[bn][a], b_best, ranks, eff_w, lex_meta, rrf_k) for a in active[bn][:top_k]]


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
    """Aggregate each branch to best-segment-per-asset first, then fuse across distinct modalities."""
    d_o, d_s, d_v = _collapse_dense_to_assets(dense_hits, seg_to_asset)
    c_o, c_s, c_v = _collapse_dense_to_assets(clap_hits or [], seg_to_asset)
    o_o, o_s, o_v = _collapse_ranked_to_assets(bm25_ranked, seg_to_asset)
    a_o, a_s, a_v = _collapse_ranked_to_assets(asr_ranked or [], seg_to_asset)
    b_best = {"visual_vi": d_s, "audio_clap": c_s, "ocr_bm25": o_s, "asr_bm25": a_s}
    b_sc = {"visual_vi": d_v, "audio_clap": c_v, "ocr_bm25": o_v, "asr_bm25": a_v}
    active = {k: v for k, v in (("visual_vi", d_o), ("audio_clap", c_o), ("ocr_bm25", o_o), ("asr_bm25", a_o)) if v}
    ranks = {k: {aid: i + 1 for i, aid in enumerate(v)} for k, v in active.items()}
    method = "weighted_rrf" if branch_weights else "rrf"
    eff_w = resolve_branch_weights(list(active), method, branch_weights)
    if len(active) < 2:
        return _single_branch_assets(active, b_best, b_sc, ranks, eff_w, lex_meta, rrf_k, top_k)
    fused = fuse_multimodal_rankings(active, method=method, branch_weights=branch_weights, rrf_k=rrf_k, top_k=top_k)
    return [_format_asset_hit(aid, sc, b_best, ranks, eff_w, lex_meta, rrf_k) for aid, sc in fused]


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
    routing_uncertainty: str | None = None,
) -> dict[str, Any]:
    """Assemble final search API response payload."""
    bm25_top1 = round(float(bm25_ranked[0][1]), 4) if bm25_ranked else 0.0
    return {
        "search_run_id": run_id,
        "index_generation": generation,
        "routed_intent": routed,
        "routing_uncertainty": routing_uncertainty,
        "degraded": degraded,
        "degraded_reason": degraded_reason,
        "lexical_sources": sorted(lexical_sources),
        "results": results,
        "retrieval_signals": {**summarize_visual_signals(dense_hits), "bm25_top1": bm25_top1},
        "latency_ms": {"total": round(total_ms, 2), "retrieval": round(retrieval_ms, 2), "rerank": round(rerank_ms, 2)},
    }
