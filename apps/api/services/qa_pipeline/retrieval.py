"""Candidate retrieval orchestration for grounded multimodal QA (union pool, rerank, strict_m3_s_prune)."""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from apps.api.db import Asset
from apps.api.services.qa_evidence import _resolve_exact_segment_and_version
from apps.api.services.qa_pipeline.media_loaders import resolve_hit_or_seg_bounds
from apps.api.services.qa_pipeline.rag_orchestrator import rerank_and_select_hits
from apps.api.services.search import compute_visual_retrieval_signals, execute_search, execute_union_search
from apps.api.services.search_pipeline.provenance import EvidenceKey, evidence_key
from apps.api.storage import ObjectStore, QdrantStore
from src.vietmedia.config import RetrievalPolicyConfig
from src.vietmedia.qa import plan_vietnamese_query, select_evidence_adaptive
from src.vietmedia.serving.runtime import RuntimeProtocol


def resolve_live_assets(db: Session, workspace_id: str, hits: list[dict[str, Any]]) -> list[Asset]:
    """Resolve deduplicated non-deleted workspace Assets from ranked hit dicts."""
    resolved: list[Asset] = []
    seen: set[str] = set()
    for hit in hits:
        aid = hit["asset_id"]
        if aid in seen:
            continue
        asset = db.get(Asset, aid)
        if asset is not None and asset.workspace_id == workspace_id and asset.deleted_at is None:
            resolved.append(asset)
            seen.add(aid)
    return resolved


def index_first_hits_by_asset(hits: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Index highest-ranked hit metadata per asset_id without lower-rank overwrites."""
    by_asset: dict[str, dict[str, Any]] = {}
    for h in hits:
        if aid := str(h.get("asset_id") or ""):
            by_asset.setdefault(aid, h)
    return by_asset


def _resolve_live_entries(
    db: Session, workspace_id: str, hits: list[dict[str, Any]]
) -> list[tuple[Asset, dict[str, Any] | None]]:
    """Resolve non-deleted workspace entries preserving distinct (asset_id, segment_id) evidence units."""
    entries: list[tuple[Asset, dict[str, Any] | None]] = []
    seen: set[EvidenceKey] = set()
    for hit in hits:
        aid = str(hit.get("asset_id") or "")
        key = evidence_key(hit)
        if not aid or key in seen:
            continue
        asset = db.get(Asset, aid)
        if asset is not None and asset.workspace_id == workspace_id and asset.deleted_at is None:
            entries.append((asset, hit))
            seen.add(key)
    return entries


def _build_selected_hit(db: Session, generation: str, asset: Asset, hm: dict[str, Any] | None) -> dict[str, Any] | None:
    meta = hm or {}
    pref = str(meta["segment_id"]) if meta.get("segment_id") else None
    ver, seg = _resolve_exact_segment_and_version(db, asset, generation, pref)
    if ver is None:
        return None
    s_ms, e_ms, s_bbox = resolve_hit_or_seg_bounds(seg, meta)
    return {
        "asset_id": asset.id,
        "kind": asset.kind,
        "segment_id": seg.id if seg is not None else "",
        "start_ms": s_ms,
        "end_ms": e_ms,
        "bbox": s_bbox,
        "ranking_score": 0.5,
    }


def score_selected_for_selective(
    db: Session,
    store: ObjectStore,
    runtime: RuntimeProtocol,
    workspace_id: str,
    question_vi: str,
    entries: list[tuple[Asset, dict[str, Any] | None]],
) -> dict[str, float]:
    """Compute real rerank_top1 on user-selected QA-S entries without silently dropping selections."""
    rp = getattr(runtime, "runtime_policy", None)
    if rp is None or not rp.reranker.enabled or "rerank_top1" not in rp.selective.feature_schema or not entries:
        return {}
    raw_hits = [_build_selected_hit(db, runtime.active_generation, a, hm) for a, hm in entries]
    hits = [h for h in raw_hits if h is not None]
    if not hits:
        return {}
    _chosen, rk_meta = rerank_and_select_hits(
        db,
        runtime,
        workspace_id=workspace_id,
        question_vi=question_vi,
        hits=hits,
        max_images=len(hits),
        store=store,
        selection_mode="budgeted",
    )
    return {"rerank_top1": float(rk_meta["rerank_top1"])} if rk_meta.get("rerank_top1") is not None else {}


def _select_candidate_entries(
    db: Session,
    workspace_id: str,
    hits: list[dict[str, Any]],
    ret_cfg: RetrievalPolicyConfig,
    question_vi: str,
    eff_top_k: int,
) -> list[tuple[Asset, dict[str, Any] | None]]:
    if ret_cfg.selection_policy == "adaptive_score_ratio" and hits:
        sel = select_evidence_adaptive(
            [h["asset_id"] for h in hits],
            [float(h["ranking_score"]) for h in hits],
            query_vi=question_vi,
            min_images=ret_cfg.min_images,
            max_images=eff_top_k,
            score_ratio_threshold=ret_cfg.score_ratio_threshold,
        )
        chosen = set(sel["selected_ids"])
        hits = [h for h in hits if h["asset_id"] in chosen]
    else:
        hits = hits[:eff_top_k]
    return _resolve_live_entries(db, workspace_id, hits)


def _resolve_rag_plan_and_pool(runtime: RuntimeProtocol, question_vi: str, eff_top_k: int) -> tuple[bool, int, bool]:
    rk_cfg = runtime.runtime_policy.reranker if runtime.runtime_policy is not None else None
    use_rk = bool(rk_cfg is not None and rk_cfg.enabled)
    pool_size = max(eff_top_k, rk_cfg.candidate_pool_size) if (use_rk and rk_cfg is not None) else max(eff_top_k, 4)
    plan = plan_vietnamese_query(question_vi)
    lex_ocr_only = plan.intent not in {"speech_question", "acoustic_event", "temporal_event", "cross_modal_multihop"}
    return use_rk, pool_size, lex_ocr_only


def _run_qa_search(
    db: Session,
    store: ObjectStore,
    qdrant: QdrantStore,
    runtime: RuntimeProtocol,
    kw: dict[str, Any],
    use_strict: bool,
    pool_size: int,
    lex_ocr_only: bool,
) -> dict[str, Any]:
    ws, q_vi, ret_cfg = kw["workspace_id"], kw["question_vi"], kw["ret_cfg"]
    if use_strict:
        sig_k = max(1, pool_size - int(ret_cfg.bm25_top_k))
        return execute_union_search(
            db,
            store,
            qdrant,
            runtime,
            workspace_id=ws,
            query_vi=q_vi,
            bm25_top_k=ret_cfg.bm25_top_k,
            siglip_top_k=sig_k,
            lexical_only_ocr=lex_ocr_only,
            include_multimodal=not lex_ocr_only,
        )
    return execute_search(
        db,
        store,
        qdrant,
        runtime,
        workspace_id=ws,
        query_vi=q_vi,
        top_k=pool_size,
        mode=ret_cfg.mode,
        lexical_only_ocr=lex_ocr_only,
    )


def _apply_rerank_selection_entries(
    db: Session,
    store: ObjectStore,
    runtime: RuntimeProtocol,
    ws: str,
    q_vi: str,
    hits: list[dict[str, Any]],
    eff_top_k: int,
    use_strict: bool,
    signals: dict[str, float],
) -> tuple[list[tuple[Asset, dict[str, Any] | None]], dict[str, float], dict[str, Any]]:
    sel_mode = "strict_m3_s_prune" if use_strict else "budgeted"
    chosen, rk_meta = rerank_and_select_hits(
        db,
        runtime,
        workspace_id=ws,
        question_vi=q_vi,
        hits=hits,
        max_images=eff_top_k,
        store=store,
        selection_mode=sel_mode,
    )
    if rk_meta.get("rerank_top1") is not None:
        signals["rerank_top1"] = float(rk_meta["rerank_top1"])
    return _resolve_live_entries(db, ws, chosen), signals, rk_meta


def retrieve_workspace_entries_with_meta(
    db: Session, store: ObjectStore, qdrant: QdrantStore, runtime: RuntimeProtocol, **kw: Any
) -> tuple[list[tuple[Asset, dict[str, Any] | None]], dict[str, float], dict[str, Any]]:
    """Retrieve workspace evidence alongside RAG sufficiency metadata for fail-closed control flow."""
    ws, q_vi, ret_cfg, eff_top_k = kw["workspace_id"], kw["question_vi"], kw["ret_cfg"], kw["eff_top_k"]
    use_rk, pool_size, lex_ocr_only = _resolve_rag_plan_and_pool(runtime, q_vi, eff_top_k)
    use_strict = use_rk and ret_cfg.strategy == "vl_rerank_strict_m3"
    search_res = _run_qa_search(db, store, qdrant, runtime, kw, use_strict, pool_size, lex_ocr_only)
    signals = {k: float(v) for k, v in (search_res.get("retrieval_signals") or {}).items()}
    if kw["need_selective_cfg"] and ret_cfg.mode == "bm25":
        vs = compute_visual_retrieval_signals(db, qdrant, runtime, workspace_id=ws, query_vi=q_vi)
        signals["top1_visual"], signals["visual_margin"] = float(vs["top1_visual"]), float(vs["visual_margin"])
    hits = list(search_res["results"])
    if use_rk and hits:
        return _apply_rerank_selection_entries(db, store, runtime, ws, q_vi, hits, eff_top_k, use_strict, signals)
    return _select_candidate_entries(db, ws, hits, ret_cfg, q_vi, eff_top_k), signals, {}


def retrieve_workspace_entries(
    db: Session, store: ObjectStore, qdrant: QdrantStore, runtime: RuntimeProtocol, **kw: Any
) -> tuple[list[tuple[Asset, dict[str, Any] | None]], dict[str, float]]:
    """Retrieve workspace segment-level evidence using union pool + multimodal rerank when configured."""
    entries, signals, _meta = retrieve_workspace_entries_with_meta(db, store, qdrant, runtime, **kw)
    return entries, signals


def retrieve_workspace_assets(
    db: Session, store: ObjectStore, qdrant: QdrantStore, runtime: RuntimeProtocol, **kw: Any
) -> tuple[list[Asset], dict[str, float], dict[str, dict[str, Any]]]:
    """Backwards-compatible wrapper returning deduplicated assets and first-hit metadata."""
    entries, signals = retrieve_workspace_entries(db, store, qdrant, runtime, **kw)
    hits = [hm for _a, hm in entries if hm is not None]
    assets = resolve_live_assets(db, kw["workspace_id"], hits) if hits else [a for a, _ in entries]
    return assets, signals, index_first_hits_by_asset(hits)
