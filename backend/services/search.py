"""Hybrid retrieval orchestrator reusing VietnameseBM25Index, RRF, and parent dedup."""
from __future__ import annotations

import hashlib
import time
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.db import Artifact, Asset, AssetVersion, SearchRun, Segment
from backend.services.ai_runtime import AIRuntime
from backend.storage import ObjectStore, QdrantStore
from src.vietmedia.retrieval import (
    VietnameseBM25Index,
    deduplicate_by_parent_asset,
    route_query,
    rrf_fuse_rankings,
)


def execute_search(
    db: Session,
    store: ObjectStore,
    qdrant: QdrantStore,
    runtime: AIRuntime,
    *,
    workspace_id: str,
    query_vi: str,
    target_kind: str | None = None,
    top_k: int = 10,
    mode: str = "hybrid",
) -> dict[str, Any]:
    """Run tenant-isolated hybrid (dense Qdrant + Vietnamese BM25) search with PG ACL recheck."""
    t0 = time.perf_counter()
    generation = runtime.active_generation
    routed = route_query(query_vi, has_query_image=False)

    # 1. Dense branch (SigLIP-2 locked adapter -> Qdrant named vector)
    t_ret0 = time.perf_counter()
    dense_hits: list[dict[str, Any]] = []
    cache_hit = False
    degraded = False
    if mode in ("dense", "hybrid"):
        qvec, cache_hit = runtime.encode_query_text(query_vi)
        try:
            dense_hits = qdrant.search_vectors(
                generation=generation,
                workspace_id=workspace_id,
                query_vector=qvec,
                embedding_dim=runtime.embedding_dim,
                limit=min(100, top_k * 5),
                target_kind=target_kind,
            )
        except Exception:
            degraded = True
            dense_hits = []

    # 2. Lexical branch (Vietnamese BM25 over derived OCR/caption/transcript + filenames)
    bm25_ranked: list[tuple[str, float]] = []
    seg_to_asset: dict[str, str] = {}
    seg_meta: dict[str, dict[str, Any]] = {}
    if mode in ("bm25", "hybrid"):
        q_assets = select(Asset, AssetVersion, Segment).join(
            AssetVersion, AssetVersion.asset_id == Asset.id
        ).join(
            Segment, Segment.asset_version_id == AssetVersion.id
        ).where(
            Asset.workspace_id == workspace_id,
            Asset.deleted_at.is_(None),
            Asset.status == "READY",
            Segment.generation == generation,
        )
        if target_kind in ("image", "video"):
            q_assets = q_assets.where(Asset.kind == target_kind)
        rows = list(db.execute(q_assets).all())
        doc_ids: list[str] = []
        texts: list[str] = []
        for asset, _ver, seg in rows:
            art_texts = [
                a.text_content
                for a in db.scalars(select(Artifact).where(Artifact.segment_id == seg.id, Artifact.text_content.is_not(None)))
                if a.text_content
            ]
            combined = " ".join([asset.filename, *art_texts]).strip()
            if combined:
                doc_ids.append(seg.id)
                texts.append(combined)
                seg_to_asset[seg.id] = asset.id
                seg_meta[seg.id] = {"asset": asset, "seg": seg}
        if doc_ids:
            bm25 = VietnameseBM25Index(doc_ids, texts)
            bm25_ranked = bm25.search(query_vi, top_k=min(100, top_k * 5))

    # 3. Fusion + parent-asset deduplication
    dense_seg_ids = [h["payload"]["segment_id"] for h in dense_hits if h["payload"].get("segment_id")]
    for h in dense_hits:
        sid = h["payload"].get("segment_id")
        aid = h["payload"].get("asset_id")
        if sid and aid:
            seg_to_asset[sid] = aid

    rankings: list[list[str]] = []
    if dense_seg_ids:
        rankings.append(dense_seg_ids)
    if bm25_ranked:
        rankings.append([sid for sid, _ in bm25_ranked])

    if not rankings:
        fused: list[tuple[str, float]] = []
    elif len(rankings) == 1:
        if dense_hits and dense_seg_ids == rankings[0]:
            fused = deduplicate_by_parent_asset(
                [(h["payload"]["segment_id"], float(h["score"])) for h in dense_hits if h["payload"].get("segment_id")],
                seg_to_asset,
                top_k=top_k,
            )
        else:
            fused = deduplicate_by_parent_asset(bm25_ranked, seg_to_asset, top_k=top_k)
    else:
        fused_segs = rrf_fuse_rankings(rankings, k=60, top_n=min(100, top_k * 5))
        fused = deduplicate_by_parent_asset(fused_segs, seg_to_asset, top_k=top_k)

    # 4. Authoritative PostgreSQL ACL/status recheck before returning results
    results: list[dict[str, Any]] = []
    dense_best_seg: dict[str, str] = {}
    for h in dense_hits:
        aid = h["payload"].get("asset_id")
        sid = h["payload"].get("segment_id")
        if aid and sid and aid not in dense_best_seg:
            dense_best_seg[aid] = sid
    for asset_id, score in fused:
        asset = db.scalar(
            select(Asset).where(
                Asset.id == asset_id,
                Asset.workspace_id == workspace_id,
                Asset.deleted_at.is_(None),
                Asset.status == "READY",
            )
        )
        if asset is None:
            continue
        best_seg_id = dense_best_seg.get(asset_id)
        seg = db.get(Segment, best_seg_id) if best_seg_id else None
        if seg is None:
            ver = db.scalar(select(AssetVersion).where(AssetVersion.asset_id == asset.id).order_by(AssetVersion.created_at.desc()))
            seg = (
                db.scalar(select(Segment).where(Segment.asset_version_id == ver.id, Segment.generation == generation))
                if ver
                else None
            )
        thumb_url = None
        if seg and seg.thumbnail_key:
            try:
                thumb_url = store.presign_get(seg.thumbnail_key)
            except Exception:
                thumb_url = None
        results.append(
            {
                "asset_id": asset.id,
                "segment_id": seg.id if seg else None,
                "filename": asset.filename,
                "kind": asset.kind,
                "start_ms": seg.start_ms if seg else None,
                "end_ms": seg.end_ms if seg else None,
                "rank": len(results) + 1,
                "ranking_score": round(float(score), 6),
                "thumbnail_url": thumb_url,
                "evidence": [{"type": "visual", "segment_id": seg.id}] if seg else [],
            }
        )

    retrieval_ms = (time.perf_counter() - t_ret0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0
    qhash = hashlib.sha256(query_vi.strip().lower().encode("utf-8")).hexdigest()
    run = SearchRun(
        workspace_id=workspace_id,
        generation=generation,
        query_hash=qhash,
        config_hash=runtime.lock_spec.config_hash(),
        result_ids_json=[r["asset_id"] for r in results],
        latency_ms=round(total_ms, 2),
        cache_hit=cache_hit,
    )
    db.add(run)
    db.commit()
    return {
        "search_run_id": run.id,
        "index_generation": generation,
        "routed_intent": routed,
        "degraded": degraded,
        "results": results,
        "latency_ms": {"total": round(total_ms, 2), "retrieval": round(retrieval_ms, 2), "rerank": 0.0},
    }
