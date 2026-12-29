"""Resolve active indexed evidence against SQL before using vector or lexical hits."""

from typing import Any

from sqlalchemy import Select, select
from sqlalchemy.orm import Session

from apps.api.db import Artifact, Asset, EmbeddingRef, Segment
from apps.api.services.asset_views import latest_version_id
from apps.api.services.qa_pipeline.media_loaders import extract_timed_chunks
from src.vietmedia.retrieval import TemporalEvidenceSpan
from src.vietmedia.retrieval.hybrid import tokenize_vi


def live_segments(workspace_id: str, generation: str) -> Select[tuple[Asset, Segment]]:
    return (
        select(Asset, Segment)
        .select_from(Asset)
        .join(Segment, Segment.asset_version_id == latest_version_id(Asset.id))
        .where(
            Asset.workspace_id == workspace_id,
            Asset.deleted_at.is_(None),
            Asset.status == "READY",
            Asset.active_generation == generation,
            Segment.generation == generation,
        )
    )


def resolve_segments(
    db: Session, workspace_id: str, generation: str, hits: list[dict[str, Any]]
) -> dict[tuple[str, str], tuple[Asset, Segment]]:
    ids = [h["segment_id"] for h in hits if h.get("segment_id")]
    stmt = live_segments(workspace_id, generation).where(Segment.id.in_(ids))
    return {(a.id, s.id): (a, s) for a, s in db.execute(stmt)}


def matches_point(point: dict[str, Any], asset: Asset, seg: Segment, point_id: str | None) -> bool:
    payload = point.get("payload") or {}
    if not point_id or point.get("point_id") != point_id or payload.get("asset_id") != asset.id:
        return False
    expected = {
        "workspace_id": asset.workspace_id,
        "asset_version_id": seg.asset_version_id,
        "generation": seg.generation,
        "kind": asset.kind,
        "segment_kind": seg.kind,
        "start_ms": seg.start_ms,
        "end_ms": seg.end_ms,
    }
    return payload.get("segment_id") == seg.id and all(payload.get(k) == v for k, v in expected.items())


def filter_authorized_hits_by_vector(
    db: Session, hits: list[dict[str, Any]], workspace_id: str, generation: str, vector_name: str
) -> list[dict[str, Any]]:
    """Check point ownership and discard stale or misattributed ANN hits before fusion."""
    ids = [(h.get("payload") or {}).get("segment_id") for h in hits]
    if not ids:
        return []
    stmt = (
        live_segments(workspace_id, generation)
        .add_columns(EmbeddingRef.point_id)
        .join(EmbeddingRef, EmbeddingRef.segment_id == Segment.id)
        .where(Segment.id.in_(ids), EmbeddingRef.generation == generation, EmbeddingRef.vector_name == vector_name)
    )
    refs = {s.id: (a, s, pid) for a, s, pid in db.execute(stmt)}
    return [h for h, sid in zip(hits, ids, strict=True) if sid in refs and matches_point(h, *refs[sid])]


EvidenceKey = tuple[str, str, int | None, int | None]


def evidence_key(hit: dict[str, Any]) -> EvidenceKey:
    """A clip can supply several disjoint moments using the same covering segment."""
    return (str(hit.get("asset_id") or ""), str(hit.get("segment_id") or ""), hit.get("start_ms"), hit.get("end_ms"))


def _query_span_texts(
    db: Session, seg_ids: set[str], modality: str
) -> tuple[dict[str, str], dict[str, tuple[tuple[int, int, str], ...]]]:
    mods = ("ocr",) if modality == "ocr" else ("asr", "transcript")
    q = select(Artifact.segment_id, Artifact.text_content, Artifact.spans_json).where(
        Artifact.segment_id.in_(seg_ids), Artifact.modality.in_(mods), Artifact.text_content.is_not(None)
    )
    texts: dict[str, str] = {}
    timed: dict[str, tuple[tuple[int, int, str], ...]] = {}
    for sid, txt, raw_spans in db.execute(q).all():
        if clean := str(txt or "").strip():
            texts.setdefault(sid, clean[:400])
        if chunks := extract_timed_chunks(raw_spans):
            timed[sid] = chunks
    return texts, timed


def filter_chunks_for_query(
    chunks: tuple[tuple[int, int, str], ...], query_vi: str
) -> tuple[tuple[int, int, str], ...]:
    """Keep only ASR timed chunks overlapping query tokens so unrelated speech never boosts a window."""
    if not chunks or not query_vi.strip():
        return chunks
    q_toks = {t for t in tokenize_vi(query_vi) if len(t) >= 2}
    if not q_toks:
        return chunks
    return tuple(ch for ch in chunks if q_toks & set(tokenize_vi(ch[2])))


def _build_sorted_spans(
    db: Session, rows: list[Any], score_map: dict[str, float], mod: str, vid: str, query_vi: str = ""
) -> list[TemporalEvidenceSpan]:
    texts, timed = _query_span_texts(db, {r[0] for r in rows}, mod)
    spans: list[TemporalEvidenceSpan] = []
    for sid, s, e in rows:
        if s is None or e is None:
            continue
        raw_chunks = timed.get(sid, ())
        if sid not in texts and not raw_chunks:
            continue
        matched_chunks = filter_chunks_for_query(raw_chunks, query_vi) if mod == "asr" else raw_chunks
        spans.append(
            TemporalEvidenceSpan(
                sid,
                int(s),
                max(int(s) + 1, int(e)),
                score_map[sid],
                mod,
                vid,
                texts.get(sid, ""),
                matched_chunks,
                bool(raw_chunks),
            )
        )
    spans.sort(key=lambda sp: (-sp.score, sp.segment_id))
    return spans


def load_video_evidence_spans(
    db: Session, ws: str, gen: str, vid: str, ranked: list[tuple[str, float]] | None, mod: str, *, query_vi: str = ""
) -> list[TemporalEvidenceSpan]:
    """Load strictly version/asset-scoped evidence spans sorted by relevance score."""
    score_map = {sid: float(sc) for sid, sc in (ranked or ()) if sid}
    if not (score_map and ws and gen):
        return []
    stmt = (
        live_segments(ws, gen)
        .with_only_columns(Segment.id, Segment.start_ms, Segment.end_ms)
        .where(Asset.id == vid, Segment.id.in_(score_map))
    )
    if mod == "ocr":
        stmt = stmt.where(~((Segment.kind == "clip") & (Segment.unit_key == "global")))
    rows = list(db.execute(stmt).all())
    return _build_sorted_spans(db, rows, score_map, mod, vid, query_vi=query_vi) if rows else []


def _derived_contrib_hit(parent: dict[str, Any], item: dict[str, Any], aid: str, cid: str) -> dict[str, Any]:
    sc = float(parent.get("ranking_score") or parent.get("score") or 0.0)
    return {
        "asset_id": aid,
        "segment_id": cid,
        "start_ms": item.get("start_ms"),
        "end_ms": item.get("end_ms"),
        "kind": parent.get("kind"),
        "matched_modality": str(item.get("modality") or "visual"),
        "score": sc,
        "ranking_score": sc,
        "branch_rank": item.get("rank") or parent.get("branch_rank") or parent.get("rank"),
        "score_type": str(item.get("score_type") or parent.get("score_type") or "raw"),
        "snippet": None,
        "snippet_source": None,
        "contributing_segments": (),
        "parent_segment_id": str(parent.get("segment_id") or "") or None,
        "_is_contributing": True,
    }


def _append_contrib_items(
    hit: dict[str, Any],
    aid: str,
    seen_keys: set[EvidenceKey],
    seen_segs: set[tuple[str, str]],
    expanded: list[dict[str, Any]],
) -> None:
    for item in hit.get("contributing_segments") or ():
        cid = str(item.get("segment_id") or "")
        if not cid:
            continue
        has_span = item.get("start_ms") is not None or item.get("end_ms") is not None
        ck = evidence_key(
            {"asset_id": aid, "segment_id": cid, "start_ms": item.get("start_ms"), "end_ms": item.get("end_ms")}
        )
        if (not has_span and (aid, cid) in seen_segs) or ck in seen_keys:
            continue
        expanded.append(_derived_contrib_hit(hit, item, aid, cid))
        seen_keys.add(ck)
        seen_segs.add((aid, cid))


def expand_contributing_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand distinct evidence units with two passes so primary hits always precede/override contributing entries."""
    expanded: list[dict[str, Any]] = []
    seen_keys: set[EvidenceKey] = set()
    seen_segs: set[tuple[str, str]] = set()
    primaries: list[tuple[dict[str, Any], str]] = []
    for hit in hits:
        aid = str(hit.get("asset_id") or "")
        if not aid:
            continue
        primaries.append((hit, aid))
        pk = evidence_key(hit)
        if pk not in seen_keys:
            expanded.append(hit)
            seen_keys.add(pk)
            seen_segs.add((aid, str(hit.get("segment_id") or "")))
    for hit, aid in primaries:
        _append_contrib_items(hit, aid, seen_keys, seen_segs, expanded)
    return expanded


def hit_modalities(entry: dict[str, Any]) -> set[str]:
    """Extract normalized modality tags from a single or hybrid matched_modality field."""
    raw = str(entry.get("matched_modality") or "").strip().lower()
    if raw.startswith("hybrid:"):
        return {m for m in raw[7:].split("+") if m}
    return {raw} if raw else set()


def append_multimodal_candidate(
    pool: list[dict[str, Any]],
    seen: set[EvidenceKey],
    seen_mods: dict[str, set[str]],
    same_mod_counts: dict[tuple[str, str], int],
    entry: dict[str, Any],
    cap_same_modality: int = 2,
    max_modalities_per_asset: int = 4,
) -> None:
    """Allow novel modalities on an asset up to max_modalities_per_asset while capping repeats."""
    key = evidence_key(entry)
    aid = key[0]
    if not aid or key in seen:
        return
    mods = hit_modalities(entry)
    cur_mods = seen_mods.setdefault(aid, set())
    if mods - cur_mods:
        if len(cur_mods) >= max_modalities_per_asset:
            return
    elif mods and all(same_mod_counts.get((aid, m), 0) >= cap_same_modality for m in mods):
        return
    seen.add(key)
    cur_mods.update(mods)
    for m in mods:
        same_mod_counts[(aid, m)] = same_mod_counts.get((aid, m), 0) + 1
    pool.append(entry)
