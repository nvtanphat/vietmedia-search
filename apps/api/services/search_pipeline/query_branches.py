"""Dense and lexical branch execution helper for hybrid multimodal search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session

from apps.api.services.search_lexical import run_lexical_branch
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


def run_search_branches(
    db: Session,
    qdrant: QdrantStore,
    rt: RuntimeProtocol,
    sq: Any,
    gen: str,
    bm25_cap: int,
    dense_fn: Any,
) -> BranchOutput:
    """Run dense (Qdrant) and/or lexical (BM25) retrieval branches according to search mode."""
    dense: tuple[list[dict[str, Any]], bool, bool, str | None] = ([], False, False, None)
    if sq.mode in ("dense", "hybrid") or sq.query_image_b64:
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
        )
    return BranchOutput(dense[0], dense[1], dense[2], dense[3], lex[0], lex[1], lex[2], lex[3])
