"""Gallery sampling, OCR indexing, and R0/R1/R2 candidate ranking preparation."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

from src.vietmedia.grounding import EvidenceCandidate
from src.vietmedia.qa import build_ocr_bm25_index, hybrid_retrieve_rrf
from src.vietmedia.retrieval import chunked_exact_topk, validate_and_normalize_embeddings
from src.vietmedia.serving.runtime import AIRuntime

from .candidates import make_candidates_from_scores
from .ocr_cache import build_or_load_ocr_cache


def _partition_req_distractor(
    all_img_paths: list[Path], qa_root: Path, req_rels: set[str]
) -> tuple[list[Path], list[Path]]:
    req_paths, dist_paths = [], []
    for p in all_img_paths:
        target = req_paths if p.relative_to(qa_root).as_posix() in req_rels else dist_paths
        target.append(p)
    return req_paths, dist_paths


def _select_gallery_paths(
    qa_items: list[dict[str, Any]], qa_root: Path, max_gallery_images: int, gallery_seed: int
) -> tuple[list[Path], int]:
    all_img_paths = sorted(
        p
        for p in (qa_root / "images").rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    total_avail = len(all_img_paths)
    if total_avail <= max_gallery_images:
        return all_img_paths, total_avail
    req_rels = {p for it in qa_items for p in it["image_paths"]}
    req_paths, dist_paths = _partition_req_distractor(all_img_paths, qa_root, req_rels)
    random.Random(gallery_seed).shuffle(dist_paths)
    selected = sorted(
        req_paths + dist_paths[: max(0, max_gallery_images - len(req_paths))],
        key=lambda x: x.relative_to(qa_root).as_posix(),
    )
    return selected, total_avail


def _to_cands(hits: list[tuple[str, float]], modality: str, ocr_by_id: dict[str, str]) -> list[EvidenceCandidate]:
    return [
        EvidenceCandidate(
            evidence_id=doc_id,
            source_id=doc_id,
            score=round(float(sc), 6),
            rank=r,
            modality=modality,
            parent_id=doc_id,
            text_snippet=ocr_by_id.get(doc_id, "")[:200],
        )
        for r, (doc_id, sc) in enumerate(hits, start=1)
    ]


def _rank_single_query(
    question: str,
    q_emb: Any,
    gallery_embs: Any,
    gallery_ids: list[str],
    bm25_index: Any,
    ocr_by_id: dict[str, str],
    *,
    rrf_k: int,
    bm25_top_k: int,
    visual_weight: float,
    bm25_weight: float,
) -> tuple[list[EvidenceCandidate], list[EvidenceCandidate], list[EvidenceCandidate], tuple[float, float], float]:
    g_ids, g_sc = chunked_exact_topk(q_emb, gallery_embs, gallery_ids, top_k=min(bm25_top_k, len(gallery_ids)))
    c_r0 = make_candidates_from_scores(
        g_ids[0], [float(x) for x in g_sc[0]], "global_visual", ocr_by_id=ocr_by_id, top_n=10
    )
    vis_sig = (c_r0[0].score if c_r0 else 0.0, (c_r0[0].score - c_r0[1].score) if len(c_r0) > 1 else 0.0)
    bm_hits = bm25_index.search(question, top_k=bm25_top_k)
    c_r1 = _to_cands(bm_hits[:10], "ocr_bm25", ocr_by_id)
    bm_top1 = c_r1[0].score if c_r1 else 0.0
    rrf_hits = hybrid_retrieve_rrf(
        question,
        g_ids[0],
        bm25_index,
        rrf_k=rrf_k,
        top_n=10,
        bm25_top_k=bm25_top_k,
        visual_weight=visual_weight,
        bm25_weight=bm25_weight,
    )
    c_r2 = _to_cands(rrf_hits, "rrf_hybrid", ocr_by_id)
    return c_r0, c_r1, c_r2, vis_sig, bm_top1


def _encode_gallery_and_queries(
    rt: AIRuntime, selected_paths: list[Path], qa_items: list[dict[str, Any]]
) -> tuple[Any, Any, float]:
    t_g0 = time.perf_counter()
    gallery_embs = validate_and_normalize_embeddings(
        rt.retrieval_encoder().encode_images(selected_paths), expected_dim=rt.embedding_dim
    )
    global_index_s = round(time.perf_counter() - t_g0, 2)
    q_embs = validate_and_normalize_embeddings(
        rt.retrieval_encoder().encode_texts([it["question"] for it in qa_items]), expected_dim=rt.embedding_dim
    )
    return gallery_embs, q_embs, global_index_s


def _score_gallery_queries(
    qa_items: list[dict[str, Any]],
    q_embs: Any,
    gallery_embs: Any,
    gallery_ids: list[str],
    bm25_index: Any,
    ocr_by_id: dict[str, str],
    rank_kw: dict[str, Any],
) -> tuple[list[Any], list[Any], list[Any], list[Any], list[float], list[float]]:
    r0_cands, r1_cands, r2_cands, vis_top1, bm25_top1, q_lats_ms = [], [], [], [], [], []
    for idx, it in enumerate(qa_items):
        tq0 = time.perf_counter()
        c0, c1, c2, vsig, btop = _rank_single_query(
            it["question"], q_embs[idx : idx + 1], gallery_embs, gallery_ids, bm25_index, ocr_by_id, **rank_kw
        )
        q_lats_ms.append((time.perf_counter() - tq0) * 1000.0)
        r0_cands.append(c0)
        r1_cands.append(c1)
        r2_cands.append(c2)
        vis_top1.append(vsig)
        bm25_top1.append(btop)
    return r0_cands, r1_cands, r2_cands, vis_top1, bm25_top1, q_lats_ms


def _build_gallery_prep_dict(
    total_avail: int,
    gallery_ids: list[str],
    path_by_rel: dict[str, Path],
    gallery_embs: Any,
    q_embs: Any,
    ocr_out: tuple[Any, ...],
    bm25_index: Any,
    global_index_s: float,
    scored: tuple[Any, ...],
) -> dict[str, Any]:
    ocr_by_id, ocr_lats_ms, ocr_meta = ocr_out
    r0_cands, r1_cands, r2_cands, vis_top1, bm25_top1, q_lats_ms = scored
    return {
        "total_avail": total_avail,
        "gallery_ids": gallery_ids,
        "path_by_rel": path_by_rel,
        "gallery_embs": gallery_embs,
        "q_embs": q_embs,
        "ocr_by_id": ocr_by_id,
        "ocr_lats_ms": ocr_lats_ms,
        "ocr_meta": ocr_meta,
        "bm25_index": bm25_index,
        "global_index_s": global_index_s,
        "q_lats_ms": q_lats_ms,
        "r0_cands": r0_cands,
        "r1_cands": r1_cands,
        "r2_cands": r2_cands,
        "vis_top1": vis_top1,
        "bm25_top1": bm25_top1,
    }


def _prepare_gallery_and_rankings(
    rt: AIRuntime, qa_items: list[dict[str, Any]], qa_root: Path, ocr_cache_path: Path, **kw: Any
) -> dict[str, Any]:
    """Index gallery images with SigLIP 2 and EasyOCR/PaddleOCR once, then rank R0/R1/R2."""
    selected_paths, total_avail = _select_gallery_paths(qa_items, qa_root, kw["max_gallery_images"], kw["gallery_seed"])
    gallery_ids = [p.relative_to(qa_root).as_posix() for p in selected_paths]
    path_by_rel = dict(zip(gallery_ids, selected_paths))
    rt.retrieval_encoder()
    rt.qa_adapter()
    ocr_by_id, _, ocr_lats_ms, ocr_meta = build_or_load_ocr_cache(
        gallery_ids, path_by_rel, ocr_cache_path, ocr_backend=kw["ocr_backend"]
    )
    bm25_index = build_ocr_bm25_index(ocr_by_id)
    gallery_embs, q_embs, global_index_s = _encode_gallery_and_queries(rt, selected_paths, qa_items)
    rank_kw = {
        "rrf_k": int(kw.get("rrf_k", 60)),
        "bm25_top_k": int(kw.get("bm25_top_k", 20)),
        "visual_weight": float(kw.get("visual_weight", 1.0)),
        "bm25_weight": float(kw.get("bm25_weight", 1.0)),
    }
    scored = _score_gallery_queries(qa_items, q_embs, gallery_embs, gallery_ids, bm25_index, ocr_by_id, rank_kw)
    return _build_gallery_prep_dict(
        total_avail,
        gallery_ids,
        path_by_rel,
        gallery_embs,
        q_embs,
        (ocr_by_id, ocr_lats_ms, ocr_meta),
        bm25_index,
        global_index_s,
        scored,
    )
