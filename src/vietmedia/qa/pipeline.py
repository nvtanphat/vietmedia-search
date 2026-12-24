"""Canonical Multimodal RAG orchestration pipelines (QA-S, QA-C0, QA-C1).

- QA-S: Supplied-image VQA (benchmark supplies image IDs directly).
- QA-C0: Real corpus retrieval via chunked_exact_topk -> top-K images -> VLM reader.
         Reader NEVER receives ground-truth source image IDs directly.
- QA-C1: Real corpus retrieval -> evidence assembly (with optional OCR provenance) ->
         grounded VLM reader -> separated citation/grounding validation.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.retrieval.engine import chunked_exact_topk

from .contracts import QAResponse


def run_qa_s(
    reader: Any,
    question_vi: str,
    images: list[Any],
    image_ids: list[str],
    annotated_relevant_sources: set[str] | None = None,
) -> QAResponse:
    """Execute supplied-image VQA (QA-S)."""
    if len(images) != len(image_ids):
        raise ValueError("images and image_ids length mismatch")
    evidence = [
        EvidenceItem(evidence_id=f"ev_{i}", source_image_id=img_id, media_type="image")
        for i, img_id in enumerate(image_ids)
    ]
    resp: QAResponse = reader.answer(
        question_vi=question_vi,
        images=images,
        evidence=evidence,
        qa_mode="QA-S",
        annotated_relevant_sources=annotated_relevant_sources,
    )
    return resp


def run_qa_c0(
    reader: Any,
    question_vi: str,
    query_embedding: np.ndarray,
    corpus_embeddings: np.ndarray,
    corpus_ids: list[str],
    image_loader: Callable[[str], Any],
    top_k: int = 2,
    annotated_relevant_sources: set[str] | None = None,
) -> tuple[QAResponse, list[str], list[float]]:
    """Execute real corpus-based Multimodal RAG (QA-C0) without exposing GT IDs to reader."""
    ids_batch, scores_batch = chunked_exact_topk(
        query_embedding.reshape(1, -1), corpus_embeddings, corpus_ids, top_k=top_k
    )
    retrieved_ids = ids_batch[0]
    retrieved_scores = scores_batch[0]
    images = [image_loader(doc_id) for doc_id in retrieved_ids]
    evidence = [
        EvidenceItem(evidence_id=f"ev_{i}", source_image_id=doc_id, media_type="image")
        for i, doc_id in enumerate(retrieved_ids)
    ]
    resp = reader.answer(
        question_vi=question_vi,
        images=images,
        evidence=evidence,
        qa_mode="QA-C0",
        annotated_relevant_sources=annotated_relevant_sources,
    )
    return resp, retrieved_ids, retrieved_scores


def run_qa_c1(
    reader: Any,
    question_vi: str,
    query_embedding: np.ndarray,
    corpus_embeddings: np.ndarray,
    corpus_ids: list[str],
    image_loader: Callable[[str], Any],
    ocr_by_id: dict[str, str] | None = None,
    top_k: int = 2,
    annotated_relevant_sources: set[str] | None = None,
) -> tuple[QAResponse, list[str], list[float]]:
    """Execute grounded corpus Multimodal RAG (QA-C1) with OCR evidence provenance."""
    ids_batch, scores_batch = chunked_exact_topk(
        query_embedding.reshape(1, -1), corpus_embeddings, corpus_ids, top_k=top_k
    )
    retrieved_ids = ids_batch[0]
    retrieved_scores = scores_batch[0]
    images = [image_loader(doc_id) for doc_id in retrieved_ids]
    evidence = [
        EvidenceItem(
            evidence_id=f"ev_{i}",
            source_image_id=doc_id,
            media_type="image",
            ocr_text=(ocr_by_id.get(doc_id) if ocr_by_id else None),
        )
        for i, doc_id in enumerate(retrieved_ids)
    ]
    resp = reader.answer(
        question_vi=question_vi,
        images=images,
        evidence=evidence,
        qa_mode="QA-C1",
        annotated_relevant_sources=annotated_relevant_sources,
    )
    return resp, retrieved_ids, retrieved_scores
