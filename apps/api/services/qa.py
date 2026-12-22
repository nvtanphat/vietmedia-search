"""Grounded Visual QA service reusing Qwen3VLAdapter and strict no-fabrication citation rules."""
from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import Asset, AssetVersion, Segment
from apps.api.services.search import execute_search
from apps.api.storage import ObjectStore, QdrantStore
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.retrieval import sample_uniform_frames


def execute_grounded_qa(
    db: Session,
    store: ObjectStore,
    qdrant: QdrantStore,
    runtime: Any,
    *,
    workspace_id: str,
    question_vi: str,
    asset_ids: list[str] | None = None,
    top_k: int = 2,
) -> dict[str, Any]:
    """Answer a Vietnamese visual question strictly from ACL-verified workspace media.

    NEVER fabricates citations when the model omits valid evidence references.
    """
    request_id = str(uuid.uuid4())
    resolved_assets: list[Asset] = []
    seen_ids: set[str] = set()
    if asset_ids:
        for aid in asset_ids[:4]:
            if aid in seen_ids:
                continue
            asset = db.scalar(
                select(Asset).where(
                    Asset.id == aid,
                    Asset.workspace_id == workspace_id,
                    Asset.deleted_at.is_(None),
                )
            )
            if asset is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"asset_not_found:{aid}")
            resolved_assets.append(asset)
            seen_ids.add(aid)
        qa_mode = "QA-S"
    else:
        search_res = execute_search(
            db,
            store,
            qdrant,
            runtime,
            workspace_id=workspace_id,
            query_vi=question_vi,
            top_k=max(1, min(top_k, 4)),
            mode="hybrid",
        )
        for hit in search_res["results"]:
            aid = hit["asset_id"]
            if aid in seen_ids:
                continue
            asset = db.get(Asset, aid)
            if asset is not None and asset.workspace_id == workspace_id and asset.deleted_at is None:
                resolved_assets.append(asset)
                seen_ids.add(aid)
        qa_mode = "QA-C0"

    model_version = f"{runtime.lock_spec.qa.model_id}@{runtime.lock_spec.qa.model_revision[:8]}"
    adapter_sha = runtime.lock_spec.qa.adapter.sha256 if runtime.lock_spec.qa.adapter else None

    if not resolved_assets:
        return {
            "request_id": request_id,
            "status": "insufficient_evidence",
            "qa_mode": qa_mode,
            "answer_vi": "Không tìm thấy tài nguyên media phù hợp trong không gian làm việc để trả lời câu hỏi này.",
            "citations": [],
            "schema_valid": True,
            "validation_error": None,
            "semantic_claim_support_status": "unannotated_not_evaluated",
            "model_version": model_version,
            "adapter_sha256": adapter_sha,
            "latency_ms": 0.0,
        }

    from PIL import Image

    with tempfile.TemporaryDirectory(prefix="vms_qa_") as td:
        tmp_dir = Path(td)
        images: list[Any] = []
        evidence: list[EvidenceItem] = []
        citation_meta: dict[str, dict[str, Any]] = {}
        for idx, asset in enumerate(resolved_assets):
            ver = db.scalar(select(AssetVersion).where(AssetVersion.asset_id == asset.id).order_by(AssetVersion.created_at.desc()))
            if ver is None:
                continue
            ext = Path(ver.blob_key).suffix or ".jpg"
            local_path = tmp_dir / f"ev_{idx}{ext}"
            store.download_to_file(ver.blob_key, local_path)
            if asset.kind == "video":
                pil_img = sample_uniform_frames(local_path, num_frames=1)[0]
            else:
                pil_img = Image.open(local_path).convert("RGB")
            seg = db.scalar(
                select(Segment).where(Segment.asset_version_id == ver.id, Segment.generation == runtime.active_generation)
            )
            images.append(pil_img)
            ev_id = f"ev_{idx}"
            evidence.append(EvidenceItem(evidence_id=ev_id, source_image_id=asset.id, media_type=asset.kind))
            citation_meta[ev_id] = {
                "asset_id": asset.id,
                "filename": asset.filename,
                "kind": asset.kind,
                "segment_id": seg.id if seg else None,
                "start_ms": seg.start_ms if seg else None,
                "end_ms": seg.end_ms if seg else None,
            }

        if not images:
            return {
                "request_id": request_id,
                "status": "insufficient_evidence",
                "qa_mode": qa_mode,
                "answer_vi": "Không có hình ảnh hợp lệ để trả lời câu hỏi này.",
                "citations": [],
                "schema_valid": True,
                "validation_error": None,
                "semantic_claim_support_status": "unannotated_not_evaluated",
                "model_version": model_version,
                "adapter_sha256": adapter_sha,
                "latency_ms": 0.0,
            }

        resp = runtime.answer_qa(
            question_vi=question_vi,
            images=images,
            evidence=evidence,
            qa_mode=qa_mode,
            # Production API never fabricates ground-truth relevance from supplied evidence IDs.
            annotated_relevant_sources=None,
        )
        out_status = resp.status
        out_answer = resp.answer_vi
        validation_error = resp.validation_error
        schema_valid = resp.validation_error is None
        citations: list[dict[str, Any]] = []

        if resp.status == "answered":
            # Strictly keep only citations actually referenced by the model AND present in supplied evidence.
            seen_cites: set[str] = set()
            for cid in resp.cited_evidence_ids:
                if cid in citation_meta and cid not in seen_cites:
                    citations.append({"evidence_id": cid, **citation_meta[cid]})
                    seen_cites.add(cid)
            if not citations:
                out_status = "invalid_output"
                out_answer = ""
                schema_valid = False
                validation_error = validation_error or "missing_valid_citations"

        return {
            "request_id": request_id,
            "status": out_status,
            "qa_mode": qa_mode,
            "answer_vi": out_answer,
            "citations": citations,
            "schema_valid": schema_valid,
            "validation_error": validation_error,
            "semantic_claim_support_status": "unannotated_not_evaluated",
            "model_version": model_version,
            "adapter_sha256": adapter_sha,
            "latency_ms": round(resp.latency_ms, 2),
        }
