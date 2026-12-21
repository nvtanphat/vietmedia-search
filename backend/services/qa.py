"""Grounded Visual QA service reusing Qwen3VLAdapter and Option C citation validation."""
from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.db import Asset, AssetVersion, Segment
from backend.services.ai_runtime import AIRuntime
from backend.services.search import execute_search
from backend.storage import ObjectStore, QdrantStore
from src.vietmedia.grounding.validation import EvidenceItem
from src.vietmedia.retrieval import sample_uniform_frames


def execute_grounded_qa(
    db: Session,
    store: ObjectStore,
    qdrant: QdrantStore,
    runtime: AIRuntime,
    *,
    workspace_id: str,
    question_vi: str,
    asset_ids: list[str] | None = None,
    top_k: int = 2,
) -> dict[str, Any]:
    """Answer a Vietnamese visual question strictly from ACL-verified workspace media."""
    request_id = str(uuid.uuid4())
    resolved_assets: list[Asset] = []
    if asset_ids:
        for aid in asset_ids[:4]:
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
            asset = db.get(Asset, hit["asset_id"])
            if asset is not None and asset.workspace_id == workspace_id and asset.deleted_at is None:
                resolved_assets.append(asset)
        qa_mode = "QA-C0"

    if not resolved_assets:
        return {
            "request_id": request_id,
            "status": "insufficient_evidence",
            "qa_mode": qa_mode,
            "answer_vi": "Không tìm thấy tài nguyên media phù hợp trong không gian làm việc để trả lời câu hỏi này.",
            "citations": [],
            "model_version": f"{runtime.lock_spec.qa.model_id}@{runtime.lock_spec.qa.model_revision[:8]}",
            "adapter_sha256": runtime.lock_spec.qa.adapter.sha256 if runtime.lock_spec.qa.adapter else None,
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
                "model_version": f"{runtime.lock_spec.qa.model_id}@{runtime.lock_spec.qa.model_revision[:8]}",
                "adapter_sha256": runtime.lock_spec.qa.adapter.sha256 if runtime.lock_spec.qa.adapter else None,
                "latency_ms": 0.0,
            }

        resp = runtime.answer_qa(
            question_vi=question_vi,
            images=images,
            evidence=evidence,
            qa_mode=qa_mode,
            annotated_relevant_sources={e.source_image_id for e in evidence},
        )
        if resp.status == "answered":
            cited_ids = [cid for cid in resp.cited_evidence_ids if cid in citation_meta]
            if not cited_ids:
                cited_ids = [ev.evidence_id for ev in evidence]
            citations = [{"evidence_id": cid, **citation_meta[cid]} for cid in cited_ids]
        else:
            citations = []
        return {
            "request_id": request_id,
            "status": resp.status,
            "qa_mode": qa_mode,
            "answer_vi": resp.answer_vi,
            "citations": citations,
            "schema_valid": resp.validation_error is None,
            "semantic_claim_support_status": "unannotated_not_evaluated",
            "model_version": f"{runtime.lock_spec.qa.model_id}@{runtime.lock_spec.qa.model_revision[:8]}",
            "adapter_sha256": runtime.lock_spec.qa.adapter.sha256 if runtime.lock_spec.qa.adapter else None,
            "latency_ms": round(resp.latency_ms, 2),
        }
