"""Grounded Visual QA service reusing Qwen3VLAdapter and strict no-fabrication citation rules."""
from __future__ import annotations

import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import Artifact, Asset, AssetVersion, Segment
from apps.api.services.search import compute_visual_retrieval_signals, execute_search
from apps.api.storage import ObjectStore, QdrantStore
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.qa import select_evidence_adaptive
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
    top_k: int | None = None,
) -> dict[str, Any]:
    """Answer a Vietnamese visual question strictly from ACL-verified workspace media.

    Uses the versioned RuntimePolicy retrieval strategy, top_k, and selective answering gate
    (identical policy to offline validation). NEVER fabricates citations.
    """
    t_req0 = time.perf_counter()
    request_id = str(uuid.uuid4())
    rp = getattr(runtime, "runtime_policy", None)
    ret_cfg = (rp.retrieval if rp is not None else {}) or {}
    sel_cfg = (rp.selective if rp is not None else {}) or {}
    eff_mode = str(ret_cfg.get("mode", "hybrid"))
    eff_top_k = max(1, min(int(top_k if top_k is not None else ret_cfg.get("top_k", 3)), 4))
    sel_policy_name = str(ret_cfg.get("selection_policy", "fixed_top_k"))
    retrieval_signals: dict[str, Any] = {}
    retrieval_ms = 0.0
    media_load_ms = 0.0
    qa_inference_ms = 0.0
    selective_verify_ms = 0.0

    need_selective_cfg = bool(sel_cfg.get("enabled")) and hasattr(runtime, "evaluate_selective_gate")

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
        t_ret0 = time.perf_counter()
        search_res = execute_search(
            db,
            store,
            qdrant,
            runtime,
            workspace_id=workspace_id,
            query_vi=question_vi,
            top_k=max(eff_top_k, 4),
            mode=eff_mode,
            lexical_only_ocr=True,
        )
        retrieval_signals = dict(search_res.get("retrieval_signals") or {})
        if need_selective_cfg and eff_mode == "bm25":
            vis_sig = compute_visual_retrieval_signals(
                db,
                qdrant,
                runtime,
                workspace_id=workspace_id,
                query_vi=question_vi,
                limit=10,
            )
            retrieval_signals["top1_visual"] = float(vis_sig["top1_visual"])
            retrieval_signals["visual_margin"] = float(vis_sig["visual_margin"])
        retrieval_ms = (time.perf_counter() - t_ret0) * 1000.0
        hits = list(search_res["results"])
        if sel_policy_name == "adaptive_score_ratio" and hits:
            sel = select_evidence_adaptive(
                [h["asset_id"] for h in hits],
                [float(h["ranking_score"]) for h in hits],
                query_vi=question_vi,
                min_images=int(ret_cfg.get("min_images", 1)),
                max_images=eff_top_k,
                score_ratio_threshold=float(ret_cfg.get("score_ratio_threshold", 0.85)),
            )
            chosen = set(sel["selected_ids"])
            hits = [h for h in hits if h["asset_id"] in chosen]
        else:
            hits = hits[:eff_top_k]
        for hit in hits:
            aid = hit["asset_id"]
            if aid in seen_ids:
                continue
            asset = db.get(Asset, aid)
            if asset is not None and asset.workspace_id == workspace_id and asset.deleted_at is None:
                resolved_assets.append(asset)
                seen_ids.add(aid)
        qa_mode = "QA-C0"

    need_selective = need_selective_cfg and qa_mode == "QA-C0"
    eff_qa = getattr(runtime, "effective_qa_config", runtime.lock_spec.qa)
    model_version = f"{eff_qa.model_id}@{eff_qa.model_revision[:8]}"
    adapter_sha = eff_qa.adapter.sha256 if eff_qa.adapter else None

    if not resolved_assets:
        wall_ms = (time.perf_counter() - t_req0) * 1000.0
        total_ms = round(max(wall_ms, retrieval_ms + media_load_ms + qa_inference_ms + selective_verify_ms), 2)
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
            "latency_ms": total_ms,
            "latency_breakdown_ms": {
                "retrieval_ms": round(retrieval_ms, 2),
                "media_load_ms": 0.0,
                "qa_inference_ms": 0.0,
                "selective_verify_ms": 0.0,
                "total_ms": total_ms,
            },
        }

    from PIL import Image

    with tempfile.TemporaryDirectory(prefix="vms_qa_") as td:
        tmp_dir = Path(td)
        t_media0 = time.perf_counter()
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
            ocr_text = None
            if seg is not None:
                ocr_art = db.scalar(
                    select(Artifact.text_content).where(
                        Artifact.segment_id == seg.id,
                        Artifact.modality == "ocr",
                        Artifact.text_content.is_not(None),
                    )
                )
                ocr_text = ocr_art
            images.append(pil_img)
            ev_id = f"ev_{idx}"
            evidence.append(EvidenceItem(evidence_id=ev_id, source_image_id=asset.id, media_type=asset.kind, ocr_text=ocr_text))
            citation_meta[ev_id] = {
                "asset_id": asset.id,
                "filename": asset.filename,
                "kind": asset.kind,
                "segment_id": seg.id if seg else None,
                "start_ms": seg.start_ms if seg else None,
                "end_ms": seg.end_ms if seg else None,
            }
        media_load_ms = (time.perf_counter() - t_media0) * 1000.0

        if not images:
            wall_ms = (time.perf_counter() - t_req0) * 1000.0
            total_ms = round(max(wall_ms, retrieval_ms + media_load_ms + qa_inference_ms + selective_verify_ms), 2)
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
                "latency_ms": total_ms,
                "latency_breakdown_ms": {
                    "retrieval_ms": round(retrieval_ms, 2),
                    "media_load_ms": round(media_load_ms, 2),
                    "qa_inference_ms": 0.0,
                    "selective_verify_ms": 0.0,
                    "total_ms": total_ms,
                },
            }

        t_qa0 = time.perf_counter()
        resp = runtime.answer_qa(
            question_vi=question_vi,
            images=images,
            evidence=evidence,
            qa_mode=qa_mode,
            # Production API never fabricates ground-truth relevance from supplied evidence IDs.
            annotated_relevant_sources=None,
            return_logprobs=need_selective,
        )
        qa_inference_ms = max((time.perf_counter() - t_qa0) * 1000.0, float(resp.latency_ms or 0.0))
        out_status = resp.status
        out_answer = resp.answer_vi
        validation_error = resp.validation_error
        schema_valid = resp.validation_error is None
        citations: list[dict[str, Any]] = []

        if resp.status == "answered" and need_selective:
            t_ver0 = time.perf_counter()
            sel_res = runtime.evaluate_selective_gate(
                question_vi=question_vi,
                candidate_answer=resp.answer_vi,
                images=images,
                ocr_snippets=[e.ocr_text or "" for e in evidence],
                retrieval_signals=retrieval_signals,
                mean_logprob=getattr(resp, "mean_logprob", None),
            )
            selective_verify_ms = max((time.perf_counter() - t_ver0) * 1000.0, float(sel_res.get("verify_latency_ms") or 0.0))
            if sel_res.get("enabled") and not sel_res.get("should_answer", True):
                out_status = "insufficient_evidence"
                out_answer = "Không đủ bằng chứng đáng tin cậy trong tài nguyên đã truy xuất để trả lời câu hỏi này."
                citations = []

        if out_status == "answered":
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

        wall_ms = (time.perf_counter() - t_req0) * 1000.0
        total_ms = round(max(wall_ms, retrieval_ms + media_load_ms + qa_inference_ms + selective_verify_ms), 2)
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
            "latency_ms": total_ms,
            "latency_breakdown_ms": {
                "retrieval_ms": round(retrieval_ms, 2),
                "media_load_ms": round(media_load_ms, 2),
                "qa_inference_ms": round(qa_inference_ms, 2),
                "selective_verify_ms": round(selective_verify_ms, 2),
                "total_ms": total_ms,
            },
        }
