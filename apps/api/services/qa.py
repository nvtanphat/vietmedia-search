"""Grounded Visual QA service reusing Qwen3VLAdapter and strict no-fabrication citation rules."""

from __future__ import annotations

import tempfile
import time
import uuid
from dataclasses import dataclass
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
from src.vietmedia.serving.runtime import RuntimeProtocol

_UNANNOTATED_STATUS = "unannotated_not_evaluated"
_MSG_NO_MEDIA = "Không tìm thấy tài nguyên media phù hợp trong không gian làm việc để trả lời câu hỏi này."
_MSG_NO_VALID_IMAGES = "Không có hình ảnh hợp lệ để trả lời câu hỏi này."
_MSG_LOW_CONFIDENCE = "Không đủ bằng chứng đáng tin cậy trong tài nguyên đã truy xuất để trả lời câu hỏi này."


@dataclass
class _QATimings:
    started_at: float
    retrieval_ms: float = 0.0
    media_load_ms: float = 0.0
    qa_inference_ms: float = 0.0
    selective_verify_ms: float = 0.0

    def as_breakdown(self) -> tuple[float, dict[str, float]]:
        wall_ms = (time.perf_counter() - self.started_at) * 1000.0
        summed = self.retrieval_ms + self.media_load_ms + self.qa_inference_ms + self.selective_verify_ms
        total_ms = round(max(wall_ms, summed), 2)
        return total_ms, {
            "retrieval_ms": round(self.retrieval_ms, 2),
            "media_load_ms": round(self.media_load_ms, 2),
            "qa_inference_ms": round(self.qa_inference_ms, 2),
            "selective_verify_ms": round(self.selective_verify_ms, 2),
            "total_ms": total_ms,
        }


def _build_qa_payload(
    *,
    request_id: str,
    out_status: str,
    qa_mode: str,
    answer_vi: str,
    citations: list[dict[str, Any]],
    schema_valid: bool,
    validation_error: str | None,
    model_version: str,
    adapter_sha256: str | None,
    timings: _QATimings,
) -> dict[str, Any]:
    total_ms, breakdown = timings.as_breakdown()
    return {
        "request_id": request_id,
        "status": out_status,
        "qa_mode": qa_mode,
        "answer_vi": answer_vi,
        "citations": citations,
        "schema_valid": schema_valid,
        "validation_error": validation_error,
        "semantic_claim_support_status": _UNANNOTATED_STATUS,
        "model_version": model_version,
        "adapter_sha256": adapter_sha256,
        "latency_ms": total_ms,
        "latency_breakdown_ms": breakdown,
    }


def _resolve_explicit_assets(db: Session, workspace_id: str, asset_ids: list[str]) -> list[Asset]:
    assets: list[Asset] = []
    seen: set[str] = set()
    for aid in asset_ids[:4]:
        if aid in seen:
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
        assets.append(asset)
        seen.add(aid)
    return assets


def _retrieve_workspace_assets(
    db: Session,
    store: ObjectStore,
    qdrant: QdrantStore,
    runtime: RuntimeProtocol,
    *,
    workspace_id: str,
    question_vi: str,
    ret_cfg: dict[str, Any],
    eff_top_k: int,
    need_selective_cfg: bool,
) -> tuple[list[Asset], dict[str, float]]:
    eff_mode = str(ret_cfg.get("mode", "hybrid"))
    sel_policy_name = str(ret_cfg.get("selection_policy", "fixed_top_k"))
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
    signals = {k: float(v) for k, v in (search_res.get("retrieval_signals") or {}).items()}
    if need_selective_cfg and eff_mode == "bm25":
        vis_sig = compute_visual_retrieval_signals(
            db, qdrant, runtime, workspace_id=workspace_id, query_vi=question_vi, limit=10
        )
        signals["top1_visual"] = float(vis_sig["top1_visual"])
        signals["visual_margin"] = float(vis_sig["visual_margin"])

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
    return resolved, signals


def _load_evidence_items(
    db: Session,
    store: ObjectStore,
    assets: list[Asset],
    generation: str,
    tmp_dir: Path,
) -> tuple[list[Any], list[EvidenceItem], dict[str, dict[str, Any]]]:
    from PIL import Image

    images: list[Any] = []
    evidence: list[EvidenceItem] = []
    citation_meta: dict[str, dict[str, Any]] = {}
    for idx, asset in enumerate(assets):
        ver = db.scalar(
            select(AssetVersion).where(AssetVersion.asset_id == asset.id).order_by(AssetVersion.created_at.desc())
        )
        if ver is None:
            continue
        local_path = tmp_dir / f"ev_{idx}{Path(ver.blob_key).suffix or '.jpg'}"
        store.download_to_file(ver.blob_key, local_path)
        pil_img = (
            sample_uniform_frames(local_path, num_frames=1)[0]
            if asset.kind == "video"
            else Image.open(local_path).convert("RGB")
        )
        seg = db.scalar(select(Segment).where(Segment.asset_version_id == ver.id, Segment.generation == generation))
        ocr_text = (
            db.scalar(
                select(Artifact.text_content).where(
                    Artifact.segment_id == seg.id,
                    Artifact.modality == "ocr",
                    Artifact.text_content.is_not(None),
                )
            )
            if seg is not None
            else None
        )
        ev_id = f"ev_{idx}"
        images.append(pil_img)
        evidence.append(
            EvidenceItem(evidence_id=ev_id, source_image_id=asset.id, media_type=asset.kind, ocr_text=ocr_text)
        )
        citation_meta[ev_id] = {
            "asset_id": asset.id,
            "filename": asset.filename,
            "kind": asset.kind,
            "segment_id": seg.id if seg else None,
            "start_ms": seg.start_ms if seg else None,
            "end_ms": seg.end_ms if seg else None,
        }
    return images, evidence, citation_meta


def _filter_valid_citations(cited_ids: list[str], citation_meta: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only citations actually referenced by model output AND present in supplied evidence."""
    citations: list[dict[str, Any]] = []
    seen: set[str] = set()
    for cid in cited_ids:
        if cid in citation_meta and cid not in seen:
            citations.append({"evidence_id": cid, **citation_meta[cid]})
            seen.add(cid)
    return citations


def execute_grounded_qa(
    db: Session,
    store: ObjectStore,
    qdrant: QdrantStore,
    runtime: RuntimeProtocol,
    *,
    workspace_id: str,
    question_vi: str,
    asset_ids: list[str] | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Answer a Vietnamese visual question strictly from ACL-verified workspace media."""
    timings = _QATimings(started_at=time.perf_counter())
    request_id = str(uuid.uuid4())
    rp = runtime.runtime_policy
    ret_cfg: dict[str, Any] = (rp.retrieval if rp is not None else {}) or {}
    sel_cfg: dict[str, Any] = (rp.selective if rp is not None else {}) or {}
    eff_top_k = max(1, min(int(top_k if top_k is not None else ret_cfg.get("top_k", 3)), 4))
    need_selective_cfg = bool(sel_cfg.get("enabled"))
    eff_qa = runtime.effective_qa_config
    model_version = f"{eff_qa.model_id}@{eff_qa.model_revision[:8]}"
    adapter_sha = eff_qa.adapter.sha256 if eff_qa.adapter else None

    retrieval_signals: dict[str, float] = {}
    if asset_ids:
        resolved_assets = _resolve_explicit_assets(db, workspace_id, asset_ids)
        qa_mode = "QA-S"
    else:
        t_ret0 = time.perf_counter()
        resolved_assets, retrieval_signals = _retrieve_workspace_assets(
            db,
            store,
            qdrant,
            runtime,
            workspace_id=workspace_id,
            question_vi=question_vi,
            ret_cfg=ret_cfg,
            eff_top_k=eff_top_k,
            need_selective_cfg=need_selective_cfg,
        )
        timings.retrieval_ms = (time.perf_counter() - t_ret0) * 1000.0
        qa_mode = "QA-C0"

    if not resolved_assets:
        return _build_qa_payload(
            request_id=request_id,
            out_status="insufficient_evidence",
            qa_mode=qa_mode,
            answer_vi=_MSG_NO_MEDIA,
            citations=[],
            schema_valid=True,
            validation_error=None,
            model_version=model_version,
            adapter_sha256=adapter_sha,
            timings=timings,
        )

    need_selective = need_selective_cfg and qa_mode == "QA-C0"
    with tempfile.TemporaryDirectory(prefix="vms_qa_") as td:
        t_media0 = time.perf_counter()
        images, evidence, citation_meta = _load_evidence_items(
            db, store, resolved_assets, runtime.active_generation, Path(td)
        )
        timings.media_load_ms = (time.perf_counter() - t_media0) * 1000.0
        if not images:
            return _build_qa_payload(
                request_id=request_id,
                out_status="insufficient_evidence",
                qa_mode=qa_mode,
                answer_vi=_MSG_NO_VALID_IMAGES,
                citations=[],
                schema_valid=True,
                validation_error=None,
                model_version=model_version,
                adapter_sha256=adapter_sha,
                timings=timings,
            )

        t_qa0 = time.perf_counter()
        resp = runtime.answer_qa(
            question_vi=question_vi,
            images=images,
            evidence=evidence,
            qa_mode=qa_mode,
            annotated_relevant_sources=None,
            return_logprobs=need_selective,
        )
        timings.qa_inference_ms = max((time.perf_counter() - t_qa0) * 1000.0, float(resp.latency_ms or 0.0))

        out_status = resp.status
        out_answer = resp.answer_vi
        validation_error = resp.validation_error
        schema_valid = validation_error is None
        citations: list[dict[str, Any]] = []

        if resp.status == "answered" and need_selective:
            t_ver0 = time.perf_counter()
            sel_res = runtime.evaluate_selective_gate(
                question_vi=question_vi,
                candidate_answer=resp.answer_vi,
                images=images,
                ocr_snippets=[e.ocr_text or "" for e in evidence],
                retrieval_signals=retrieval_signals,
                mean_logprob=resp.mean_logprob,
            )
            timings.selective_verify_ms = max(
                (time.perf_counter() - t_ver0) * 1000.0, float(sel_res.get("verify_latency_ms") or 0.0)
            )
            if sel_res.get("enabled") and not sel_res.get("should_answer", True):
                out_status = "insufficient_evidence"
                out_answer = _MSG_LOW_CONFIDENCE

        if out_status == "answered":
            citations = _filter_valid_citations(resp.cited_evidence_ids, citation_meta)
            if not citations:
                out_status = "invalid_output"
                out_answer = ""
                schema_valid = False
                validation_error = validation_error or "missing_valid_citations"

        return _build_qa_payload(
            request_id=request_id,
            out_status=out_status,
            qa_mode=qa_mode,
            answer_vi=out_answer,
            citations=citations,
            schema_valid=schema_valid,
            validation_error=validation_error,
            model_version=model_version,
            adapter_sha256=adapter_sha,
            timings=timings,
        )
