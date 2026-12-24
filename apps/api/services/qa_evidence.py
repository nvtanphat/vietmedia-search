"""Evidence loading, citation filtering, and latency payload builders for QA service."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from apps.api.db import Artifact, Asset, AssetVersion, Segment
from apps.api.storage import ObjectStore
from src.vietmedia.grounding import EvidenceItem
from src.vietmedia.retrieval import sample_uniform_frames

UNANNOTATED_STATUS = "unannotated_not_evaluated"


@dataclass
class QATimings:
    """Per-stage wall-clock latency accumulator for grounded QA responses."""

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


def build_qa_payload(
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
    timings: QATimings,
) -> dict[str, Any]:
    """Serialize a grounded QA response dictionary matching the API schema."""
    total_ms, breakdown = timings.as_breakdown()
    return {
        "request_id": request_id,
        "status": out_status,
        "qa_mode": qa_mode,
        "answer_vi": answer_vi,
        "citations": citations,
        "schema_valid": schema_valid,
        "validation_error": validation_error,
        "semantic_claim_support_status": UNANNOTATED_STATUS,
        "model_version": model_version,
        "adapter_sha256": adapter_sha256,
        "latency_ms": total_ms,
        "latency_breakdown_ms": breakdown,
    }


def _load_single_evidence_asset(
    db: Session, store: ObjectStore, asset: Asset, generation: str, idx: int, tmp_dir: Path
) -> tuple[Any, EvidenceItem, dict[str, Any]] | None:
    from PIL import Image

    ver = db.scalar(
        select(AssetVersion).where(AssetVersion.asset_id == asset.id).order_by(AssetVersion.created_at.desc())
    )
    if ver is None:
        return None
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
                Artifact.segment_id == seg.id, Artifact.modality == "ocr", Artifact.text_content.is_not(None)
            )
        )
        if seg is not None
        else None
    )
    ev_id = f"ev_{idx}"
    ev = EvidenceItem(evidence_id=ev_id, source_image_id=asset.id, media_type=asset.kind, ocr_text=ocr_text)
    meta = {
        "asset_id": asset.id,
        "filename": asset.filename,
        "kind": asset.kind,
        "segment_id": seg.id if seg else None,
        "start_ms": seg.start_ms if seg else None,
        "end_ms": seg.end_ms if seg else None,
    }
    return pil_img, ev, meta


def load_evidence_items(
    db: Session, store: ObjectStore, assets: list[Asset], generation: str, tmp_dir: Path
) -> tuple[list[Any], list[EvidenceItem], dict[str, dict[str, Any]]]:
    """Download media bytes, extract PIL frames/images, and attach cached OCR text."""
    images: list[Any] = []
    evidence: list[EvidenceItem] = []
    citation_meta: dict[str, dict[str, Any]] = {}
    for idx, asset in enumerate(assets):
        loaded = _load_single_evidence_asset(db, store, asset, generation, idx, tmp_dir)
        if loaded is None:
            continue
        pil_img, ev, meta = loaded
        images.append(pil_img)
        evidence.append(ev)
        citation_meta[ev.evidence_id] = meta
    return images, evidence, citation_meta


def filter_valid_citations(cited_ids: list[str], citation_meta: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only citations actually referenced by model output AND present in supplied evidence."""
    citations: list[dict[str, Any]] = []
    seen: set[str] = set()
    for cid in cited_ids:
        if cid in citation_meta and cid not in seen:
            citations.append({"evidence_id": cid, **citation_meta[cid]})
            seen.add(cid)
    return citations


def resolve_qa_policy_and_model(
    runtime: Any, top_k: int | None, ret_cfg_cls: Any, sel_cfg_cls: Any
) -> tuple[Any, Any, int, str, str | None]:
    """Resolve QA retrieval/selective policy configs and model version identifiers."""
    rp = runtime.runtime_policy
    ret_cfg = rp.retrieval if rp is not None else ret_cfg_cls(mode="hybrid", selection_policy="fixed_top_k")
    sel_cfg = rp.selective if rp is not None else sel_cfg_cls()
    eff_top_k = max(1, min(int(top_k if top_k is not None else ret_cfg.top_k), 4))
    eff_qa = runtime.effective_qa_config
    model_version = f"{eff_qa.model_id}@{eff_qa.model_revision[:8]}"
    adapter_sha = eff_qa.adapter.sha256 if eff_qa.adapter else None
    return ret_cfg, sel_cfg, eff_top_k, model_version, adapter_sha


def apply_selective_gate(
    runtime: Any,
    question_vi: str,
    resp: Any,
    images: list[Any],
    evidence: list[Any],
    retrieval_signals: dict[str, float],
    timings: QATimings,
    low_conf_msg: str,
) -> tuple[str, str]:
    """Run selective answering gate if enabled and return final (status, answer)."""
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
        return "insufficient_evidence", low_conf_msg
    return resp.status, resp.answer_vi


def build_insufficient_qa_payload(
    request_id: str, qa_mode: str, answer_vi: str, model_version: str, adapter_sha: str | None, timings: QATimings
) -> dict[str, Any]:
    """Build canonical insufficient-evidence response payload."""
    return build_qa_payload(
        request_id=request_id,
        out_status="insufficient_evidence",
        qa_mode=qa_mode,
        answer_vi=answer_vi,
        citations=[],
        schema_valid=True,
        validation_error=None,
        model_version=model_version,
        adapter_sha256=adapter_sha,
        timings=timings,
    )


def finalize_qa_payload(
    request_id: str,
    qa_mode: str,
    resp: Any,
    citation_meta: dict[str, dict[str, Any]],
    out_status: str,
    out_answer: str,
    model_version: str,
    adapter_sha: str | None,
    timings: QATimings,
) -> dict[str, Any]:
    """Validate citations on answered output and build final QA response payload."""
    val_err = resp.validation_error
    citations = filter_valid_citations(resp.cited_evidence_ids, citation_meta) if out_status == "answered" else []
    schema_valid = val_err is None
    if out_status == "answered" and not citations:
        out_status, out_answer, schema_valid, val_err = (
            "invalid_output",
            "",
            False,
            val_err or "missing_valid_citations",
        )
    return build_qa_payload(
        request_id=request_id,
        out_status=out_status,
        qa_mode=qa_mode,
        answer_vi=out_answer,
        citations=citations,
        schema_valid=schema_valid,
        validation_error=val_err,
        model_version=model_version,
        adapter_sha256=adapter_sha,
        timings=timings,
    )
