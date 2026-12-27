"""Readiness, metadata reporting, and selective-gate helpers for AIRuntime."""

from __future__ import annotations

import time
from typing import Any

from src.vietmedia.qa import (
    VisionGridSpec,
    build_answer_verification_prompt,
    build_selective_signal,
    build_sufficiency_prompt,
    parse_sufficiency_label,
    parse_verification_label,
)
from src.vietmedia.serving.scheduler import RequestCostSpec


def build_qa_cost_spec(
    qa_adapter: Any,
    *,
    task_kind: str,
    prompt: str,
    images: list[Any],
    crop_count: int = 0,
    max_new_tokens: int,
    total_pixel_budget: int | None = None,
    allocation_weights: list[float] | None = None,
) -> RequestCostSpec:
    """Build scheduler cost features from exact processor/tokenizer counts when loaded."""
    if qa_adapter is not None and images:
        tok_info = qa_adapter.estimate_request_tokens(
            prompt, images, total_pixel_budget=total_pixel_budget, allocation_weights=allocation_weights
        )
        return RequestCostSpec(
            task_kind=task_kind,
            num_images=len(images),
            crop_count=crop_count,
            input_text_tokens=int(tok_info["text_tokens"]),
            visual_tokens=int(tok_info["visual_tokens"]),
            total_pixels=int(tok_info["total_pixels"]),
            max_new_tokens=max_new_tokens,
        )
    grid = VisionGridSpec()
    est_vis = sum(grid.estimate_tokens(im.size[0], im.size[1]) for im in images if hasattr(im, "size"))
    tot_px = sum(im.size[0] * im.size[1] for im in images if hasattr(im, "size"))
    return RequestCostSpec(
        task_kind=task_kind,
        num_images=len(images),
        crop_count=crop_count,
        input_text_tokens=max(1, len(prompt.split()) * 2),
        visual_tokens=est_vis,
        total_pixels=tot_px,
        max_new_tokens=max_new_tokens,
    )


def _resolve_verify_labels(
    runtime: Any,
    *,
    variant: str,
    question_vi: str,
    candidate_answer: str,
    images: list[Any],
    ocr_snippets: list[str],
    precomputed_labels: tuple[str, str] | None,
) -> tuple[str, str, float, float]:
    if precomputed_labels is not None:
        return precomputed_labels[0], precomputed_labels[1], 0.0, 0.0
    if variant != "a2_fast" and images:
        res: tuple[str, str, float, float] = runtime.verify_evidence_labels(
            question_vi=question_vi, candidate_answer=candidate_answer, images=images, ocr_snippets=ocr_snippets
        )
        return res
    return "unknown", "unknown", 0.0, 0.0


def _score_and_format_selective(
    runtime: Any, signal: dict[str, Any], variant: str, lat_s: float, lat_v: float
) -> dict[str, Any]:
    should_ans, prob = runtime.selective_policy.should_answer(signal)
    return {
        "enabled": True,
        "variant": variant,
        "should_answer": should_ans,
        "score": prob,
        "threshold": runtime.selective_policy.threshold,
        "verify_latency_ms": round(float(lat_s) + float(lat_v), 2),
        "signal": signal,
    }


def evaluate_selective_decision(
    runtime: Any,
    *,
    question_vi: str,
    candidate_answer: str,
    images: list[Any],
    ocr_snippets: list[str],
    retrieval_signals: dict[str, Any],
    mean_logprob: float | None = None,
    precomputed_labels: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Run versioned selective answering gate reusing loaded Qwen3-VL base weights."""
    if runtime.selective_policy is None:
        return {"enabled": False, "should_answer": True, "score": 1.0, "threshold": 0.0, "verify_latency_ms": 0.0}
    variant = runtime.runtime_policy.selective.variant if runtime.runtime_policy is not None else "a2_full"
    suff_lbl, ver_lbl, lat_s, lat_v = _resolve_verify_labels(
        runtime,
        variant=variant,
        question_vi=question_vi,
        candidate_answer=candidate_answer,
        images=images,
        ocr_snippets=ocr_snippets,
        precomputed_labels=precomputed_labels,
    )
    signal = build_selective_signal(
        question_vi=question_vi,
        ocr_snippets=ocr_snippets,
        retrieval_signals=retrieval_signals,
        source_count=len(images),
        mean_logprob=mean_logprob,
        sufficiency_label=suff_lbl,
        verification_label=ver_lbl,
    )
    return _score_and_format_selective(runtime, signal, variant, lat_s, lat_v)


def run_verify_evidence_labels(
    runtime: Any,
    *,
    question_vi: str,
    candidate_answer: str,
    images: list[Any],
    ocr_snippets: list[str],
) -> tuple[str, str, float, float]:
    """Run canonical base-model sufficiency + verification checks reusing loaded Qwen3-VL."""
    if not images:
        return "unknown", "unknown", 0.0, 0.0
    raw_s, lat_s, _ = runtime.generate_auxiliary_text(
        prompt=build_sufficiency_prompt(question_vi, ocr_snippets),
        images=images,
        max_new_tokens=8,
        use_adapter=False,
        total_pixel_budget=800_000,
    )
    raw_v, lat_v, _ = runtime.generate_auxiliary_text(
        prompt=build_answer_verification_prompt(question_vi, candidate_answer),
        images=images,
        max_new_tokens=8,
        use_adapter=False,
        total_pixel_budget=800_000,
    )
    return parse_sufficiency_label(raw_s), parse_verification_label(raw_v), float(lat_s), float(lat_v)


def _adapter_state(runtime: Any) -> dict[str, Any]:
    ret_obj, qa_obj = runtime._retrieval, runtime._qa
    eff_ret = runtime.effective_retrieval_config.adapter.sha256 if runtime.effective_retrieval_config.adapter else None
    eff_qa = runtime.effective_qa_config.adapter.sha256 if runtime.effective_qa_config.adapter else None
    return {
        "runtime_policy_id": runtime.runtime_policy.policy_id if runtime.runtime_policy else None,
        "runtime_policy_checksum": runtime.runtime_policy.checksum() if runtime.runtime_policy else None,
        "effective_retrieval_adapter_sha256": eff_ret,
        "loaded_retrieval_adapter_sha256": ret_obj.loaded_adapter_sha256 if ret_obj is not None else None,
        "retrieval_adapter_active": bool(ret_obj.adapter_active) if ret_obj is not None else False,
        "effective_qa_adapter_sha256": eff_qa,
        "loaded_qa_adapter_sha256": qa_obj.loaded_adapter_sha256 if qa_obj is not None else None,
        "qa_adapter_active": bool(qa_obj.adapter_active) if qa_obj is not None else False,
        "retrieval_loaded": ret_obj is not None,
        "qa_loaded": qa_obj is not None,
    }


def build_runtime_metadata(runtime: Any) -> dict[str, Any]:
    state = _adapter_state(runtime)
    base_ret = runtime.lock_spec.retrieval.adapter.sha256 if runtime.lock_spec.retrieval.adapter else None
    base_qa = runtime.lock_spec.qa.adapter.sha256 if runtime.lock_spec.qa.adapter else None
    return {
        "release_id": runtime.release_id,
        "release_status": runtime.lock_spec.status,
        "config_hash": runtime.lock_spec.config_hash(),
        "active_generation": runtime.active_generation,
        "effective_patch_multiple": runtime.effective_qa_config.patch_multiple,
        "selective_enabled": runtime.selective_policy is not None,
        "retrieval_model_id": runtime.effective_retrieval_config.model_id,
        "retrieval_model_revision": runtime.effective_retrieval_config.model_revision,
        "base_retrieval_adapter_sha256": base_ret,
        "retrieval_adapter_sha256": state["effective_retrieval_adapter_sha256"],
        "qa_model_id": runtime.effective_qa_config.model_id,
        "qa_model_revision": runtime.effective_qa_config.model_revision,
        "base_qa_adapter_sha256": base_qa,
        "qa_adapter_sha256": state["effective_qa_adapter_sha256"],
        "embedding_dim": runtime.embedding_dim,
        "cost_model": runtime._scheduler.cost_model.snapshot(),
        **state,
        **runtime.queue_stats(),
        "uptime_ts": round(time.time(), 2),
    }


def build_readiness_state(runtime: Any) -> tuple[bool, dict[str, Any]]:
    stats = runtime.queue_stats()
    saturated = stats["inflight"] + stats["queued"] >= stats["max_concurrency"] + stats["max_queue"]
    if not runtime.settings.ai_enable_local_load:
        return False, {"status": "local_load_disabled", "release_id": runtime.release_id, **stats}
    if runtime._shutdown:
        return False, {"status": "shutting_down", "release_id": runtime.release_id, **stats}
    if stats.get("fail_closed"):
        return False, {"status": "fail_closed", "release_id": runtime.release_id, **stats}
    if saturated:
        return False, {"status": "queue_saturated", "release_id": runtime.release_id, **stats}
    return True, {
        "status": "ok",
        "mode": "local_single_process",
        "release_id": runtime.release_id,
        "release_status": runtime.lock_spec.status,
        "active_generation": runtime.active_generation,
        **_adapter_state(runtime),
        **stats,
    }
