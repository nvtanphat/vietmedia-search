"""Bounded inference dispatch and timing helpers for AIRuntime."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any, TypeVar

from src.vietmedia.qa import (
    QAResponse,
    build_direct_multimodal_prompt,
    build_grounded_qa_prompt,
    wrap_direct_answer_as_grounded_response,
)
from src.vietmedia.serving.scheduler import DeadlineScheduler, InferenceQueueFullError, InferenceTimeoutError
from src.vietmedia.serving.verification import build_qa_cost_spec


def default_timing() -> dict[str, Any]:
    """Return neutral timing record when no runtime call has executed on this thread."""
    return {
        "lane": "none",
        "outcome": "none",
        "queue_wait_ms": 0.0,
        "exec_ms": 0.0,
        "total_ms": 0.0,
        "slo_met": False,
    }


def rejected_timing(lane: str, outcome: str, total_ms: float) -> dict[str, Any]:
    """Build normalized timing record for rejected or timed-out runtime calls."""
    return {
        "lane": lane,
        "outcome": outcome,
        "queue_wait_ms": 0.0,
        "exec_ms": 0.0,
        "total_ms": round(total_ms, 2),
        "slo_met": False,
    }


def hit_timing(lane: str, outcome: str) -> dict[str, Any]:
    """Build zero-latency timing record for cache hits or empty-evidence refusals."""
    return {
        "lane": lane,
        "outcome": outcome,
        "queue_wait_ms": 0.0,
        "exec_ms": 0.0,
        "total_ms": 0.0,
        "slo_met": True,
    }


T = TypeVar("T")


def run_bounded(
    runtime: Any,
    fn: Callable[[], T],
    timeout_s: float | None = None,
    *,
    lane: str = "qa",
    cost_spec: Any = None,
    cancel_event: Any = None,
    offered_at: float | None = None,
) -> T:
    """Execute a callable on the runtime's bounded scheduler and record thread-local timing."""
    budget = timeout_s if timeout_s is not None else runtime.scheduler_config.inference_timeout_s
    runtime._scheduler.max_queue = runtime._max_queue
    runtime._tls.last_timing = None
    t0 = offered_at if offered_at is not None else time.monotonic()
    try:
        res, timing = runtime._scheduler.submit(
            lambda _ev: fn(),
            lane=lane,
            cost_spec=cost_spec,
            timeout_s=budget,
            cancel_event=cancel_event,
            offered_at=offered_at,
        )
        runtime._tls.last_timing = timing
        typed_res: T = res
        return typed_res
    except (InferenceQueueFullError, InferenceTimeoutError) as exc:
        outcome = f"rejected_{exc.reason}" if isinstance(exc, InferenceQueueFullError) else "timeout"
        runtime._tls.last_timing = rejected_timing(lane, outcome, (time.monotonic() - t0) * 1000.0)
        raise


def _run_qa_call(
    runtime: Any, fn: Any, spec: Any, ev: threading.Event, timeout_s: float | None, offered_at: float | None
) -> Any:
    return runtime._run_bounded(
        fn, timeout_s=timeout_s, lane="qa", cost_spec=spec, cancel_event=ev, offered_at=offered_at
    )


def _resolve_qa_prompt_text(
    qa_cfg: Any,
    question_vi: str,
    evidence: list[Any],
    *,
    include_evidence_context: bool = False,
    has_images: bool = True,
) -> str:
    if qa_cfg.response_strategy == "option_c_direct_wrapper":
        return str(
            build_direct_multimodal_prompt(
                question_vi,
                evidence,
                include_evidence_context=include_evidence_context,
                has_images=has_images,
            )
        )
    return str(build_grounded_qa_prompt(question_vi, evidence, prompt_version=qa_cfg.prompt_version))


def _prepare_qa_dispatch(
    runtime: Any,
    question_vi: str,
    images: list[Any],
    evidence: list[Any],
    ev: threading.Event,
    opts: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    qa_cfg = runtime.effective_qa_config
    inc_ctx = bool(opts.get("include_evidence_context", False))
    prompt = _resolve_qa_prompt_text(
        qa_cfg, question_vi, evidence, include_evidence_context=inc_ctx or (not images), has_images=bool(images)
    )
    spec = build_qa_cost_spec(
        runtime._qa,
        task_kind="qa_multi" if len(images) > 1 else "qa_single",
        prompt=prompt,
        images=images,
        crop_count=sum(e.media_type == "image_region" for e in evidence),
        max_new_tokens=qa_cfg.max_new_tokens,
        total_pixel_budget=opts.get("total_pixel_budget"),
        allocation_weights=opts.get("allocation_weights"),
    )
    call_kw = {"question_vi": question_vi, "images": images, "evidence": evidence, "cancel_event": ev, **opts}
    return spec, call_kw


def dispatch_answer_qa(
    runtime: Any,
    *,
    question_vi: str,
    images: list[Any],
    evidence: list[Any],
    qa_mode: str,
    annotated_relevant_sources: set[str] | None,
    timeout_s: float | None,
    offered_at: float | None,
    **opts: Any,
) -> QAResponse:
    """Estimate token cost and run bounded Qwen3-VL grounded QA inference (visual or audio-only)."""
    has_text_ev = any(
        bool((e.ocr_text or "").strip() or (e.asr_text or "").strip() or e.audio_events) for e in evidence
    )
    if not evidence or (not images and not has_text_ev):
        runtime._tls.last_timing = hit_timing("qa", "insufficient_evidence")
        return wrap_direct_answer_as_grounded_response(
            "", [], qa_mode=qa_mode, latency_ms=0.0, annotated_relevant_sources=annotated_relevant_sources
        )
    ev = threading.Event()
    payload_opts = {"qa_mode": qa_mode, "annotated_relevant_sources": annotated_relevant_sources, **opts}
    spec, call_kw = _prepare_qa_dispatch(runtime, question_vi, images, evidence, ev, payload_opts)
    resp: QAResponse = _run_qa_call(
        runtime, lambda: runtime.qa_adapter().answer(**call_kw), spec, ev, timeout_s, offered_at
    )
    return resp


def dispatch_auxiliary_text(
    runtime: Any,
    *,
    prompt: str,
    images: list[Any],
    max_new_tokens: int = 16,
    use_adapter: bool = False,
    total_pixel_budget: int | None = None,
    allocation_weights: list[float] | None = None,
    return_logprobs: bool = False,
    timeout_s: float | None = None,
    offered_at: float | None = None,
) -> tuple[str, float, dict[str, Any]]:
    """Estimate token cost and run bounded auxiliary text generation (e.g., verification)."""
    ev = threading.Event()
    kind = "qa_multi" if (use_adapter and len(images) > 1) else ("qa_single" if use_adapter else "qa_verify")
    spec = build_qa_cost_spec(
        runtime._qa,
        task_kind=kind,
        prompt=prompt,
        images=images,
        max_new_tokens=max_new_tokens,
        total_pixel_budget=total_pixel_budget,
        allocation_weights=allocation_weights,
    )
    call_kw = dict(
        prompt=prompt,
        images=images,
        max_new_tokens=max_new_tokens,
        use_adapter=use_adapter,
        cancel_event=ev,
        total_pixel_budget=total_pixel_budget,
        allocation_weights=allocation_weights,
        return_logprobs=return_logprobs,
    )
    res: tuple[str, float, dict[str, Any]] = _run_qa_call(
        runtime, lambda: runtime.qa_adapter().generate_text(**call_kw), spec, ev, timeout_s, offered_at
    )
    return res


def build_runtime_scheduler(scheduler_config: Any) -> DeadlineScheduler:
    """Create the bounded single-GPU DeadlineScheduler from resolved SchedulerPolicyConfig."""
    return DeadlineScheduler(
        policy=scheduler_config.policy,
        max_concurrency=max(1, scheduler_config.max_concurrency),
        max_queue=max(0, scheduler_config.max_queue),
        anti_starvation_max_retrieval=scheduler_config.anti_starvation_max_retrieval,
        enable_cooperative_cancel=True,
    )
