"""Verified lazy model loaders and timing builders for AIRuntime."""

from __future__ import annotations

from typing import Any

from src.vietmedia.qa import Qwen3VLAdapter
from src.vietmedia.retrieval import SiglipRetrievalEncoder
from src.vietmedia.serving.contracts import ServingConfigProtocol


def build_runtime_scheduler(settings: ServingConfigProtocol, runtime_policy: Any) -> Any:
    """Create the bounded single-GPU DeadlineScheduler from validated runtime policy."""
    from src.vietmedia.serving.scheduler import DeadlineScheduler

    default_policy = (runtime_policy.scheduler if runtime_policy else {}).get("policy", "cost_aware_deadline")
    return DeadlineScheduler(
        policy=settings.ai_scheduler_policy or default_policy,
        max_concurrency=max(1, settings.ai_gpu_concurrency),
        max_queue=max(0, settings.ai_queue_max_size),
        anti_starvation_max_retrieval=settings.ai_anti_starvation_max_retrieval,
        enable_cooperative_cancel=True,
    )


def init_selective_policy(runtime_policy: Any) -> Any:
    """Construct SelectiveAnswerPolicy from validated RuntimePolicy when enabled."""
    from src.vietmedia.qa import SelectiveAnswerPolicy

    if runtime_policy is None:
        return None
    sel_cfg = runtime_policy.selective or {}
    if not (sel_cfg.get("enabled") and sel_cfg.get("weights")):
        return None
    return SelectiveAnswerPolicy(
        weights={str(k): float(v) for k, v in sel_cfg["weights"].items()},
        bias=float(sel_cfg.get("bias", 0.0)),
        threshold=float(sel_cfg.get("threshold", 0.5)),
    )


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


def load_verified_retrieval(settings: ServingConfigProtocol, cfg: Any) -> SiglipRetrievalEncoder:
    """Load SigLIP-2 retrieval encoder and verify adapter activation + SHA-256."""
    if not settings.ai_enable_local_load:
        raise RuntimeError("Local AI model loading disabled (VMS_AI_ENABLE_LOCAL_LOAD=false)")
    enc = SiglipRetrievalEncoder(cfg, device=settings.ai_device)
    enc.load(base_dir=settings.release_base_dir)
    expected_sha = cfg.adapter.sha256 if cfg.adapter else None
    if expected_sha is not None and (not enc.adapter_active or enc.loaded_adapter_sha256 != expected_sha):
        enc.unload()
        raise RuntimeError(
            f"Retrieval adapter activation/SHA mismatch: expected={expected_sha}, "
            f"loaded={enc.loaded_adapter_sha256}, active={enc.adapter_active}"
        )
    return enc


def load_verified_qa(settings: ServingConfigProtocol, cfg: Any) -> Qwen3VLAdapter:
    """Load Qwen3-VL QA adapter and verify adapter activation + SHA-256."""
    if not settings.ai_enable_local_load:
        raise RuntimeError("Local AI model loading disabled (VMS_AI_ENABLE_LOCAL_LOAD=false)")
    ad = Qwen3VLAdapter(cfg)
    ad.load(base_dir=settings.release_base_dir)
    expected_sha = cfg.adapter.sha256 if cfg.adapter else None
    if cfg.mode == "qlora" and (not ad.adapter_active or ad.loaded_adapter_sha256 != expected_sha):
        ad.unload()
        raise RuntimeError(
            f"QA adapter activation/SHA mismatch: expected={expected_sha}, "
            f"loaded={ad.loaded_adapter_sha256}, active={ad.adapter_active}"
        )
    return ad


def run_bounded(
    runtime: Any,
    fn: Any,
    timeout_s: float | None = None,
    *,
    lane: str = "qa",
    cost_spec: Any = None,
    cancel_event: Any = None,
    offered_at: float | None = None,
) -> Any:
    """Execute a callable on the runtime's bounded scheduler and record thread-local timing."""
    import time

    from src.vietmedia.serving.scheduler import InferenceQueueFullError, InferenceTimeoutError

    budget = timeout_s if timeout_s is not None else runtime.settings.ai_inference_timeout_s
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
        return res
    except (InferenceQueueFullError, InferenceTimeoutError) as exc:
        outcome = f"rejected_{exc.reason}" if isinstance(exc, InferenceQueueFullError) else "timeout"
        runtime._tls.last_timing = rejected_timing(lane, outcome, (time.monotonic() - t0) * 1000.0)
        raise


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
    total_pixel_budget: int | None,
    return_logprobs: bool,
) -> Any:
    """Estimate token cost and run bounded Qwen3-VL grounded QA inference."""
    import threading

    from src.vietmedia.qa import wrap_direct_answer_as_grounded_response
    from src.vietmedia.serving.verification import build_qa_cost_spec

    if not images or not evidence:
        runtime._tls.last_timing = hit_timing("qa", "insufficient_evidence")
        return wrap_direct_answer_as_grounded_response(
            "", [], qa_mode=qa_mode, latency_ms=0.0, annotated_relevant_sources=annotated_relevant_sources
        )
    spec = build_qa_cost_spec(
        runtime._qa,
        task_kind="qa_multi" if len(images) > 1 else "qa_single",
        prompt=f"Trả lời ngắn gọn bằng tiếng Việt dựa trên hình ảnh.\nCâu hỏi: {question_vi}",
        images=images,
        crop_count=sum(1 for e in evidence if e.media_type == "image_region"),
        max_new_tokens=runtime.effective_qa_config.max_new_tokens,
        total_pixel_budget=total_pixel_budget,
    )
    ev = threading.Event()
    return runtime._run_bounded(
        lambda: runtime.qa_adapter().answer(
            question_vi=question_vi,
            images=images,
            evidence=evidence,
            qa_mode=qa_mode,
            annotated_relevant_sources=annotated_relevant_sources,
            cancel_event=ev,
            total_pixel_budget=total_pixel_budget,
            return_logprobs=return_logprobs,
        ),
        timeout_s=timeout_s,
        lane="qa",
        cost_spec=spec,
        cancel_event=ev,
        offered_at=offered_at,
    )


def dispatch_auxiliary_text(
    runtime: Any,
    *,
    prompt: str,
    images: list[Any],
    max_new_tokens: int,
    use_adapter: bool,
    total_pixel_budget: int | None,
    allocation_weights: list[float] | None,
    return_logprobs: bool,
    timeout_s: float | None,
    offered_at: float | None,
) -> tuple[str, float, dict[str, Any]]:
    """Estimate token cost and run bounded auxiliary text generation (e.g., verification)."""
    import threading

    from src.vietmedia.serving.verification import build_qa_cost_spec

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
    return runtime._run_bounded(
        lambda: runtime.qa_adapter().generate_text(
            prompt=prompt,
            images=images,
            max_new_tokens=max_new_tokens,
            use_adapter=use_adapter,
            cancel_event=ev,
            total_pixel_budget=total_pixel_budget,
            allocation_weights=allocation_weights,
            return_logprobs=return_logprobs,
        ),
        timeout_s=timeout_s,
        lane="qa",
        cost_spec=spec,
        cancel_event=ev,
        offered_at=offered_at,
    )
