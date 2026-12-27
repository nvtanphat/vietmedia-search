"""Verified lazy model and selective-policy loaders for AIRuntime."""

from __future__ import annotations

import contextlib
import gc
import time
from typing import Any

from src.vietmedia.config import QAConfig, RetrievalConfig, RuntimePolicy
from src.vietmedia.qa import Qwen3VLAdapter, SelectiveAnswerPolicy
from src.vietmedia.retrieval import (
    Qwen3VLRerankerAdapter,
    RerankerCandidate,
    SiglipRetrievalEncoder,
    VLRerankerConfig,
    rerank_modality_aware,
)
from src.vietmedia.serving.contracts import ServingConfigProtocol
from src.vietmedia.serving.residency import ModelSlotSpec

QA_SLOT_VRAM_MB = 13420
RERANK_LOW_VRAM_MB = 4200
RERANK_HIGH_VRAM_MB = 10500
RESIDENCY_BUDGET_MB = 14500


def _trim_linux_heap() -> None:
    import ctypes
    import sys

    if sys.platform.startswith("linux"):
        with contextlib.suppress(Exception):
            ctypes.CDLL("libc.so.6").malloc_trim(0)


def release_cuda_cache() -> None:
    """Release CUDA cache and return freed glibc arena pages on Linux after model eviction."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    _trim_linux_heap()


def reranker_slot_vram_mb(runtime_policy: RuntimePolicy | None) -> int:
    """Estimate Qwen3-VL-Reranker-2B FP16 VRAM slot from configured max_pixels."""
    rp_rk = runtime_policy.reranker if runtime_policy is not None else None
    if rp_rk is not None and rp_rk.max_pixels < 200_000:
        return RERANK_LOW_VRAM_MB
    return RERANK_HIGH_VRAM_MB


def acquire_qa_slot(runtime: Any) -> Qwen3VLAdapter:
    """Load QA adapter inside ModelResidencyManager, evicting reranker if over T4 budget."""
    rp_rk = runtime.runtime_policy.reranker if runtime.runtime_policy is not None else None
    tier = "evictable" if (rp_rk is not None and rp_rk.enabled) else "pinned"
    spec = ModelSlotSpec(name="qa_qwen3_vl", tier=tier, estimated_vram_mb=QA_SLOT_VRAM_MB)

    def _evict_qa() -> None:
        if runtime._qa is not None:
            runtime._qa.unload()
            runtime._qa = None

    evicted = runtime._residency.acquire(spec, _evict_qa)
    load_ms = 0.0
    if runtime._qa is None:
        t0 = time.perf_counter()
        try:
            runtime._qa = load_verified_qa(runtime.settings, runtime.effective_qa_config)
        except Exception:
            runtime._residency.release("qa_qwen3_vl")
            raise
        load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    runtime._last_swap_info = {"model_load_ms": load_ms, "swap_evicted": evicted}
    return runtime._qa  # type: ignore[no-any-return]


def _resolve_rerank_opts(
    runtime_policy: RuntimePolicy | None, rerank_weight: float | None, base_weight: float | None
) -> tuple[bool, bool, float, float]:
    rp_rk = runtime_policy.reranker if runtime_policy is not None else None
    if rp_rk is None:
        return (
            False,
            False,
            float(rerank_weight if rerank_weight is not None else 0.75),
            float(base_weight if base_weight is not None else 0.25),
        )
    w_rk = float(rerank_weight if rerank_weight is not None else rp_rk.weight)
    w_base = float(base_weight if base_weight is not None else rp_rk.base_weight)
    return bool(rp_rk.enabled), bool(rp_rk.fallback_on_error), w_rk, w_base


def _load_reranker_slot(runtime: Any) -> tuple[Any, float, list[str]]:
    spec = ModelSlotSpec("reranker_vl_2b", "evictable", reranker_slot_vram_mb(runtime.runtime_policy))

    def _evict_rk() -> None:
        if runtime._reranker is not None:
            runtime._reranker.unload()
            runtime._reranker = None

    evicted = runtime._residency.acquire(spec, _evict_rk)
    t0 = time.perf_counter()
    rk = runtime.reranker()
    was_loaded = rk.is_loaded
    if not was_loaded:
        rk.load()
    load_ms = round((time.perf_counter() - t0) * 1000.0, 2) if not was_loaded else 0.0
    return rk, load_ms, evicted


def run_rerank_with_residency(
    runtime: Any,
    *,
    query_vi: str,
    candidates: list[RerankerCandidate],
    instruction: str | None = None,
    rerank_weight: float | None = None,
    base_weight: float | None = None,
) -> tuple[list[tuple[RerankerCandidate, float, float | None]], str | None, dict[str, Any]]:
    """Acquire reranker VRAM slot (evicting QA on 16 GB T4 if needed) and run reranking."""
    enabled, fb_err, w_rk, w_base = _resolve_rerank_opts(runtime.runtime_policy, rerank_weight, base_weight)
    if not enabled:
        return rerank_modality_aware(
            query_vi,
            candidates,
            None,
            instruction=instruction,
            rerank_weight=w_rk,
            base_weight=w_base,
            fallback_on_error=fb_err,
        )
    rk, load_ms, evicted = _load_reranker_slot(runtime)
    runtime._last_swap_info = {"model_load_ms": load_ms, "swap_evicted": evicted}
    return rerank_modality_aware(
        query_vi,
        candidates,
        rk,
        instruction=instruction,
        rerank_weight=w_rk,
        base_weight=w_base,
        fallback_on_error=fb_err,
    )


def is_slot_resident(runtime: Any, slot_name: str) -> bool:
    """Return True when the requested model slot is currently loaded and resident."""
    slots = {
        "retrieval": runtime._retrieval,
        "qa_qwen3_vl": runtime._qa,
        "reranker_vl_2b": runtime._reranker,
        "asr_whisper": getattr(runtime, "_asr", None),
        "audio_clap": getattr(runtime, "_clap", None),
    }
    obj = slots.get(slot_name)
    if obj is None:
        return False
    return bool(getattr(obj, "is_loaded", getattr(obj, "_engine", getattr(obj, "model", True)) is not None))


def effective_budget_s(runtime: Any, timeout_s: float | None, slot_name: str | None) -> float:
    """Separate cold disk load/swap timeout from hot inference timeout while keeping single-GPU safety."""
    hot = float(timeout_s if timeout_s is not None else runtime.scheduler_config.inference_timeout_s)
    if slot_name and not is_slot_resident(runtime, slot_name):
        return hot + max(0.0, float(getattr(runtime.settings, "ai_model_load_timeout_s", 180.0)))
    return hot


def build_vl_reranker(settings: ServingConfigProtocol, runtime_policy: RuntimePolicy | None) -> Qwen3VLRerankerAdapter:
    """Construct lazy Qwen3-VL-Reranker-2B adapter from validated RuntimePolicy."""
    rp_rk = runtime_policy.reranker if runtime_policy is not None else None
    cfg = (
        VLRerankerConfig(
            model_id=rp_rk.model_id,
            model_revision=rp_rk.model_revision,
            device=settings.ai_device,
            max_length=rp_rk.max_length,
            max_pixels=rp_rk.max_pixels,
            frame_max_pixels=rp_rk.frame_max_pixels,
            max_frames=rp_rk.max_frames,
            batch_size=rp_rk.batch_size,
            candidate_pool_size=rp_rk.candidate_pool_size,
            rerank_weight=rp_rk.weight,
            base_weight=rp_rk.base_weight,
            timeout_s=rp_rk.timeout_s,
            fallback_on_error=rp_rk.fallback_on_error,
        )
        if rp_rk is not None
        else VLRerankerConfig(device=settings.ai_device)
    )
    return Qwen3VLRerankerAdapter(cfg)


def init_selective_policy(runtime_policy: RuntimePolicy | None) -> SelectiveAnswerPolicy | None:
    """Construct SelectiveAnswerPolicy from validated RuntimePolicy when enabled."""
    if runtime_policy is None:
        return None
    sel = runtime_policy.selective
    if not (sel.enabled and sel.weights):
        return None
    return SelectiveAnswerPolicy(
        weights=dict(sel.weights),
        bias=sel.bias,
        threshold=sel.threshold,
        feature_schema=tuple(sel.feature_schema),
    )


def load_verified_retrieval(settings: ServingConfigProtocol, cfg: RetrievalConfig) -> SiglipRetrievalEncoder:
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


def load_verified_qa(settings: ServingConfigProtocol, cfg: QAConfig) -> Qwen3VLAdapter:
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
