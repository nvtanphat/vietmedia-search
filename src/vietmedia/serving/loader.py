"""Verified lazy model and selective-policy loaders for AIRuntime."""

from __future__ import annotations

from src.vietmedia.config import QAConfig, RetrievalConfig, RuntimePolicy
from src.vietmedia.qa import Qwen3VLAdapter, SelectiveAnswerPolicy
from src.vietmedia.retrieval import SiglipRetrievalEncoder
from src.vietmedia.serving.contracts import ServingConfigProtocol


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
