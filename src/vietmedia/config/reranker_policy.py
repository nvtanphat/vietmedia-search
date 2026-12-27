"""Opt-in multimodal reranker policy dataclass (Qwen3-VL-Reranker-2B) for RuntimePolicy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class RerankerPolicyConfig:
    """Opt-in Qwen3-VL-Reranker-2B policy scoped strictly to RAG orchestration."""

    enabled: bool = False
    model_id: str = "Qwen/Qwen3-VL-Reranker-2B"
    model_revision: str = "4bd860ac4f15ad1897a214615cccc700f8f71818"
    max_length: int = 4096
    max_pixels: int = 262144
    frame_max_pixels: int = 196608
    max_frames: int = 4
    batch_size: int = 1
    candidate_pool_size: int = 10
    weight: float = 0.75
    base_weight: float = 0.25
    timeout_s: float = 20.0
    use_distractor_pruning: bool = True
    fallback_on_error: bool = False

    @classmethod
    def from_dict(cls, raw: Any) -> RerankerPolicyConfig:
        if not raw:
            return cls()
        if not isinstance(raw, dict):
            raise ValueError("runtime_policy.reranker must be a mapping")
        return cls(
            enabled=bool(raw.get("enabled", False)),
            model_id=str(raw.get("model_id", "Qwen/Qwen3-VL-Reranker-2B")),
            model_revision=str(raw.get("model_revision", "4bd860ac4f15ad1897a214615cccc700f8f71818")),
            max_length=int(raw.get("max_length", 4096)),
            max_pixels=int(raw.get("max_pixels", 262144)),
            frame_max_pixels=int(raw.get("frame_max_pixels", 196608)),
            max_frames=int(raw.get("max_frames", 4)),
            batch_size=int(raw.get("batch_size", 1)),
            candidate_pool_size=int(raw.get("candidate_pool_size", 10)),
            weight=float(raw.get("weight", 0.75)),
            base_weight=float(raw.get("base_weight", 0.25)),
            timeout_s=float(raw.get("timeout_s", 20.0)),
            use_distractor_pruning=bool(raw.get("use_distractor_pruning", True)),
            fallback_on_error=bool(raw.get("fallback_on_error", False)),
        )

    def validate(self) -> None:
        if not self.model_id or not self.model_revision:
            raise ValueError("reranker.model_id and reranker.model_revision are required")
        if not (128 <= self.max_length <= 10240):
            raise ValueError(f"Invalid reranker.max_length={self.max_length}")
        positive = (
            self.max_pixels,
            self.frame_max_pixels,
            self.max_frames,
            self.batch_size,
            self.candidate_pool_size,
            self.timeout_s,
        )
        if any(v <= 0 for v in positive):
            raise ValueError("reranker pixel, frame, batch_size, candidate_pool_size, and timeout_s must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
