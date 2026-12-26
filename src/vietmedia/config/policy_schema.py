"""Typed, validated domain configuration dataclasses for RuntimePolicy."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

_VALID_SCHEDULER_POLICIES = frozenset({"bounded_fifo", "deadline_admission", "edf_dual_lane", "cost_aware_deadline"})


def _require_mapping(raw: Any, section: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"runtime_policy.{section} must be a mapping")
    return raw


@dataclass(frozen=True, slots=True)
class QAPolicyConfig:
    """Effective runtime configuration for Qwen3-VL QA generation and dynamic resolution."""

    patch_multiple: int = 32
    patch_size: int = 16
    spatial_merge_size: int = 2
    total_pixel_budget: int = 1200000
    per_image_min_pixels: int = 200704
    per_image_max_pixels: int = 1003520
    max_new_tokens: int = 256
    temperature: float = 0.0
    response_strategy: str = "option_c_direct_wrapper"
    note: str = ""

    @classmethod
    def from_dict(cls, raw: Any) -> QAPolicyConfig:
        d = _require_mapping(raw, "qa_effective")
        return cls(
            patch_multiple=int(d.get("patch_multiple", 32)),
            patch_size=int(d.get("patch_size", 16)),
            spatial_merge_size=int(d.get("spatial_merge_size", 2)),
            total_pixel_budget=int(d.get("total_pixel_budget", 1200000)),
            per_image_min_pixels=int(d.get("per_image_min_pixels", 200704)),
            per_image_max_pixels=int(d.get("per_image_max_pixels", 1003520)),
            max_new_tokens=int(d.get("max_new_tokens", 256)),
            temperature=float(d.get("temperature", 0.0)),
            response_strategy=str(d.get("response_strategy", "option_c_direct_wrapper")),
            note=str(d.get("note", "")),
        )

    def _validate_grid(self) -> None:
        if self.patch_multiple <= 0 or self.patch_multiple % 16 != 0:
            raise ValueError(f"Invalid effective patch_multiple={self.patch_multiple}")
        if self.patch_size <= 0 or self.spatial_merge_size <= 0:
            raise ValueError("qa_effective patch_size and spatial_merge_size must be positive")
        if self.patch_size * self.spatial_merge_size != self.patch_multiple:
            raise ValueError("qa_effective patch_size * spatial_merge_size must equal patch_multiple")

    def validate(self) -> None:
        self._validate_grid()
        if (
            self.per_image_min_pixels <= 0
            or self.per_image_max_pixels < self.per_image_min_pixels
            or self.total_pixel_budget < self.per_image_min_pixels
        ):
            raise ValueError("qa_effective pixel bounds are invalid")
        if self.max_new_tokens <= 0 or self.temperature < 0.0:
            raise ValueError("qa_effective generation parameters are invalid")
        if self.response_strategy not in ("option_c_direct_wrapper", "grounded_json"):
            raise ValueError(f"Unsupported qa_effective.response_strategy: {self.response_strategy!r}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if not self.note:
            d.pop("note", None)
        return d


@dataclass(frozen=True, slots=True)
class OCRPolicyConfig:
    """Canonical OCR extraction configuration shared across indexing and evaluation."""

    enabled: bool = True
    backend: str = "easyocr"
    min_confidence: float = 0.25
    max_chars: int = 2400
    note: str = ""

    @classmethod
    def from_dict(cls, raw: Any) -> OCRPolicyConfig:
        d = _require_mapping(raw, "ocr")
        backend = str(d.get("backend", "easyocr"))
        default_conf = 0.25 if backend == "easyocr" else 0.35
        return cls(
            enabled=bool(d.get("enabled", True)),
            backend=backend,
            min_confidence=float(d.get("min_confidence", default_conf)),
            max_chars=int(d.get("max_chars", 2400)),
            note=str(d.get("note", "")),
        )

    def validate(self) -> None:
        if self.backend not in {"easyocr", "paddleocr"}:
            raise ValueError(f"Unsupported canonical OCR backend: {self.backend!r}")
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("ocr.min_confidence must be within [0.0, 1.0]")
        if self.max_chars <= 0:
            raise ValueError("ocr.max_chars must be positive")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if not self.note:
            d.pop("note", None)
        return d


@dataclass(frozen=True, slots=True)
class RetrievalPolicyConfig:
    """Effective retrieval, lexical BM25, RRF, and evidence selection policy."""

    strategy: str = "r1_ocr_bm25"
    mode: str = "bm25"
    top_k: int = 3
    selection_policy: str = "fixed_k3"
    rrf_k: int = 60
    bm25_top_k: int = 20
    visual_weight: float = 1.0
    bm25_weight: float = 1.0
    score_ratio_threshold: float = 0.85
    min_images: int = 1
    max_images: int = 4
    effective_adapter_sha256: str = ""
    effective_adapter_path: str = ""
    effective_adapter_base_model_id: str = ""
    embedding_generation_tag: str = ""

    @classmethod
    def from_dict(cls, raw: Any) -> RetrievalPolicyConfig:
        d = _require_mapping(raw, "retrieval")
        return cls(
            strategy=str(d.get("strategy", "r1_ocr_bm25")),
            mode=str(d.get("mode", "bm25")),
            top_k=int(d.get("top_k", 3)),
            selection_policy=str(d.get("selection_policy", "fixed_k3")),
            rrf_k=int(d.get("rrf_k", 60)),
            bm25_top_k=int(d.get("bm25_top_k", 20)),
            visual_weight=float(d.get("visual_weight", 1.0)),
            bm25_weight=float(d.get("bm25_weight", 1.0)),
            score_ratio_threshold=float(d.get("score_ratio_threshold", 0.85)),
            min_images=int(d.get("min_images", 1)),
            max_images=int(d.get("max_images", 4)),
            effective_adapter_sha256=str(d.get("effective_adapter_sha256") or ""),
            effective_adapter_path=str(d.get("effective_adapter_path") or ""),
            effective_adapter_base_model_id=str(d.get("effective_adapter_base_model_id") or ""),
            embedding_generation_tag=str(d.get("embedding_generation_tag") or ""),
        )

    def validate(self) -> None:
        if self.mode not in {"dense", "bm25", "hybrid"}:
            raise ValueError(f"Unsupported retrieval.mode: {self.mode!r}")
        if not (1 <= self.top_k <= 10):
            raise ValueError(f"Invalid retrieval top_k={self.top_k}")
        if self.bm25_top_k <= 0 or self.rrf_k <= 0:
            raise ValueError("retrieval bm25_top_k and rrf_k must be positive")
        if self.min_images <= 0 or self.max_images < self.min_images:
            raise ValueError("retrieval min_images/max_images bounds are invalid")
        if not 0.0 <= self.score_ratio_threshold <= 1.0:
            raise ValueError("retrieval.score_ratio_threshold must be within [0.0, 1.0]")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for opt in ("effective_adapter_path", "effective_adapter_base_model_id"):
            if not d[opt]:
                d.pop(opt, None)
        return d


@dataclass(frozen=True, slots=True)
class SelectivePolicyConfig:
    """Calibrated logistic selective-answering weights and checksum provenance."""

    enabled: bool = False
    variant: str = "a2_full"
    fit_split: str = ""
    threshold: float = 0.5
    bias: float = 0.0
    feature_schema: tuple[str, ...] = ()
    weights: dict[str, float] = field(default_factory=dict)
    model_revision: str = ""
    adapter_sha256: str = ""
    policy_sha256: str = ""

    @classmethod
    def from_dict(cls, raw: Any) -> SelectivePolicyConfig:
        d = _require_mapping(raw, "selective")
        raw_weights = d.get("weights") or {}
        if not isinstance(raw_weights, dict):
            raise ValueError("runtime_policy.selective.weights must be a mapping")
        return cls(
            enabled=bool(d.get("enabled", False)),
            variant=str(d.get("variant", "a2_full")),
            fit_split=str(d.get("fit_split", "")),
            threshold=float(d.get("threshold", 0.5)),
            bias=float(d.get("bias", 0.0)),
            feature_schema=tuple(str(x) for x in (d.get("feature_schema") or ())),
            weights={str(k): float(v) for k, v in raw_weights.items()},
            model_revision=str(d.get("model_revision", "")),
            adapter_sha256=str(d.get("adapter_sha256", "")),
            policy_sha256=str(d.get("policy_sha256", "")),
        )

    def to_checksum_payload(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "variant": self.variant,
            "fit_split": self.fit_split,
            "threshold": self.threshold,
            "bias": self.bias,
            "feature_schema": list(self.feature_schema),
            "weights": dict(self.weights),
            "model_revision": self.model_revision,
            "adapter_sha256": self.adapter_sha256,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.to_checksum_payload(), "policy_sha256": self.policy_sha256}


@dataclass(frozen=True, slots=True)
class SchedulerPolicyConfig:
    """Single-GPU DeadlineScheduler concurrency, queue, and timeout policy."""

    policy: str = "cost_aware_deadline"
    max_concurrency: int = 1
    max_queue: int = 8
    anti_starvation_max_retrieval: int = 4
    inference_timeout_s: float = 60.0

    @classmethod
    def from_dict(cls, raw: Any) -> SchedulerPolicyConfig:
        d = _require_mapping(raw, "scheduler")
        return cls(
            policy=str(d.get("policy", "cost_aware_deadline")),
            max_concurrency=int(d.get("max_concurrency", 1)),
            max_queue=int(d.get("max_queue", 8)),
            anti_starvation_max_retrieval=int(d.get("anti_starvation_max_retrieval", 4)),
            inference_timeout_s=float(d.get("inference_timeout_s", 60.0)),
        )

    def validate(self) -> None:
        if self.policy not in _VALID_SCHEDULER_POLICIES:
            raise ValueError(f"Unsupported scheduler policy in RuntimePolicy: {self.policy!r}")
        if self.max_concurrency < 1 or self.max_queue < 0 or self.anti_starvation_max_retrieval < 1:
            raise ValueError("scheduler concurrency/queue/anti-starvation bounds are invalid")
        if self.inference_timeout_s <= 0.0:
            raise ValueError("scheduler.inference_timeout_s must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class FeatureExtractionPolicyConfig:
    """Multimodal feature extraction flags fingerprinted into active index generation."""

    region_tiling_enabled: bool = False
    video_hierarchical_enabled: bool = False
    asr_enabled: bool = False
    audio_clap_enabled: bool = False
    ocr_store_spans: bool = True
    feature_fingerprint: str = ""

    @classmethod
    def from_dict(cls, raw: Any) -> FeatureExtractionPolicyConfig:
        if not raw:
            return cls()
        d = _require_mapping(raw, "feature_extraction")
        return cls(
            region_tiling_enabled=bool(d.get("region_tiling_enabled", False)),
            video_hierarchical_enabled=bool(d.get("video_hierarchical_enabled", False)),
            asr_enabled=bool(d.get("asr_enabled", False)),
            audio_clap_enabled=bool(d.get("audio_clap_enabled", False)),
            ocr_store_spans=bool(d.get("ocr_store_spans", True)),
            feature_fingerprint=str(d.get("feature_fingerprint", "")),
        )

    def has_multimodal_extensions(self) -> bool:
        return bool(
            self.region_tiling_enabled
            or self.video_hierarchical_enabled
            or self.asr_enabled
            or self.audio_clap_enabled
            or self.feature_fingerprint.strip()
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
