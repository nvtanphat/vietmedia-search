"""Versioned RuntimePolicy schema, checksum validation, and fail-closed loader."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .models import (
    SCHEMA_VERSION,
    LoRAAdapterSpec,
    QAConfig,
    ReleaseLock,
    RetrievalConfig,
    canonical_json_sha256,
)
from .policy_schema import (
    FeatureExtractionPolicyConfig,
    OCRPolicyConfig,
    QAPolicyConfig,
    RetrievalPolicyConfig,
    SchedulerPolicyConfig,
    SelectivePolicyConfig,
)
from .reranker_policy import RerankerPolicyConfig


@dataclass(frozen=True)
class RuntimePolicy:
    """Versioned effective runtime policy separated from immutable historical release_lock.json."""

    schema_version: int
    policy_id: str
    base_release_id: str
    base_retrieval_adapter_sha256: str = ""
    base_qa_adapter_sha256: str = ""
    qa_effective: QAPolicyConfig = field(default_factory=QAPolicyConfig)
    ocr: OCRPolicyConfig = field(default_factory=OCRPolicyConfig)
    retrieval: RetrievalPolicyConfig = field(default_factory=RetrievalPolicyConfig)
    selective: SelectivePolicyConfig = field(default_factory=SelectivePolicyConfig)
    scheduler: SchedulerPolicyConfig = field(default_factory=SchedulerPolicyConfig)
    feature_extraction: FeatureExtractionPolicyConfig = field(default_factory=FeatureExtractionPolicyConfig)
    reranker: RerankerPolicyConfig = field(default_factory=RerankerPolicyConfig)
    provenance: dict[str, Any] = field(default_factory=dict)

    def checksum(self) -> str:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "policy_id": self.policy_id,
            "base_release_id": self.base_release_id,
            "base_retrieval_adapter_sha256": self.base_retrieval_adapter_sha256,
            "base_qa_adapter_sha256": self.base_qa_adapter_sha256,
            "qa_effective": self.qa_effective.to_dict(),
            "ocr": self.ocr.to_dict(),
            "retrieval": self.retrieval.to_dict(),
            "selective": self.selective.to_checksum_payload(),
            "scheduler": self.scheduler.to_dict(),
            "provenance": dict(self.provenance),
        }
        if self.feature_extraction.has_multimodal_extensions():
            payload["feature_extraction"] = self.feature_extraction.to_dict()
        if self.reranker.enabled:
            payload["reranker"] = self.reranker.to_dict()
        return canonical_json_sha256(payload)

    def selective_checksum(self) -> str:
        return canonical_json_sha256(self.selective.to_checksum_payload())

    def effective_retrieval_adapter(self, release_lock: ReleaseLock) -> LoRAAdapterSpec | None:
        """Resolve the single canonical retrieval adapter spec enforced at runtime."""
        base_ad = release_lock.retrieval.adapter
        eff_sha = self.retrieval.effective_adapter_sha256.strip()
        eff_path = self.retrieval.effective_adapter_path.strip()
        eff_base = (self.retrieval.effective_adapter_base_model_id or release_lock.retrieval.model_id).strip()
        if not eff_sha and not eff_path:
            return base_ad
        if bool(eff_sha) != bool(eff_path) and not (base_ad is not None and eff_sha == base_ad.sha256):
            raise ValueError("RuntimePolicy requires both effective_adapter_sha256 and effective_adapter_path")
        if base_ad is not None and eff_sha == base_ad.sha256 and eff_path in ("", base_ad.path):
            return base_ad
        return LoRAAdapterSpec(path=eff_path, sha256=eff_sha, base_model_id=eff_base)

    def effective_retrieval_config(self, release_lock: ReleaseLock) -> RetrievalConfig:
        """Build the effective RetrievalConfig combining immutable lock defaults with RuntimePolicy."""
        return replace(release_lock.retrieval, adapter=self.effective_retrieval_adapter(release_lock))

    def effective_qa_config(self, release_lock: ReleaseLock) -> QAConfig:
        """Build the effective QAConfig reconciling RuntimePolicy qa_effective without mutating release_lock."""
        q = self.qa_effective
        return replace(
            release_lock.qa,
            patch_multiple=q.patch_multiple,
            total_pixel_budget=q.total_pixel_budget,
            per_image_min_pixels=q.per_image_min_pixels,
            per_image_max_pixels=q.per_image_max_pixels,
            max_new_tokens=q.max_new_tokens,
            temperature=q.temperature,
            response_strategy=q.response_strategy,
        )

    def compute_active_generation(self, release_lock: ReleaseLock) -> str:
        """Compute canonical index/cache generation hash bound to lock, adapter, tag, and feature flags."""
        base_hash = release_lock.config_hash()
        eff_ad = self.effective_retrieval_adapter(release_lock)
        eff_sha = eff_ad.sha256 if eff_ad is not None else "base"
        tag = self.retrieval.embedding_generation_tag.strip()
        feat_suffix = ""
        if self.feature_extraction.has_multimodal_extensions():
            feat_suffix = f":{canonical_json_sha256(self.feature_extraction.to_dict())[:16]}"
        if (
            not tag
            and not feat_suffix
            and release_lock.retrieval.adapter is not None
            and eff_sha == release_lock.retrieval.adapter.sha256
        ):
            return f"g_{base_hash[:16]}"
        return f"g_{hashlib.sha256(f'{base_hash}:{eff_sha}:{tag}{feat_suffix}'.encode()).hexdigest()[:16]}"

    def _validate_against_lock(self, release_lock: ReleaseLock) -> None:
        if self.base_release_id != release_lock.release_id:
            raise ValueError(
                f"RuntimePolicy base_release_id={self.base_release_id!r} != release_lock={release_lock.release_id!r}"
            )
        ret_sha = release_lock.retrieval.adapter.sha256 if release_lock.retrieval.adapter else ""
        qa_sha = release_lock.qa.adapter.sha256 if release_lock.qa.adapter else ""
        if self.base_retrieval_adapter_sha256 and self.base_retrieval_adapter_sha256 != ret_sha:
            raise ValueError(
                f"RuntimePolicy base_retrieval_adapter_sha256={self.base_retrieval_adapter_sha256!r} != {ret_sha!r}"
            )
        if self.base_qa_adapter_sha256 and self.base_qa_adapter_sha256 != qa_sha:
            raise ValueError(f"RuntimePolicy base_qa_adapter_sha256={self.base_qa_adapter_sha256!r} != {qa_sha!r}")
        self.effective_retrieval_config(release_lock).validate(verify_adapter_files=False)

    def _validate_selective_provenance(self, release_lock: ReleaseLock) -> None:
        s = self.selective
        if s.model_revision and s.model_revision != release_lock.qa.model_revision:
            raise ValueError(
                f"Selective policy model_revision={s.model_revision!r} != {release_lock.qa.model_revision!r}"
            )
        cur_ad = release_lock.qa.adapter.sha256 if release_lock.qa.adapter else None
        if s.adapter_sha256 and cur_ad and s.adapter_sha256 != cur_ad:
            raise ValueError(f"Selective policy adapter_sha256={s.adapter_sha256!r} != {cur_ad!r}")

    def _validate_selective(self, release_lock: ReleaseLock | None, verify_selective_checksum: bool) -> None:
        s = self.selective
        if not s.enabled:
            return
        if not s.feature_schema:
            raise ValueError("Enabled selective policy requires explicit feature_schema")
        if release_lock is not None:
            self._validate_selective_provenance(release_lock)
        if verify_selective_checksum and s.policy_sha256 and self.selective_checksum() != s.policy_sha256:
            raise ValueError(
                f"Selective policy checksum mismatch: expected {s.policy_sha256}, got {self.selective_checksum()}"
            )

    def validate(
        self,
        *,
        release_lock: ReleaseLock | None = None,
        release_lock_path: Path | None = None,
        verify_selective_checksum: bool = True,
    ) -> None:
        del release_lock_path
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported RuntimePolicy schema_version={self.schema_version}")
        if not self.policy_id or not self.base_release_id:
            raise ValueError("RuntimePolicy requires non-empty policy_id and base_release_id")
        if release_lock is not None:
            self._validate_against_lock(release_lock)
        self.qa_effective.validate()
        self.ocr.validate()
        self.retrieval.validate()
        self.scheduler.validate()
        self.reranker.validate()
        self._validate_selective(release_lock, verify_selective_checksum)

    @classmethod
    def from_file(cls, path: Path) -> RuntimePolicy:
        if not path.is_file():
            raise FileNotFoundError(f"Runtime policy file not found: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            schema_version=raw["schema_version"],
            policy_id=raw["policy_id"],
            base_release_id=raw["base_release_id"],
            base_retrieval_adapter_sha256=raw.get("base_retrieval_adapter_sha256", ""),
            base_qa_adapter_sha256=raw.get("base_qa_adapter_sha256", ""),
            qa_effective=QAPolicyConfig.from_dict(raw.get("qa_effective", {})),
            ocr=OCRPolicyConfig.from_dict(raw.get("ocr", {})),
            retrieval=RetrievalPolicyConfig.from_dict(raw.get("retrieval", {})),
            selective=SelectivePolicyConfig.from_dict(raw.get("selective", {})),
            scheduler=SchedulerPolicyConfig.from_dict(raw.get("scheduler", {})),
            feature_extraction=FeatureExtractionPolicyConfig.from_dict(raw.get("feature_extraction")),
            reranker=RerankerPolicyConfig.from_dict(raw.get("reranker")),
            provenance=dict(raw.get("provenance", {})),
        )


def compute_active_generation(release_lock: ReleaseLock, runtime_policy: RuntimePolicy | None) -> str:
    """Single canonical active index/cache generation identifier shared by local and remote runtimes."""
    if runtime_policy is not None:
        return runtime_policy.compute_active_generation(release_lock)
    return f"g_{release_lock.config_hash()[:16]}"


def load_runtime_policy(
    settings: Any,
    lock_spec: ReleaseLock,
    lock_path: Path | None = None,
) -> RuntimePolicy | None:
    """Canonical fail-closed loader for versioned RuntimePolicy shared by AIRuntime and RemoteAIRuntime."""
    rp_path = getattr(settings, "runtime_policy_path", None)
    if rp_path is None:
        return None
    cand = Path(rp_path)
    if not cand.is_absolute() and not cand.is_file():
        alt = Path(getattr(settings, "release_base_dir", Path("."))) / cand
        if alt.is_file():
            cand = alt
    if not cand.is_file():
        raise FileNotFoundError(
            f"Configured runtime policy file not found: {cand} (set runtime_policy_path=None explicitly to disable)"
        )
    rp = RuntimePolicy.from_file(cand)
    rp.validate(release_lock=lock_spec, release_lock_path=lock_path)
    return rp


def _is_explicit_override(settings: Any, attr: str, val: Any, default_val: Any) -> bool:
    if val is None or (attr == "ai_scheduler_policy" and not str(val).strip()):
        return False
    explicit = getattr(settings, "model_fields_set", None)
    if isinstance(explicit, set):
        return attr in explicit
    return bool(val != default_val)


def resolve_scheduler_config(settings: Any, runtime_policy: RuntimePolicy | None) -> SchedulerPolicyConfig:
    """Resolve effective scheduler config: explicit settings override > runtime_policy > defaults."""
    base = runtime_policy.scheduler if runtime_policy is not None else SchedulerPolicyConfig()
    defaults = SchedulerPolicyConfig()
    overrides: dict[str, Any] = {}
    specs = (
        ("ai_scheduler_policy", "policy", ""),
        ("ai_gpu_concurrency", "max_concurrency", defaults.max_concurrency),
        ("ai_queue_max_size", "max_queue", defaults.max_queue),
        ("ai_anti_starvation_max_retrieval", "anti_starvation_max_retrieval", defaults.anti_starvation_max_retrieval),
        ("ai_inference_timeout_s", "inference_timeout_s", defaults.inference_timeout_s),
    )
    for attr, target, default_val in specs:
        val = getattr(settings, attr, None)
        if _is_explicit_override(settings, attr, val, default_val):
            overrides[target] = str(val).strip() if target == "policy" else val
    resolved = replace(base, **overrides) if overrides else base
    resolved.validate()
    return resolved
