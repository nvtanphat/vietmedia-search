"""Versioned RuntimePolicy schema, checksum validation, and fail-closed loader."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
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

_VALID_SCHEDULER_POLICIES = frozenset({"bounded_fifo", "deadline_admission", "edf_dual_lane", "cost_aware_deadline"})


@dataclass(frozen=True)
class RuntimePolicy:
    """Versioned effective runtime policy separated from immutable historical release_lock.json."""

    schema_version: int
    policy_id: str
    base_release_id: str
    base_retrieval_adapter_sha256: str = ""
    base_qa_adapter_sha256: str = ""
    qa_effective: dict[str, Any] = field(default_factory=dict)
    ocr: dict[str, Any] = field(default_factory=dict)
    retrieval: dict[str, Any] = field(default_factory=dict)
    selective: dict[str, Any] = field(default_factory=dict)
    scheduler: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def checksum(self) -> str:
        payload = asdict(self)
        sel = dict(payload.get("selective") or {})
        sel.pop("policy_sha256", None)
        payload["selective"] = sel
        return canonical_json_sha256(payload)

    def selective_checksum(self) -> str:
        sel = dict(self.selective or {})
        sel.pop("policy_sha256", None)
        return canonical_json_sha256(sel)

    def effective_retrieval_adapter(self, release_lock: ReleaseLock) -> LoRAAdapterSpec | None:
        """Resolve the single canonical retrieval adapter spec enforced at runtime."""
        base_ad = release_lock.retrieval.adapter
        eff_sha = str(self.retrieval.get("effective_adapter_sha256") or "").strip()
        eff_path = str(self.retrieval.get("effective_adapter_path") or "").strip()
        eff_base = str(self.retrieval.get("effective_adapter_base_model_id") or release_lock.retrieval.model_id).strip()
        if not eff_sha and not eff_path:
            return base_ad
        if eff_sha and base_ad is not None and eff_sha == base_ad.sha256:
            if not eff_path or eff_path == base_ad.path:
                return base_ad
            return LoRAAdapterSpec(path=eff_path, sha256=eff_sha, base_model_id=eff_base)
        if eff_sha and not eff_path:
            raise ValueError(
                f"RuntimePolicy overrides effective_adapter_sha256 ({eff_sha[:12]}...) "
                "without explicit effective_adapter_path — refusing silent fallback"
            )
        if eff_path and not eff_sha:
            raise ValueError("RuntimePolicy sets effective_adapter_path without required effective_adapter_sha256")
        return LoRAAdapterSpec(path=eff_path, sha256=eff_sha, base_model_id=eff_base)

    def effective_retrieval_config(self, release_lock: ReleaseLock) -> RetrievalConfig:
        """Build the effective RetrievalConfig combining immutable lock defaults with RuntimePolicy."""
        return replace(release_lock.retrieval, adapter=self.effective_retrieval_adapter(release_lock))

    def effective_qa_config(self, release_lock: ReleaseLock) -> QAConfig:
        """Build the effective QAConfig reconciling Qwen3-VL's true 32px grid without mutating release_lock."""
        return replace(release_lock.qa, patch_multiple=int(self.qa_effective.get("patch_multiple", 32)))

    def compute_active_generation(self, release_lock: ReleaseLock) -> str:
        """Compute canonical index/cache generation hash bound to lock + effective retrieval adapter + tag."""
        base_hash = release_lock.config_hash()
        eff_ad = self.effective_retrieval_adapter(release_lock)
        eff_sha = eff_ad.sha256 if eff_ad is not None else "base"
        tag = str(self.retrieval.get("embedding_generation_tag") or "").strip()
        if not tag and release_lock.retrieval.adapter is not None and eff_sha == release_lock.retrieval.adapter.sha256:
            return f"g_{base_hash[:16]}"
        return f"g_{hashlib.sha256(f'{base_hash}:{eff_sha}:{tag}'.encode()).hexdigest()[:16]}"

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

    def _validate_selective(self, release_lock: ReleaseLock | None, verify_selective_checksum: bool) -> None:
        if not self.selective.get("enabled"):
            return
        if not self.selective.get("feature_schema"):
            raise ValueError("Enabled selective policy requires explicit feature_schema")
        if release_lock is not None:
            exp_rev = self.selective.get("model_revision")
            if exp_rev and exp_rev != release_lock.qa.model_revision:
                raise ValueError(f"Selective policy model_revision={exp_rev!r} != {release_lock.qa.model_revision!r}")
            exp_ad = self.selective.get("adapter_sha256")
            cur_ad = release_lock.qa.adapter.sha256 if release_lock.qa.adapter else None
            if exp_ad and cur_ad and exp_ad != cur_ad:
                raise ValueError(f"Selective policy adapter_sha256={exp_ad!r} != {cur_ad!r}")
        stored_sha = str(self.selective.get("policy_sha256") or "")
        if verify_selective_checksum and stored_sha and self.selective_checksum() != stored_sha:
            raise ValueError(
                f"Selective policy checksum mismatch: expected {stored_sha}, got {self.selective_checksum()}"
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
        pm = int(self.qa_effective.get("patch_multiple", 32))
        if pm <= 0 or pm % 16 != 0:
            raise ValueError(f"Invalid effective patch_multiple={pm}")
        if str(self.ocr.get("backend", "paddleocr")) not in ("easyocr", "paddleocr"):
            raise ValueError(f"Unsupported canonical OCR backend: {self.ocr.get('backend')!r}")
        if not (1 <= int(self.retrieval.get("top_k", 3)) <= 10):
            raise ValueError(f"Invalid retrieval top_k={self.retrieval.get('top_k')}")
        if str(self.scheduler.get("policy", "cost_aware_deadline")) not in _VALID_SCHEDULER_POLICIES:
            raise ValueError(f"Unsupported scheduler policy in RuntimePolicy: {self.scheduler.get('policy')!r}")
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
            qa_effective=dict(raw.get("qa_effective", {})),
            ocr=dict(raw.get("ocr", {})),
            retrieval=dict(raw.get("retrieval", {})),
            selective=dict(raw.get("selective", {})),
            scheduler=dict(raw.get("scheduler", {})),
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
