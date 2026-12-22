"""Unified validated configuration, release-lock, and gate-result schemas."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


def canonical_json_sha256(payload: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 hex digest of a JSON-serializable dict."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@dataclass(frozen=True)
class RetrievalConfig:
    model_id: str
    model_revision: str
    processor_revision: str
    padding: str = "max_length"
    max_length: int = 64
    lowercase: bool = True
    precision: str = "float16"
    batch_size: int = 32
    embedding_dim: int = 1152
    num_video_frames: int = 4
    video_pooling: str = "mean"
    similarity: str = "cosine_exact"
    adapter: LoRAAdapterSpec | None = None

    def validate(self, verify_adapter_files: bool = False, base_dir: Path | None = None) -> None:
        if not self.model_id or not self.model_revision:
            raise ValueError("RetrievalConfig requires explicit model_id and model_revision")
        if self.padding not in ("max_length", "longest", True):
            raise ValueError(f"Unsupported padding mode: {self.padding!r}")
        if self.max_length <= 0 or self.max_length > 512:
            raise ValueError(f"Invalid max_length: {self.max_length}")
        if self.precision not in ("float16", "float32"):
            raise ValueError(f"Unsupported retrieval precision: {self.precision!r}")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.num_video_frames <= 0:
            raise ValueError("num_video_frames must be positive")
        if self.video_pooling not in ("mean", "max", "top_m"):
            raise ValueError(f"Unsupported video_pooling: {self.video_pooling!r}")
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if self.adapter is not None:
            if self.adapter.base_model_id != self.model_id:
                raise ValueError(
                    f"Retrieval LoRA adapter base_model_id={self.adapter.base_model_id!r} != {self.model_id!r}"
                )
            if verify_adapter_files:
                self.adapter.verify_on_disk(base_dir)


@dataclass(frozen=True)
class LoRAAdapterSpec:
    path: str
    sha256: str
    base_model_id: str

    def verify_on_disk(self, base_dir: Path | None = None) -> Path:
        p = Path(self.path)
        if not p.is_absolute() and base_dir is not None:
            p = base_dir / p
        if not p.is_file():
            raise FileNotFoundError(f"Required LoRA adapter artifact missing: {p}")
        actual = file_sha256(p)
        if actual != self.sha256:
            raise ValueError(f"LoRA adapter checksum mismatch for {p}: expected {self.sha256}, got {actual}")
        cfg_path = p.parent / "adapter_config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Required LoRA adapter_config.json missing alongside {p}")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg_base = cfg.get("base_model_name_or_path")
        if cfg_base and cfg_base != self.base_model_id:
            raise ValueError(
                f"adapter_config.json base_model_name_or_path={cfg_base!r} != expected {self.base_model_id!r}"
            )
        return p


@dataclass(frozen=True)
class QAConfig:
    model_id: str = "Qwen/Qwen3-VL-8B-Instruct"
    model_revision: str = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
    processor_revision: str = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
    mode: str = "base"  # "base" | "qlora"
    quantization: str = "bitsandbytes_nf4_4bit"
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_use_double_quant: bool = True
    attn_implementation: str = "sdpa"
    batch_size: int = 1
    max_image_side: int = 768
    dynamic_resolution: bool = True
    total_pixel_budget: int = 1_200_000
    per_image_min_pixels: int = 200_704
    per_image_max_pixels: int = 1_003_520
    # Qwen3-VL pinned revision 0c351dd0: patch_size=16 * spatial_merge_size=2 = 32 (NOT 28).
    patch_multiple: int = 32
    response_strategy: str = "option_c_direct_wrapper"  # "option_c_direct_wrapper" | "grounded_json"
    max_new_tokens: int = 256
    temperature: float = 0.0
    prompt_version: str = "vi_grounded_v2"
    response_schema_version: str = "qa_v2"
    adapter: LoRAAdapterSpec | None = None

    def validate(self, verify_adapter_files: bool = False, base_dir: Path | None = None) -> None:
        if self.model_id != "Qwen/Qwen3-VL-8B-Instruct":
            raise ValueError(f"Only Qwen/Qwen3-VL-8B-Instruct is permitted for QA, got {self.model_id!r}")
        if self.mode not in ("base", "qlora"):
            raise ValueError(f"Invalid QA mode: {self.mode!r}")
        if self.bnb_4bit_compute_dtype != "float16":
            raise ValueError("T4 target requires float16 compute dtype (do not assume bf16)")
        if self.attn_implementation == "flash_attention_2":
            raise ValueError("FlashAttention-2 is not assumed on NVIDIA T4; use 'sdpa' or 'eager'")
        if self.batch_size != 1:
            raise ValueError("QA batch_size must be 1 on T4 16GB")
        if self.max_image_side < 128 or self.max_image_side > 2048:
            raise ValueError(f"max_image_side out of safe range: {self.max_image_side}")
        if self.total_pixel_budget <= 0 or self.per_image_min_pixels <= 0 or self.per_image_max_pixels < self.per_image_min_pixels:
            raise ValueError("Invalid dynamic resolution pixel budget parameters")
        if self.patch_multiple <= 0:
            raise ValueError("patch_multiple must be positive")
        if self.response_strategy not in ("option_c_direct_wrapper", "grounded_json"):
            raise ValueError(f"Unsupported response_strategy: {self.response_strategy!r}")
        if self.mode == "qlora":
            if self.adapter is None:
                raise ValueError("QA mode='qlora' requires an explicit LoRAAdapterSpec (no silent fallback to base)")
            if self.adapter.base_model_id != self.model_id:
                raise ValueError("LoRA adapter base_model_id does not match QA model_id")
            if verify_adapter_files:
                self.adapter.verify_on_disk(base_dir)


@dataclass(frozen=True)
class ReleaseLock:
    schema_version: int
    release_id: str
    status: str  # "draft" | "locked"
    dataset_revisions: dict[str, str]
    split_hashes: dict[str, str]
    retrieval: RetrievalConfig
    qa: QAConfig
    metric_version: str
    grounding_policy_version: str
    dependencies_lock: dict[str, str] = field(default_factory=dict)
    selection_evidence: dict[str, Any] = field(default_factory=dict)

    def config_hash(self) -> str:
        return canonical_json_sha256(asdict(self))

    def validate(self, require_locked: bool = False, verify_adapter_files: bool = False, base_dir: Path | None = None) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported ReleaseLock schema_version={self.schema_version}")
        if not self.release_id:
            raise ValueError("ReleaseLock requires non-empty release_id")
        if require_locked and self.status != "locked":
            raise ValueError(f"Frozen evaluation requires release_lock status='locked', got {self.status!r}")
        for required_ds in ("openviic", "msvd_vi", "viinfographicvqa"):
            if not self.dataset_revisions.get(required_ds):
                raise ValueError(f"ReleaseLock missing immutable revision for dataset {required_ds!r}")
        self.retrieval.validate(verify_adapter_files=verify_adapter_files, base_dir=base_dir)
        self.qa.validate(verify_adapter_files=verify_adapter_files, base_dir=base_dir)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["config_hash"] = self.config_hash()
        return data

    @classmethod
    def from_file(cls, path: Path) -> "ReleaseLock":
        if not path.is_file():
            raise FileNotFoundError(f"Release lock file not found: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        ret_raw = dict(raw["retrieval"])
        ret_adapter_raw = ret_raw.pop("adapter", None)
        ret_adapter = LoRAAdapterSpec(**ret_adapter_raw) if ret_adapter_raw else None
        qa_raw = dict(raw["qa"])
        adapter_raw = qa_raw.pop("adapter", None)
        adapter = LoRAAdapterSpec(**adapter_raw) if adapter_raw else None
        return cls(
            schema_version=raw["schema_version"],
            release_id=raw["release_id"],
            status=raw["status"],
            dataset_revisions=dict(raw["dataset_revisions"]),
            split_hashes=dict(raw.get("split_hashes", {})),
            retrieval=RetrievalConfig(**ret_raw, adapter=ret_adapter),
            qa=QAConfig(**qa_raw, adapter=adapter),
            metric_version=raw["metric_version"],
            grounding_policy_version=raw["grounding_policy_version"],
            dependencies_lock=dict(raw.get("dependencies_lock", {})),
            selection_evidence=dict(raw.get("selection_evidence", {})),
        )


@dataclass(frozen=True)
class RuntimePolicy:
    """Versioned effective runtime policy separated from immutable historical release_lock.json.

    Reconciles Qwen3-VL's true 32px spatial grid (patch_size=16 * spatial_merge_size=2) with
    historical release_lock.json (which recorded 28 for G4 provenance), and versions canonical
    OCR backend, retrieval/evidence selection policy, selective answering weights, and scheduler.
    """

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
        """Resolve the single canonical retrieval adapter spec enforced at runtime.

        Fails closed if `effective_adapter_sha256` differs from `release_lock.retrieval.adapter`
        without an explicit `effective_adapter_path` (prevents silent fallback to E0 while tagging E2).
        """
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
                "RuntimePolicy overrides effective_adapter_sha256 "
                f"({eff_sha[:12]}...) != release_lock ({base_ad.sha256[:12] if base_ad else 'none'}...) "
                "without explicit effective_adapter_path — refusing silent fallback to base adapter"
            )
        if eff_path and not eff_sha:
            raise ValueError("RuntimePolicy sets effective_adapter_path without required effective_adapter_sha256")
        return LoRAAdapterSpec(path=eff_path, sha256=eff_sha, base_model_id=eff_base)

    def effective_retrieval_config(self, release_lock: ReleaseLock) -> RetrievalConfig:
        """Build the effective RetrievalConfig combining immutable lock defaults with RuntimePolicy."""
        return replace(release_lock.retrieval, adapter=self.effective_retrieval_adapter(release_lock))

    def effective_qa_config(self, release_lock: ReleaseLock) -> QAConfig:
        """Build the effective QAConfig reconciling Qwen3-VL's true 32px grid without mutating release_lock."""
        pm = int(self.qa_effective.get("patch_multiple", 32))
        return replace(release_lock.qa, patch_multiple=pm)

    def compute_active_generation(self, release_lock: ReleaseLock) -> str:
        """Compute canonical index/cache generation hash bound to lock + effective retrieval adapter + tag."""
        base_hash = release_lock.config_hash()
        eff_ad = self.effective_retrieval_adapter(release_lock)
        eff_sha = eff_ad.sha256 if eff_ad is not None else "base"
        tag = str(self.retrieval.get("embedding_generation_tag") or "").strip()
        if not tag and (release_lock.retrieval.adapter is not None and eff_sha == release_lock.retrieval.adapter.sha256):
            return f"g_{base_hash[:16]}"
        gen_digest = hashlib.sha256(f"{base_hash}:{eff_sha}:{tag}".encode("utf-8")).hexdigest()
        return f"g_{gen_digest[:16]}"

    def validate(
        self,
        *,
        release_lock: ReleaseLock | None = None,
        release_lock_path: Path | None = None,
        verify_selective_checksum: bool = True,
    ) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported RuntimePolicy schema_version={self.schema_version}")
        if not self.policy_id or not self.base_release_id:
            raise ValueError("RuntimePolicy requires non-empty policy_id and base_release_id")
        if release_lock is not None:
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
                raise ValueError(
                    f"RuntimePolicy base_qa_adapter_sha256={self.base_qa_adapter_sha256!r} != {qa_sha!r}"
                )
            # Fail closed if effective retrieval adapter override is incomplete or mismatched.
            eff_ret = self.effective_retrieval_config(release_lock)
            eff_ret.validate(verify_adapter_files=False)
        del release_lock_path  # Retained in signature for caller compatibility; identity is bound by adapter SHA-256.
        pm = int(self.qa_effective.get("patch_multiple", 32))
        if pm <= 0 or pm % 16 != 0:
            raise ValueError(f"Invalid effective patch_multiple={pm}")
        ocr_backend = str(self.ocr.get("backend", "paddleocr"))
        if ocr_backend not in ("easyocr", "paddleocr"):
            raise ValueError(f"Unsupported canonical OCR backend: {ocr_backend!r}")
        ret_top_k = int(self.retrieval.get("top_k", 3))
        if ret_top_k < 1 or ret_top_k > 10:
            raise ValueError(f"Invalid retrieval top_k={ret_top_k}")
        sched_policy = str(self.scheduler.get("policy", "cost_aware_deadline"))
        if sched_policy not in ("bounded_fifo", "deadline_admission", "edf_dual_lane", "cost_aware_deadline"):
            raise ValueError(f"Unsupported scheduler policy in RuntimePolicy: {sched_policy!r}")
        if self.selective.get("enabled"):
            if not self.selective.get("feature_schema"):
                raise ValueError("Enabled selective policy requires explicit feature_schema")
            if release_lock is not None:
                exp_rev = self.selective.get("model_revision")
                if exp_rev and exp_rev != release_lock.qa.model_revision:
                    raise ValueError(
                        f"Selective policy model_revision={exp_rev!r} != {release_lock.qa.model_revision!r}"
                    )
                exp_ad = self.selective.get("adapter_sha256")
                cur_ad = release_lock.qa.adapter.sha256 if release_lock.qa.adapter else None
                if exp_ad and cur_ad and exp_ad != cur_ad:
                    raise ValueError(f"Selective policy adapter_sha256={exp_ad!r} != {cur_ad!r}")
            stored_sha = str(self.selective.get("policy_sha256") or "")
            if verify_selective_checksum and stored_sha:
                actual_sha = self.selective_checksum()
                if actual_sha != stored_sha:
                    raise ValueError(
                        f"Selective policy checksum mismatch: expected {stored_sha}, got {actual_sha}"
                    )

    @classmethod
    def from_file(cls, path: Path) -> "RuntimePolicy":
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


@dataclass(frozen=True)
class GateResult:
    """Explicit separation between execution completion and quality-gate PASS/FAIL/BLOCKED."""
    gate: str
    status: str  # "PASS" | "FAIL" | "BLOCKED"
    execution_completed: bool
    artifact_integrity_verified: bool
    metrics_available: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
    """Canonical fail-closed loader for versioned RuntimePolicy shared by AIRuntime and RemoteAIRuntime.

    Returns None ONLY when `settings.runtime_policy_path` is explicitly None.
    When a path is configured, missing files raise FileNotFoundError and invalid schema/checksum/SHA
    mismatch raises ValueError (zero silent fallback).
    """
    rp_path = getattr(settings, "runtime_policy_path", None)
    if rp_path is None:
        return None
    cand = Path(rp_path)
    if not cand.is_absolute() and not cand.is_file():
        base_dir = getattr(settings, "release_base_dir", Path("."))
        alt = Path(base_dir) / cand
        if alt.is_file():
            cand = alt
    if not cand.is_file():
        raise FileNotFoundError(
            f"Configured runtime policy file not found: {cand} (set runtime_policy_path=None explicitly to disable)"
        )
    rp = RuntimePolicy.from_file(cand)
    rp.validate(release_lock=lock_spec, release_lock_path=lock_path)
    return rp
