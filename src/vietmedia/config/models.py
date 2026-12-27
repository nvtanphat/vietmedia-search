"""Immutable retrieval, QA, LoRA adapter, release-lock, and gate-result schemas."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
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

    def _validate_adapter(self, verify_adapter_files: bool, base_dir: Path | None) -> None:
        if self.adapter is None:
            return
        if self.adapter.base_model_id != self.model_id:
            raise ValueError(
                f"Retrieval LoRA adapter base_model_id={self.adapter.base_model_id!r} != {self.model_id!r}"
            )
        if verify_adapter_files:
            self.adapter.verify_on_disk(base_dir)

    def validate(self, verify_adapter_files: bool = False, base_dir: Path | None = None) -> None:
        if not self.model_id or not self.model_revision:
            raise ValueError("RetrievalConfig requires explicit model_id and model_revision")
        if self.padding not in ("max_length", "longest", True):
            raise ValueError(f"Unsupported padding mode: {self.padding!r}")
        if not 0 < self.max_length <= 512:
            raise ValueError(f"Invalid max_length: {self.max_length}")
        if self.precision not in ("float16", "float32"):
            raise ValueError(f"Unsupported retrieval precision: {self.precision!r}")
        if min(self.batch_size, self.num_video_frames, self.embedding_dim) <= 0:
            raise ValueError("batch_size, num_video_frames, and embedding_dim must be positive")
        if self.video_pooling not in ("mean", "max", "top_m"):
            raise ValueError(f"Unsupported video_pooling: {self.video_pooling!r}")
        self._validate_adapter(verify_adapter_files, base_dir)


@dataclass(frozen=True)
class QAConfig:
    model_id: str = "Qwen/Qwen3-VL-8B-Instruct"
    model_revision: str = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
    processor_revision: str = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
    mode: str = "base"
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
    response_strategy: str = "option_c_direct_wrapper"
    max_new_tokens: int = 256
    temperature: float = 0.0
    prompt_version: str = "vi_grounded_v2"
    response_schema_version: str = "qa_v2"
    adapter: LoRAAdapterSpec | None = None

    def _validate_hardware(self) -> None:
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

    def _validate_adapter(self, verify_adapter_files: bool, base_dir: Path | None) -> None:
        if self.mode != "qlora":
            return
        if self.adapter is None:
            raise ValueError("QA mode='qlora' requires an explicit LoRAAdapterSpec (no silent fallback to base)")
        if self.adapter.base_model_id != self.model_id:
            raise ValueError("LoRA adapter base_model_id does not match QA model_id")
        if verify_adapter_files:
            self.adapter.verify_on_disk(base_dir)

    def validate(self, verify_adapter_files: bool = False, base_dir: Path | None = None) -> None:
        self._validate_hardware()
        if not 128 <= self.max_image_side <= 2048:
            raise ValueError(f"max_image_side out of safe range: {self.max_image_side}")
        if min(self.total_pixel_budget, self.per_image_min_pixels, self.patch_multiple) <= 0:
            raise ValueError("Invalid dynamic resolution pixel budget parameters")
        if self.per_image_max_pixels < self.per_image_min_pixels:
            raise ValueError("Invalid dynamic resolution pixel budget parameters")
        if self.response_strategy not in ("option_c_direct_wrapper", "grounded_json"):
            raise ValueError(f"Unsupported response_strategy: {self.response_strategy!r}")
        self._validate_adapter(verify_adapter_files, base_dir)


@dataclass(frozen=True)
class ReleaseLock:
    schema_version: int
    release_id: str
    status: str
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

    def validate(
        self,
        require_locked: bool = False,
        verify_adapter_files: bool = False,
        base_dir: Path | None = None,
        *,
        allow_candidate: bool = False,
    ) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported ReleaseLock schema_version={self.schema_version}")
        if not self.release_id:
            raise ValueError("ReleaseLock requires non-empty release_id")
        if require_locked:
            allowed = ("locked", "candidate") if allow_candidate else ("locked",)
            if self.status not in allowed:
                raise ValueError(
                    f"Frozen evaluation requires release_lock status='locked', got {self.status!r} (allowed={allowed})"
                )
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
    def from_file(cls, path: Path) -> ReleaseLock:
        if not path.is_file():
            raise FileNotFoundError(f"Release lock file not found: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        ret_raw = dict(raw["retrieval"])
        ret_adapter_raw = ret_raw.pop("adapter", None)
        qa_raw = dict(raw["qa"])
        adapter_raw = qa_raw.pop("adapter", None)
        return cls(
            schema_version=raw["schema_version"],
            release_id=raw["release_id"],
            status=raw["status"],
            dataset_revisions=dict(raw["dataset_revisions"]),
            split_hashes=dict(raw.get("split_hashes", {})),
            retrieval=RetrievalConfig(
                **ret_raw, adapter=LoRAAdapterSpec(**ret_adapter_raw) if ret_adapter_raw else None
            ),
            qa=QAConfig(**qa_raw, adapter=LoRAAdapterSpec(**adapter_raw) if adapter_raw else None),
            metric_version=raw["metric_version"],
            grounding_policy_version=raw["grounding_policy_version"],
            dependencies_lock=dict(raw.get("dependencies_lock", {})),
            selection_evidence=dict(raw.get("selection_evidence", {})),
        )


@dataclass(frozen=True)
class GateResult:
    """Explicit separation between execution completion and quality-gate PASS/FAIL/BLOCKED."""

    gate: str
    status: str
    execution_completed: bool
    artifact_integrity_verified: bool
    metrics_available: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
