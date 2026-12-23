"""Versioned immutable evaluation protocol loader (configs/evaluation_protocol.json)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_REQUIRED_REFERENCE_KEYS = ("openviic_t2i_r1", "openviic_i2t_hit1", "msvd_t2v_r1", "oracle_qa_anls")
_REQUIRED_THRESHOLD_KEYS = (
    "max_r1_drop_pp",
    "max_oracle_anls_drop_pp",
    "ann_recall10_vs_exact_min",
    "warm_query_p95_ms_max",
    "evidence_recall5_min",
    "rag_anls_min",
    "multi_anls_min",
    "schema_valid_min",
    "ref_valid_min",
    "refusal_acc_min",
    "answerable_coverage_min",
    "peak_vram_reserved_ratio_max",
    "qa_c1_p95_ms_max",
    "total_deadline_s_max",
    "shutdown_freed_ratio_min",
    "stress_min_duration_s",
    "operating_load_success_rate_min",
    "overload_rejection_rate_min",
    "memory_growth_ratio_max",
)


@dataclass(frozen=True)
class EvaluationProtocol:
    """Versioned immutable evaluation protocol loaded from configs/evaluation_protocol.json."""

    protocol_id: str
    reference_release_id: str
    reference_baselines: dict[str, float]
    dev_reference_baselines: dict[str, float]
    thresholds: dict[str, float]


def _default_protocol_path() -> Path:
    candidates = [
        Path("configs/evaluation_protocol.json"),
        Path(__file__).resolve().parents[3] / "configs" / "evaluation_protocol.json",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return candidates[0]


def load_evaluation_protocol(path: Path | None = None) -> EvaluationProtocol:
    """Load and validate evaluation protocol JSON (fail-closed on missing or invalid fields)."""
    target = path if path is not None else _default_protocol_path()
    if not target.is_file():
        raise FileNotFoundError(f"Missing required evaluation protocol: {target}")
    raw = json.loads(target.read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1:
        raise ValueError(f"Unsupported evaluation protocol schema_version: {raw.get('schema_version')!r}")
    refs = raw.get("reference_baselines")
    dev_refs = raw.get("dev_reference_baselines") or {}
    thrs = raw.get("thresholds")
    if not isinstance(refs, dict) or not isinstance(dev_refs, dict) or not isinstance(thrs, dict):
        raise ValueError(
            "evaluation_protocol.json must contain dict 'reference_baselines', 'dev_reference_baselines', and 'thresholds'"
        )
    missing_refs = [k for k in _REQUIRED_REFERENCE_KEYS if k not in refs]
    missing_thrs = [k for k in _REQUIRED_THRESHOLD_KEYS if k not in thrs]
    if missing_refs or missing_thrs:
        raise ValueError(f"Incomplete evaluation_protocol.json: missing refs={missing_refs}, thresholds={missing_thrs}")
    parsed_refs = {str(k): float(v) for k, v in refs.items()}
    parsed_dev_refs = {str(k): float(v) for k, v in dev_refs.items()}
    parsed_thrs = {str(k): float(v) for k, v in thrs.items()}
    if (
        not all(np.isfinite(list(parsed_refs.values())))
        or not all(np.isfinite(list(parsed_dev_refs.values())))
        or not all(np.isfinite(list(parsed_thrs.values())))
    ):
        raise ValueError("evaluation_protocol.json contains non-finite numeric values")
    return EvaluationProtocol(
        protocol_id=str(raw["protocol_id"]),
        reference_release_id=str(raw["reference_release_id"]),
        reference_baselines=parsed_refs,
        dev_reference_baselines=parsed_dev_refs,
        thresholds=parsed_thrs,
    )


EVAL_PROTOCOL: EvaluationProtocol = load_evaluation_protocol()
# Exported immutable aliases from configs/evaluation_protocol.json for offline evaluation callers.
G4_REF: dict[str, float] = dict(EVAL_PROTOCOL.reference_baselines)
DEV_REF: dict[str, float] = dict(EVAL_PROTOCOL.dev_reference_baselines)
THRESHOLDS: dict[str, float] = dict(EVAL_PROTOCOL.thresholds)
